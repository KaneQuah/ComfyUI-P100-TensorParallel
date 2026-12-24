"""Fused fp32 3-D neighborhood attention for Pascal (sm_60): kernels/p100_na3d.cubin through the CUDA driver API.

comfy_kitchen's fused na3d needs sm_80 and fp16/bf16, so LTX-2.5's video VAE decoder (fp32 on a P100) runs na3d
through comfy_kitchen's eager path: masked SDPA over each query tile's whole key region, 3.7-9.8x the window's keys.
kernels/p100_na3d.cu computes the windows only (64-query blocks, warps skip key chunks outside their rows' windows),
with NATTEN's semantics (window of exactly kernel_size, shifted inward at borders, causal axes take the
min(i + 1, k) previous positions, dilation 1).

    na3d(q, k, v, kernel_size, is_causal=None, scale=None)   # (B, T, H, W, NH, HD) tensors, like comfy_kitchen.na3d
    with use_p100_na3d(): ...                                # comfy_kitchen.na3d -> this, for sm < 80 calls

Anything the kernel does not take (head dim != 64, not CUDA, sm >= 80, no cubin) goes to the original.  fp16 calls on
Turing (sm_75: T10, T4) run kernels/t10_na3d.cubin, the same blocking on fp16 tensor cores (fp32 softmax and
accumulation); other fp16/bf16 calls are cast to fp32 around the fp32 kernel.
Build the cubin with kernels/build.sh.  tests/gpu_test_na3d.py checks it against the eager na3d.
"""
import contextlib
import ctypes
import functools
import itertools
import logging
import os
import threading

import torch

_CUBIN = os.environ.get("P100_NA3D_CUBIN") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels",
                                                            "p100_na3d.cubin")
_CUBIN16 = os.environ.get("T10_NA3D_CUBIN") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels",
                                                             "t10_na3d.cubin")
_ST = {"cu": None, "fns": {}, "off": False, "fns16": {}, "off16": False}
_LOCK = threading.Lock()
_MQ = 64        # queries per CTA (MQ in the .cu)
_MQ16, _NT16 = 64, 128   # the fp16 kernel's queries and threads per CTA (MQ, NT in t10_na3d.cu)


class _Params(ctypes.Structure):
    _fields_ = ([(n, ctypes.c_void_p) for n in ("q", "k", "v", "o")]
                + [(n, ctypes.c_longlong) for n in ("sb", "st", "sh", "sw", "sn")]
                + [(n, ctypes.c_int) for n in ("B", "T", "H", "W", "NH", "KT", "KH", "KW", "CT", "CH", "CW",
                                               "QT", "QH", "QW", "nbt", "nbh", "nbw")]
                + [("scale_log2", ctypes.c_float), ("gt", ctypes.c_int), ("gh", ctypes.c_int)])


def _fn(dev):
    fn = _ST["fns"].get(dev.index)
    if fn is not None or _ST["off"]:
        return fn
    with _LOCK:
        if dev.index in _ST["fns"]:
            return _ST["fns"][dev.index]
        try:
            cu = _ST["cu"]
            if cu is None:
                cu = ctypes.CDLL("libcuda.so.1")
                cu.cuLaunchKernel.argtypes = [ctypes.c_void_p] + [ctypes.c_uint] * 7 + [ctypes.c_void_p] * 3
                cu.cuModuleLoad.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
                cu.cuModuleGetFunction.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_char_p]
                _ST["cu"] = cu
            with torch.cuda.device(dev):
                torch.cuda.synchronize()          # makes torch's primary context current on this thread
                mod, fn = ctypes.c_void_p(), ctypes.c_void_p()
                r = cu.cuModuleLoad(ctypes.byref(mod), _CUBIN.encode()) or \
                    cu.cuModuleGetFunction(ctypes.byref(fn), mod, b"na3d_f32")
            if r:
                raise RuntimeError(f"CUresult {r} loading {_CUBIN}")
            _ST["fns"][dev.index] = fn
            return fn
        except (OSError, RuntimeError) as e:
            logging.warning("p100_na3d: kernel unavailable (%s); using comfy_kitchen.na3d (build it with "
                            "kernels/build.sh)", e)
            _ST["off"] = True
            return None


def _fn16(dev):
    """kernels/t10_na3d.cubin's na3d_f16_tc (fp16, tensor cores) on a Turing card (sm_7x), else None."""
    fn = _ST["fns16"].get(dev.index)
    if fn is not None or _ST["off16"]:
        return fn
    if torch.cuda.get_device_capability(dev)[0] != 7 or _fn(dev) is None:   # _fn sets up the driver API
        return None
    with _LOCK:
        if dev.index in _ST["fns16"]:
            return _ST["fns16"][dev.index]
        cu = _ST["cu"]
        with torch.cuda.device(dev):
            torch.cuda.synchronize()
            mod, fn = ctypes.c_void_p(), ctypes.c_void_p()
            r = cu.cuModuleLoad(ctypes.byref(mod), _CUBIN16.encode()) or \
                cu.cuModuleGetFunction(ctypes.byref(fn), mod, b"na3d_f16_tc")
        if r:
            logging.warning("p100_na3d: %s did not load (CUresult %d); fp16 calls run the fp32 kernel", _CUBIN16, r)
            _ST["off16"] = True
            return None
        _ST["fns16"][dev.index] = fn
        return fn


def _window(i, length, k, causal):
    if causal:
        s = max(0, i - k + 1)
        return s, i + 1
    s = min(max(i - k // 2, 0), length - k)
    return s, s + k


@functools.lru_cache(maxsize=256)
def _block(dims, kernels, causal, mq=_MQ):
    """Query block (QT, QH, QW), <= mq queries, minimizing the keys all CTAs stream: per axis the sum over blocks of
    the region length, multiplied over the axes (every CTA streams its region for 64 rows)."""
    def axis_cost(length, k, c, q):
        tot = 0
        for a in range(0, length, q):
            tot += _window(min(a + q, length) - 1, length, k, c)[1] - _window(a, length, k, c)[0]
        return tot
    best = None
    for qt, qh, qw in itertools.product(*[[q for q in (1, 2, 4, 8, 16, 32, 64, 128) if q <= max(1, d)] for d in dims]):
        if qt * qh * qw > mq:
            continue
        cost = 1
        for d, k, c, q in zip(dims, kernels, causal, (qt, qh, qw)):
            cost *= axis_cost(d, k, c, q)
        if best is None or cost < best[0]:
            best = (cost, (qt, qh, qw))
    return best[1]


def supported(q, k, v):
    """Shapes the kernel takes.  fp16/bf16 calls (an fp16 VAE, e.g. on a T10 whose tensor cores make its linears
    ~4x faster than fp32) are cast to fp32 around the kernel: still 2.4x faster than the eager path there."""
    return (q.is_cuda and q.dtype == k.dtype == v.dtype and q.dtype in (torch.float32, torch.float16, torch.bfloat16)
            and q.dim() == 6 and q.shape[-1] == 64 and k.shape == q.shape == v.shape
            and k.device == q.device == v.device)


def na3d(q, k, v, kernel_size, is_causal=None, scale=None, _fallback=None, out=None):
    """comfy_kitchen.na3d on (B, T, H, W, NH, 64) fp32 CUDA tensors through kernels/p100_na3d.cubin.
    out: where to write the result.  The fp16 tensor-core kernel takes q / k / v / out as strided views sharing one
    set of strides (e.g. slots of a fused [.., 3, NH, 64] qkv buffer), and out may be q itself: each CTA reads only
    its own queries, before its key loop, and writes them after it (t10_vae.py uses that).  Elsewhere the result is
    copied into out."""
    fn = _fn(q.device) if supported(q, k, v) else None
    if fn is None:
        if _fallback is None:
            import comfy_kitchen
            _fallback = comfy_kitchen.na3d
        r = _fallback(q, k, v, kernel_size, is_causal, scale)
        return r if out is None else out.copy_(r)
    b, t, h, w, nh, hd = q.shape
    dims = (t, h, w)
    causal = (False, False, False) if is_causal is None else tuple(bool(c) for c in is_causal)
    kernels = tuple(int(k_) if c else min(int(k_), d) for k_, c, d in zip(kernel_size, causal, dims))
    if scale is None:
        scale = hd ** -0.5
    fn16 = _fn16(q.device) if q.dtype == torch.float16 else None
    if q.dtype != torch.float32 and fn16 is None:
        r = na3d(q.float(), k.float(), v.float(), kernel_size, is_causal, scale, _fallback).to(q.dtype)
        return r if out is None else out.copy_(r)
    strided = (out is not None and fn16 is not None and q.stride() == k.stride() == v.stride() == out.stride()
               and out.shape == q.shape and out.dtype == q.dtype and q.stride(-1) == 1
               and all(x.data_ptr() % 16 == 0 for x in (q, k, v, out)) and all(st % 8 == 0 for st in q.stride()[:-1]))
    if not strided:
        if out is not None:
            out.copy_(na3d(q, k, v, kernel_size, is_causal, scale, _fallback))
            return out
        q, k, v = (x if x.is_contiguous() else x.contiguous() for x in (q, k, v))
        out = torch.empty_like(q)
    if out.numel() == 0:
        return out
    qt, qh, qw = _block(dims, kernels, causal, _MQ16 if fn16 else _MQ)
    nb = [-(-d // qd) for d, qd in zip(dims, (qt, qh, qw))]
    st = q.stride()
    # grouped launch order (fp16 kernel) where neighbouring blocks share most of their keys: windows much larger
    # than the query block (the decoder's 11^3 windows: 1.07-1.08x; its 3x5x5 ones lose ~2% with it)
    grouped = fn16 is not None and kernels[0] * kernels[1] * kernels[2] >= 8 * qt * qh * qw
    prm = _Params(q.data_ptr(), k.data_ptr(), v.data_ptr(), out.data_ptr(), st[0], st[1], st[2], st[3], st[4],
                  b, t, h, w, nh, *kernels, *[int(c) for c in causal], qt, qh, qw, *nb,
                  float(scale) * 1.4426950408889634, 2 if grouped else 0, 8 if grouped else 0)
    args = (ctypes.c_void_p * 1)(ctypes.cast(ctypes.byref(prm), ctypes.c_void_p))
    grid = nb[0] * nb[1] * nb[2] * nh * b
    r = _ST["cu"].cuLaunchKernel(fn16 or fn, grid, 1, 1, _NT16 if fn16 else 256, 1, 1, 0,
                                 torch.cuda.current_stream(q.device).cuda_stream, args, None)
    if r:
        raise RuntimeError(f"na3d_f32 launch returned CUresult {r}")
    return out


@contextlib.contextmanager
def use_p100_na3d(enable=True):
    """comfy_kitchen.na3d -> na3d for the block on cards below sm_80 (calls the kernel does not take go to the
    original)."""
    try:
        import comfy_kitchen
    except ImportError:
        comfy_kitchen = None
    if not enable or comfy_kitchen is None or not hasattr(comfy_kitchen, "na3d"):
        yield
        return
    orig = comfy_kitchen.na3d

    def patched(q, k, v, kernel_size, is_causal=None, scale=None):
        if q.is_cuda and torch.cuda.get_device_capability(q.device)[0] < 8:
            return na3d(q, k, v, kernel_size, is_causal, scale, _fallback=orig)
        return orig(q, k, v, kernel_size, is_causal, scale)

    comfy_kitchen.na3d = patched
    try:
        yield
    finally:
        comfy_kitchen.na3d = orig
