"""int8 tensor-core linears for Turing (sm_75, e.g. Tesla T10 / T4): kernels/t10_int8/t10_int8.so through ctypes.

    wq, ws = quantize_weight(w)            # w [N, K] -> int8 [N, K] + fp32 [N]: one scale per output channel
    y = linear(x, wq, ws, bias=None, out_dtype=torch.float32, out=None, smooth=None)
                                           # x [M, K] fp32/fp16: per-row (token) int8 on the fly, int32 sums,
                                           # y = sums * s_x[m] * s_w[n] in fp32, stored fp16; out_dtype fp32 then
                                           # casts (+ bias in fp32), as the fp16 path does

Fused elementwise kernels (kernels/t10_int8/t10_fused.cu, same library): adaln_q8, gelu_q8, resid_, sumsq,
norm_rope, headgate_q8; see their docstrings.  They run on any CUDA card the library was built for, int8 or not.

The GEMM is CUTLASS's sm75 int8 tensor-op kernel with a per-row/per-col scale epilogue (sgl-kernel's
int8_scaled_mm, see kernels/t10_int8/t10_int8.cu).  available(dev) says whether the library loads and the card is
sm_7x; callers fall back to their fp16 path when it does not.  smooth: optional [K] fp32 multiplied into x before
quantizing (SmoothQuant; the weight must then have been quantized from w / smooth).
"""
import ctypes
import os
import threading

import torch

_SO = os.environ.get("T10_INT8_SO") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels", "t10_int8",
                                                    "t10_int8.so")
_ST = {"lib": None, "off": False, "err": None, "fused": False}
_LOCK = threading.Lock()
CFG = int(os.environ.get("T10_INT8_CFG", "0"))   # GEMM tile config (0 = default; see t10_int8.cu)


def _lib():
    if _ST["lib"] is not None or _ST["off"]:
        return _ST["lib"]
    with _LOCK:
        if _ST["lib"] is None and not _ST["off"]:
            try:
                lib = ctypes.CDLL(_SO)
                vp, ll, i = ctypes.c_void_p, ctypes.c_longlong, ctypes.c_int
                lib.t10_i8_gemm.argtypes = [i, i, i, vp, ll, vp, ll, vp, vp, vp, vp, ll, i, vp]
                lib.t10_i8_gemm.restype = i
                lib.t10_i8_quant_rows.argtypes = [vp, ll, i, vp, vp, vp, i, i, vp]
                lib.t10_i8_quant_rows.restype = i
                f = ctypes.c_float
                try:   # an older build has the GEMM only
                    lib.t10_adaln_q8.argtypes = [vp, ll, vp, vp, ll, i, f, vp, ll, vp, vp, i, i, vp]
                    lib.t10_gelu_q8.argtypes = [vp, ll, vp, vp, i, i, vp]
                    lib.t10_resid.argtypes = [vp, ll, vp, ll, i, vp, vp, ll, i, ll, i, vp]
                    lib.t10_sumsq.argtypes = [vp, ll, i, vp, i, i, vp]
                    lib.t10_headgate_q8.argtypes = [vp, ll, vp, ll, i, vp, vp, i, i, vp]
                    lib.t10_norm_rope.argtypes = [vp, ll, vp, vp, vp, vp, ll, vp, vp, vp, i, i, vp, i, i, i, i, i, f,
                                                  f, vp]
                    for fn in (lib.t10_adaln_q8, lib.t10_gelu_q8, lib.t10_resid, lib.t10_sumsq, lib.t10_norm_rope,
                               lib.t10_headgate_q8):
                        fn.restype = i
                    _ST["fused"] = True
                except AttributeError:
                    _ST["fused"] = False
                _ST["lib"] = lib
            except OSError as e:
                _ST["off"], _ST["err"] = True, str(e)
    return _ST["lib"]


def available(dev):
    dev = torch.device(dev)
    if dev.type != "cuda" or torch.cuda.get_device_capability(dev)[0] != 7:
        return False
    return _lib() is not None


def fused_available(dev):
    """available(dev), and the library has the fused elementwise kernels (t10_fused.cu)."""
    return available(dev) and _ST["fused"]


def quantize_weight(w):
    """w [N, K] (any float dtype, on the target device) -> (int8 [N, K], fp32 [N]) with w ~ s[:, None] * q."""
    w = w.float()
    s = w.abs().amax(dim=1).clamp_min(1e-30) / 127.0
    q = torch.round(w / s[:, None]).clamp_(-127, 127).to(torch.int8)
    return q.contiguous(), s.contiguous()


_RQ = {"lib": None, "off": False}


def _requant_lib():
    """kernels/t10_int8/t10_requant.so (no CUTLASS; build.sh builds it), or None."""
    if _RQ["lib"] is None and not _RQ["off"]:
        with _LOCK:
            if _RQ["lib"] is None and not _RQ["off"]:
                try:
                    lib = ctypes.CDLL(os.path.join(os.path.dirname(_SO), "t10_requant.so"))
                    vp, i = ctypes.c_void_p, ctypes.c_int
                    lib.t10_q8_requant.argtypes = [vp, i, i, vp, vp, vp]
                    lib.t10_q8_requant.restype = i
                    try:
                        lib.t10_q8_dequant.argtypes = [vp, i, i, vp, i, vp]
                        lib.t10_q8_dequant.restype = i
                    except AttributeError:   # an older build
                        pass
                    _RQ["lib"] = lib
                except OSError:
                    _RQ["off"] = True
    return _RQ["lib"]


def requant_q8(q8, n, k):
    """Q8_0 rows (uint8 [n, k/32*34] on a card, rows contiguous) -> (int8 [n, k], fp32 [n]): the same bytes as
    quantize_weight of their fp16 dequantization, in one kernel.  None when the kernel is not built."""
    lib = _requant_lib()
    if lib is None or k % 32 or not q8.is_contiguous() or q8.dtype != torch.uint8:
        return None
    q = torch.empty(n, k, device=q8.device, dtype=torch.int8)
    s = torch.empty(n, device=q8.device, dtype=torch.float32)
    r = lib.t10_q8_requant(q8.data_ptr(), n, k, q.data_ptr(), s.data_ptr(), _stream(q8.device))
    if r:
        raise RuntimeError(f"t10_q8_requant failed ({r})")
    return q, s


def dequant_q8(q8, n, k, f32=True):
    """Q8_0 rows (uint8 [n, k/32*34] on a card) -> fp32 (or fp16) [n, k] with the values of _Q8.w16().float()
    (_Q8.w16()), in one kernel.  None when the kernel is not built."""
    lib = _requant_lib()
    if lib is None or not hasattr(lib, "t10_q8_dequant") or k % 32 or not q8.is_contiguous() \
            or q8.dtype != torch.uint8 or not q8.is_cuda:
        return None
    out = torch.empty(n, k, device=q8.device, dtype=torch.float32 if f32 else torch.float16)
    r = lib.t10_q8_dequant(q8.data_ptr(), n, k, out.data_ptr(), int(f32), _stream(q8.device))
    if r:
        raise RuntimeError(f"t10_q8_dequant failed ({r})")
    return out


def _stream(dev):
    return ctypes.c_void_p(torch.cuda.current_stream(dev).cuda_stream)


def quant_rows(x, smooth=None):
    """x [M, K] fp32/fp16 (rows contiguous) -> (int8 [M, K], fp32 [M]), x ~ s[:, None] * q."""
    m, k = x.shape
    if x.stride(1) != 1 or k % 4 or x.dtype not in (torch.float32, torch.float16):
        raise ValueError(f"t10_int8.quant_rows: unsupported x {tuple(x.shape)} {x.dtype} stride {x.stride()}")
    q = torch.empty(m, k, device=x.device, dtype=torch.int8)
    s = torch.empty(m, device=x.device, dtype=torch.float32)
    r = _lib().t10_i8_quant_rows(x.data_ptr(), x.stride(0), int(x.dtype == torch.float32),
                                 smooth.data_ptr() if smooth is not None else None, q.data_ptr(), s.data_ptr(), m, k,
                                 _stream(x.device))
    if r:
        raise RuntimeError(f"t10_i8_quant_rows failed ({r})")
    return q, s


def gemm(xq, xs, wq, ws, bias=None, out_dtype=torch.float32, out=None):
    """int8 x [M, K], fp32 s_x [M], int8 w [N, K], fp32 s_w [N] -> [M, N] in out_dtype.  The kernel stores fp16
    (its fp32 store is wrong for two of the four tile shapes, tests/gpu_test_t10_int8.py); for out_dtype fp32 the
    fp16 result is cast and the bias added in fp32, as the 16F path does.  For fp16 the bias is added in the
    kernel's fp32 epilogue before the store."""
    m, k = xq.shape
    n = wq.shape[0]
    if out is not None and (out.dtype != out_dtype or out.shape != (m, n) or out.stride(1) != 1):
        raise ValueError("t10_int8.gemm: out does not match")
    f32 = out_dtype == torch.float32
    y = out if (out is not None and not f32) else torch.empty(m, n, device=xq.device, dtype=torch.float16)
    b16 = None
    if bias is not None and not f32:
        b16 = bias if bias.dtype == torch.float16 and bias.is_contiguous() else bias.half().contiguous()
    r = _lib().t10_i8_gemm(m, n, k, xq.data_ptr(), xq.stride(0), wq.data_ptr(), wq.stride(0), xs.data_ptr(),
                           ws.data_ptr(), b16.data_ptr() if b16 is not None else None, y.data_ptr(), y.stride(0), CFG,
                           _stream(xq.device))
    if r:
        raise RuntimeError(f"t10_i8_gemm failed ({r}) for M={m} N={n} K={k}")
    if not f32:
        return y
    if out is None:
        return torch.add(bias, y) if bias is not None else y.float()
    if bias is not None:
        torch.add(bias, y, out=out)
    else:
        out.copy_(y)
    return out


def linear(x, wq, ws, bias=None, out_dtype=torch.float32, out=None, smooth=None):
    xq, xs = quant_rows(x, smooth)
    return gemm(xq, xs, wq, ws, bias, out_dtype, out)


# ---------- fused elementwise kernels ----------
def _chk(r, what):
    if r:
        raise RuntimeError(f"t10_int8.{what} failed ({r})")


def _a16(t):
    return t.data_ptr() % 16 == 0


def rows_view(v, m, d):
    """A per-row-group vector for an [m, d] tensor -> (tensor, row stride, rows per row of it), or None when the
    kernels cannot read it.  Accepts [d], [1, 1, d] (one row for all), [1, R, d] (R == m: per token; R divides m:
    per group) and [1, F, 1, d] (per frame, from p100_ltx_tp._ada), fp32, last dim contiguous, 16-byte rows."""
    if v.dtype != torch.float32 or v.shape[-1] != d or v.stride(-1) != 1 or not _a16(v):
        return None
    if v.dim() == 4 and v.shape[0] == 1 and v.shape[2] == 1:
        r, ld = v.shape[1], v.stride(1)
    elif v.dim() in (1, 2, 3) and all(x == 1 for x in v.shape[:-2]):
        r = v.shape[-2] if v.dim() >= 2 else 1
        ld = v.stride(-2) if v.dim() >= 2 else d
    else:
        return None
    if r == 1:
        return v, d, m
    if m % r or ld % 4:
        return None
    return v, ld, m // r


def adaln_q8(x, scale, shift, eps=1e-6, want_out=True):
    """x [M, D] fp32 (rows 16-byte aligned) -> (rms_norm(x) * (1 + scale) + shift [fp32, or None], int8 [M, D],
    fp32 [M]): the modulated activations and their per-row int8 quantization, in one pass.  scale / shift as
    rows_view takes them (same layout for both).  Returns None when the inputs do not fit the kernel."""
    m, d = x.shape
    sv, hv = rows_view(scale, m, d), rows_view(shift, m, d)
    if (sv is None or hv is None or sv[1:] != hv[1:] or x.dtype != torch.float32 or x.stride(1) != 1
            or x.stride(0) % 4 or not _a16(x) or d % 4 or d > 8192):
        return None
    out = torch.empty(m, d, device=x.device, dtype=torch.float32) if want_out else None
    q = torch.empty(m, d, device=x.device, dtype=torch.int8)
    s = torch.empty(m, device=x.device, dtype=torch.float32)
    _chk(_lib().t10_adaln_q8(x.data_ptr(), x.stride(0), sv[0].data_ptr(), hv[0].data_ptr(), sv[1], sv[2], eps,
                             out.data_ptr() if out is not None else None, d, q.data_ptr(), s.data_ptr(), m, d,
                             _stream(x.device)), "adaln_q8")
    return out, q, s


def gelu_q8(h):
    """h [M, N] fp16 (rows 8-byte aligned) -> per-row int8 quantization of gelu_tanh(h): (int8 [M, N], fp32 [M])."""
    m, n = h.shape
    if h.dtype != torch.float16 or h.stride(1) != 1 or h.stride(0) % 4 or n % 4 or n > 8192:
        raise ValueError(f"t10_int8.gelu_q8: unsupported h {tuple(h.shape)} {h.dtype} stride {h.stride()}")
    q = torch.empty(m, n, device=h.device, dtype=torch.int8)
    s = torch.empty(m, device=h.device, dtype=torch.float32)
    _chk(_lib().t10_gelu_q8(h.data_ptr(), h.stride(0), q.data_ptr(), s.data_ptr(), m, n, _stream(h.device)), "gelu_q8")
    return q, s


def headgate_q8(o, g):
    """o [M, D] fp16 attention output (heads of D / H columns), g [M, H] fp32 gate logits -> per-row int8 of
    o * 2 * sigmoid(g) per head: (int8 [M, D], fp32 [M])."""
    m, d = o.shape
    h = g.shape[1]
    if (o.dtype != torch.float16 or g.dtype != torch.float32 or g.shape[0] != m or o.stride(1) != 1 or g.stride(1) != 1
            or o.stride(0) % 4 or d % h or (d // h) % 4 or d > 8192):
        raise ValueError(f"t10_int8.headgate_q8: unsupported o {tuple(o.shape)} {o.dtype} {o.stride()} / g "
                         f"{tuple(g.shape)} {g.dtype} {g.stride()}")
    q = torch.empty(m, d, device=o.device, dtype=torch.int8)
    s = torch.empty(m, device=o.device, dtype=torch.float32)
    _chk(_lib().t10_headgate_q8(o.data_ptr(), o.stride(0), g.data_ptr(), g.stride(0), d // h, q.data_ptr(),
                                s.data_ptr(), m, d, _stream(o.device)), "headgate_q8")
    return q, s


def resid_(x, p, bias=None, gate=None):
    """x [M, D] fp32 += gate * (p + bias) in place; p [M, D] fp16 / fp32; bias [D] fp32 or None; gate as rows_view
    takes it, or None.  Returns False (and does nothing) when the inputs do not fit the kernel."""
    m, d = x.shape
    gv = rows_view(gate, m, d) if gate is not None else (None, 0, 1)
    if (gv is None or x.dtype != torch.float32 or p.dtype not in (torch.float16, torch.float32) or p.shape != (m, d)
            or x.stride(1) != 1 or p.stride(1) != 1 or x.stride(0) % 4 or p.stride(0) % 4 or d % 4
            or not (_a16(x) and p.data_ptr() % (8 if p.dtype == torch.float16 else 16) == 0)
            or (bias is not None and (bias.dtype != torch.float32 or bias.shape != (d,) or not bias.is_contiguous()
                                      or not _a16(bias)))):
        return False
    _chk(_lib().t10_resid(x.data_ptr(), x.stride(0), p.data_ptr(), p.stride(0), int(p.dtype == torch.float16),
                          bias.data_ptr() if bias is not None else None,
                          gv[0].data_ptr() if gv[0] is not None else None, gv[1], gv[2], m, d, _stream(x.device)),
         "resid")
    return True


def sumsq(t, out):
    """out [M] fp32 = per-row sum of squares of t [M, N] (fp16 / fp32, last dim contiguous, N % 4 == 0)."""
    m, n = t.shape
    _chk(_lib().t10_sumsq(t.data_ptr(), t.stride(0), int(t.dtype == torch.float16), out.data_ptr(), m, n,
                          _stream(t.device)), "sumsq")


def norm_rope(ts, sss, ws, rot, heads, dh, mqs, inner, eps):
    """For each t in ts ([M, heads*dh] fp16 / fp32, same M): fp16 rope(t * rsqrt(ss / inner + eps) * w) stored as
    [1, heads, len, dh] blocks of mq rows (mqs: one per tensor; block c holds rows c*mq..; each block contiguous).
    rot: [M, heads, dh/2, 2, 2] fp32 contiguous (split-half rope) or None.  Two tensors of one dtype share a launch
    (and one read of rot); returns the flat fp16 outputs (block c of rows [r0, r1) is
    out[r0*heads*dh : r1*heads*dh].view(1, heads, r1 - r0, dh))."""
    if len(ts) == 2 and ts[0].dtype != ts[1].dtype:
        return [norm_rope([t], [ss], [w], rot, heads, dh, [mq], inner, eps)[0]
                for t, ss, w, mq in zip(ts, sss, ws, mqs)]
    m = ts[0].shape[0]
    outs = [torch.empty(m * heads * dh, device=t.device, dtype=torch.float16) for t in ts]
    two = len(ts) == 2
    a = (ts[0], sss[0], ws[0], outs[0], mqs[0])
    b = (ts[1], sss[1], ws[1], outs[1], mqs[1]) if two else a
    _chk(_lib().t10_norm_rope(a[0].data_ptr(), a[0].stride(0), a[1].data_ptr(), a[2].data_ptr(), a[3].data_ptr(),
                              b[0].data_ptr(), b[0].stride(0), b[1].data_ptr(), b[2].data_ptr(), b[3].data_ptr(),
                              int(two), int(ts[0].dtype == torch.float16), rot.data_ptr() if rot is not None else None,
                              m, heads, dh, a[4], b[4], float(inner), float(eps), _stream(ts[0].device)),
         "norm_rope")
    return outs
