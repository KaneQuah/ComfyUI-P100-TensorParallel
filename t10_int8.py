"""int8 tensor-core linears for Turing (sm_75, e.g. Tesla T10 / T4): kernels/t10_int8/t10_int8.so through ctypes.

    wq, ws = quantize_weight(w)            # w [N, K] -> int8 [N, K] + fp32 [N]: one scale per output channel
    y = linear(x, wq, ws, bias=None, out_dtype=torch.float32, out=None, smooth=None)
                                           # x [M, K] fp32/fp16: per-row (token) int8 on the fly, int32 sums,
                                           # y = sums * s_x[m] * s_w[n] in fp32, stored fp16; out_dtype fp32 then
                                           # casts (+ bias in fp32), as the fp16 path does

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
_ST = {"lib": None, "off": False, "err": None}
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
                _ST["lib"] = lib
            except OSError as e:
                _ST["off"], _ST["err"] = True, str(e)
    return _ST["lib"]


def available(dev):
    dev = torch.device(dev)
    if dev.type != "cuda" or torch.cuda.get_device_capability(dev)[0] != 7:
        return False
    return _lib() is not None


def quantize_weight(w):
    """w [N, K] (any float dtype, on the target device) -> (int8 [N, K], fp32 [N]) with w ~ s[:, None] * q."""
    w = w.float()
    s = w.abs().amax(dim=1).clamp_min(1e-30) / 127.0
    q = torch.round(w / s[:, None]).clamp_(-127, 127).to(torch.int8)
    return q.contiguous(), s.contiguous()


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
