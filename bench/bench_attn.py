"""H3-shaped attention and linear timings on one P100 (sm_60), stock SDPA vs batched cuBLAS GEMM attention.

    python bench/bench_attn.py [tokens=38400] [heads=56]

Why: torch 2.14 gates CUBLAS_COMPUTE_16F to cc>=7, so on a P100 every fp16 matmul runs COMPUTE_32F at or below the
fp32 rate, and SDPA has no flash kernel below sm_80.  Calling cuBLAS directly with COMPUTE_16F reaches Pascal's 2:1
fp16 rate (1.9x measured on the LTX DiT linears).  Variants, all on q/k/v laid out like H3's qkv buffer
([S, 3*H*D] with q/k/v as strided [S, H, D] views):
  sdpa16   F.scaled_dot_product_attention in fp16 (MiniMaxH3P100Precision attention=fp16)
  sdpa32   same in fp32 (stock H3 on a P100)
  gemm_a   QK^T 16F (scale folded into alpha), torch.softmax (fp32 internally), PV with fp32 accumulation
  gemm_b   as gemm_a but PV 16F over key chunks of KC, chunk partials summed in fp32
Linears: fp32 F.linear vs cuBLAS 16F at H3's qkv / fc1 / fc2 / out_proj shapes.
"""
import ctypes
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

S = int(sys.argv[1]) if len(sys.argv) > 1 else 38400
H = int(sys.argv[2]) if len(sys.argv) > 2 else 56
D, HID, FFN = 128, 5376, 14336
dev = torch.device("cuda:0")
torch.manual_seed(0)

_cb = None


def cb():
    global _cb
    if _cb is None:
        torch.cuda.current_blas_handle()
        path = [l.split()[-1] for l in open("/proc/self/maps") if "libcublas.so" in l and "Lt" not in l][0]
        _cb = ctypes.CDLL(path)
        f = _cb.cublasGemmStridedBatchedEx
        f.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                      ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_longlong,
                      ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_longlong, ctypes.c_void_p,
                      ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_longlong, ctypes.c_int, ctypes.c_int,
                      ctypes.c_int]
        f.restype = ctypes.c_int
    return _cb


R16F, C16F, C32F = 2, 64, 68


def gemm(ta, tb, m, n, k, alpha, a, lda, sa, b, ldb, sb, c, ldc, sc, batch, c16=True):
    """Column-major C[m,n] = op(A) op(B), fp16 in/out; pointers are ints (data_ptr + byte offsets)."""
    if c16:
        al = ctypes.c_uint16(int(np.float16(alpha).view(np.uint16)))
        be = ctypes.c_uint16(0)
    else:
        al, be = ctypes.c_float(alpha), ctypes.c_float(0.0)
    r = cb().cublasGemmStridedBatchedEx(ctypes.c_void_p(torch.cuda.current_blas_handle()), ta, tb, m, n, k,
                                        ctypes.byref(al), a, R16F, lda, sa, b, R16F, ldb, sb, ctypes.byref(be),
                                        c, R16F, ldc, sc, batch, C16F if c16 else C32F, -1)
    if r:
        raise RuntimeError(f"cublasGemmStridedBatchedEx {r}")


def gemm_attention(q, k, v, out, scale, pv16=False, mq=2048, hg=8, kc=512):
    """q/k/v: [S, H, D] fp16 views (token stride ld, head stride D); out: [S, H, D] fp16 contiguous-ish view."""
    s, h, d = q.shape
    ldq, ldk, ldv, ldo = q.stride(0), k.stride(0), v.stride(0), out.stride(0)
    e = 2  # bytes per fp16
    sc = torch.empty(hg, mq, s, device=q.device, dtype=torch.float16)
    for q0 in range(0, s, mq):
        m = min(mq, s - q0)
        for h0 in range(0, h, hg):
            g = min(hg, h - h0)
            # scores[hh, i, j] (row-major [g, m, s]) = col-major [s, m] per head = K_h^T(s x d) * Q_h(d x m)
            gemm(1, 0, s, m, d, scale, k.data_ptr() + h0 * d * e, ldk, d,
                 q.data_ptr() + (q0 * ldq + h0 * d) * e, ldq, d, sc.data_ptr(), s, mq * s, g)
            p = torch.softmax(sc[:g, :m], dim=-1)          # fp16 in/out, fp32 inside
            if not pv16:
                # out_h (col-major d x m, ld ldo) = V_h (d x s, ld ldv) * P_h (s x m, ld s)
                gemm(0, 0, d, m, s, 1.0, v.data_ptr() + h0 * d * e, ldv, d, p.data_ptr(), s, m * s,
                     out.data_ptr() + (q0 * ldo + h0 * d) * e, ldo, d, g, c16=False)
            else:
                nc, tail = divmod(s, kc)
                part = torch.empty(nc + (1 if tail else 0), m, d, device=q.device, dtype=torch.float16)
                for hh in range(g):
                    hd = h0 + hh
                    if nc:
                        gemm(0, 0, d, m, kc, 1.0, v.data_ptr() + hd * d * e, ldv, kc * ldv,
                             p.data_ptr() + hh * m * s * e, s, kc, part.data_ptr(), d, m * d, nc)
                    if tail:
                        gemm(0, 0, d, m, tail, 1.0, v.data_ptr() + (nc * kc * ldv + hd * d) * e, ldv, 0,
                             p.data_ptr() + (hh * m * s + nc * kc) * e, s, 0, part[nc:].data_ptr(), d, 0, 1)
                    out[q0:q0 + m, hd] = part.float().sum(0).half()
            del p


def timed(fn, reps=2):
    fn()
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(reps):
        fn()
    torch.cuda.synchronize()
    return (time.time() - t0) / reps


def linear16(x, wt):
    """y[M,N] = x[M,K] @ wt[K,N], cuBLAS COMPUTE_16F (the call tools/ltx_fp16_hook.py makes)."""
    M, K = x.shape
    N = wt.shape[1]
    y = torch.empty(M, N, device=x.device, dtype=torch.float16)
    gemm(0, 0, N, M, K, 1.0, wt.data_ptr(), N, 0, x.data_ptr(), K, 0, y.data_ptr(), N, 0, 1)
    return y


def main():
    print(f"S={S} H={H} D={D} on {torch.cuda.get_device_name(0)}", flush=True)
    scale = D ** -0.5
    # H3-like qkv buffer: q/k RMS-normed per head (unit RMS * gain ~1), v ~ N(0, 1)
    qkv = torch.randn(S, 3 * H * D, device=dev, dtype=torch.float16)
    q = qkv[:, :H * D].view(S, H, D)
    k = qkv[:, H * D:2 * H * D].view(S, H, D)
    v = qkv[:, 2 * H * D:].view(S, H, D)
    flops = 4 * S * S * D * H

    # reference: fp32 SDPA on a slice of queries (full S keys), for accuracy only
    nq = 2048
    with torch.no_grad():
        ref = F.scaled_dot_product_attention(q[:nq].float().transpose(0, 1).unsqueeze(0),
                                             k.float().transpose(0, 1).unsqueeze(0),
                                             v.float().transpose(0, 1).unsqueeze(0))[0].transpose(0, 1)

    def err(o):
        o = o[:nq].float()
        return ((o - ref).norm() / ref.norm()).item()

    res = {}
    with torch.no_grad():
        o16 = None

        def sdpa16():
            nonlocal o16
            o16 = F.scaled_dot_product_attention(q.transpose(0, 1).unsqueeze(0), k.transpose(0, 1).unsqueeze(0),
                                                 v.transpose(0, 1).unsqueeze(0))[0].transpose(0, 1)
        t = timed(sdpa16, 1)
        res["sdpa16"] = (t, err(o16))
        del o16
        torch.cuda.empty_cache()

        q32, k32, v32 = (x.float().transpose(0, 1).unsqueeze(0) for x in (q, k, v))
        o32 = None

        def sdpa32():
            nonlocal o32
            o32 = F.scaled_dot_product_attention(q32, k32, v32)[0].transpose(0, 1)
        t = timed(sdpa32, 1)
        res["sdpa32"] = (t, err(o32))
        del q32, k32, v32, o32
        torch.cuda.empty_cache()

        out = torch.empty(S, H, D, device=dev, dtype=torch.float16)
        for name, kw in (("gemm_a", {}), ("gemm_b", {"pv16": True}), ("gemm_b_kc256", {"pv16": True, "kc": 256})):
            t = timed(lambda: gemm_attention(q, k, v, out, scale, **kw), 1)
            res[name] = (t, err(out))
        for name, (t, e) in res.items():
            print(f"attention {name:13s} {t:7.2f} s/block  {flops / t / 1e12:5.2f} TFLOPS  rel err vs fp32 {e:.2e}"
                  f"  -> {t * 50:6.0f} s per H3 step (50 blocks)", flush=True)
        del qkv, q, k, v, out
        torch.cuda.empty_cache()

        # linears at H3 shapes (fp32 stock vs 16F)
        for name, (kin, nout) in {"qkv": (HID, 3 * H * D), "fc1": (HID, 2 * FFN), "fc2": (FFN, HID),
                                  "out_proj": (H * D, HID)}.items():
            m = min(S, 16384)
            x32 = torch.randn(m, kin, device=dev)
            w32 = torch.randn(nout, kin, device=dev) * kin ** -0.5
            t32 = timed(lambda: F.linear(x32, w32))
            x16, wt16 = x32.half(), w32.t().contiguous().half()
            t16 = timed(lambda: linear16(x16, wt16))
            y32, y16 = F.linear(x32, w32), linear16(x16, wt16).float()
            e = ((y16 - y32).norm() / y32.norm()).item()
            fl = 2 * m * kin * nout
            print(f"linear {name:8s} [{m}x{kin}]x[{kin}x{nout}]  fp32 {fl / t32 / 1e12:5.2f} TFLOPS  16F {fl / t16 / 1e12:5.2f}"
                  f" TFLOPS  ({t32 / t16:.2f}x)  rel err {e:.1e}  -> per step at S={S}: fp32 {t32 * S / m * 50:5.0f} s,"
                  f" 16F {t16 * S / m * 50:5.0f} s", flush=True)
            del x32, w32, x16, wt16, y32, y16
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
