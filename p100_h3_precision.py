"""MiniMax H3 on Pascal GPUs (sm_60): fp32 residual stream, per-site matmul/attention dtype, chunked MLP; and the
cuBLAS COMPUTE_16F attention and linear primitives the tensor-parallel nodes share.

Why: sm_60 has no bf16, so ComfyUI runs H3 (bf16/fp32 only in supported_models) with an fp32 manual cast.  At
768x1344 x 124 frames (~38k tokens) the MLP's fp32 activations (fc1 out 38k x 28672 x 4 B = 4.4 GB, plus the swiglu
copies) OOM a 16 GB card.  Forcing fp16 with ModelComputeDtype fits, but the 50-block residual stream then lives in
fp16 and overflows (it reaches 7e6 by the last block): the clip decodes black (NaN).

This node replaces every DiT block through the ("dit", "double_block", i) hook H3 already exposes, with the
same math as DiTBlock.forward, except:
  stream     the residual stream's dtype (fp32 = never overflows; "model" = stock behaviour)
  matmul     the dtype fed to qkv/out_proj/fc1/fc2 ("model" = the model's compute dtype)
  attention  fp16 runs only the attention kernel in fp16 (q/k are RMS-normed, so bounded)
  attention  gemm16 = attention as batched cuBLAS COMPUTE_16F GEMMs (see below)
  linear16   qkv_fc1 = the qkv and fc1 matmuls through cuBLAS COMPUTE_16F (outputs stay < ~400, see probe)
  mlp_chunks splits the MLP over tokens so fc1/swiglu intermediates are 1/N the size
  probe      logs per-block max |x|, |attn|, |fc1|, |act|, |mlp| (one GPU sync each: tests only)

Why the 16F paths (bench/bench_attn.py, one P100 at 150 W, H3 shapes S=38400 H=56 D=128): torch gates
CUBLAS_COMPUTE_16F to cc>=7, so every fp16 matmul on a P100 runs COMPUTE_32F (<= fp32 rate) and SDPA has no flash
kernel below sm_80.  Calling cuBLAS directly reaches Pascal's 2:1 fp16 rate:
  attention  SDPA fp16 9.51 s/block (4.45 TFLOPS) -> gemm16 6.02 s/block (7.0 TFLOPS), rel err 4.7e-3 vs fp32
             (SDPA fp16: 2.9e-4).  QK^T in 16F with the softmax scale in alpha, softmax (fp32 inside), PV in 16F
             over 512-key chunks whose partials are summed in fp32: one 16F accumulation over all 38k keys would
             swamp (each P*v term is ~1/38k of the running sum, below fp16's half ulp).
  softmax    torch.softmax sends 38400-key fp16 rows to its three-pass global-memory kernel (5.7 ms per 8192 rows,
             219 GB/s).  softmax_ runs kernels/p100_softmax_rows.cubin instead: the row held on chip, read once, the
             same arithmetic in the same order -> bit-identical, 2.97 ms.  Without the cubin it uses torch.softmax.
  linears    fp32 6.9 TFLOPS -> 16F 14.8 (2.14x), rel err ~1e-2.  Only qkv and fc1: fc2/out_proj outputs reach 6e5.
             A non-finite 16F result is recomputed in fp32 (counted in the log), so an overflow cannot leak NaN.

P100GemmAttention (second node, any model): the same gemm_attention as a transformer_options
optimized_attention_override.  Unmasked batch-1 calls in [1,S,H*D] or [1,H,S,D] (cross-attention N != S included)
take the 16F path, q pre-scaled before the cast; masked/other calls go to the stock kernel.  Built for LTX-2.5.

Graph: UNET loader -> LoRA -> this node -> guider/scheduler.  Opt-in: nothing changes unless a graph uses it.
Linux only: cuBLAS and the CUDA driver are reached through ctypes (libcublas is found in /proc/self/maps).
"""
import ctypes
import logging
import os
import threading

import numpy as np
import torch

import comfy.ops
from comfy.ldm.minimax import model as h3
from comfy.quant_ops import QuantizedTensor

DT = {"fp16": torch.float16, "fp32": torch.float32, "model": None}


def _attn_fp16(func, q, k, v, *args, **kwargs):
    if q.dtype == torch.float16:
        return func(q, k, v, *args, **kwargs)
    dt = q.dtype
    return func(q.half(), k.half(), v.half(), *args, **kwargs).to(dt)


# ---- cuBLAS COMPUTE_16F through ctypes on torch's own handle (the same call as tools/ltx_fp16_hook.py) ----
_CB = None
_R16F, _C16F, _C32F = 2, 64, 68


def _cublas():
    global _CB
    if _CB is None:
        torch.cuda.current_blas_handle()
        path = [l.split()[-1] for l in open("/proc/self/maps") if "libcublas.so" in l and "Lt" not in l][0]
        cb = ctypes.CDLL(path)
        f = cb.cublasGemmStridedBatchedEx
        f.argtypes = [ctypes.c_void_p] + [ctypes.c_int] * 5 + [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_longlong,
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_longlong, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_longlong, ctypes.c_int, ctypes.c_int, ctypes.c_int]
        f.restype = ctypes.c_int
        _CB = cb
    return _CB


def _gemm(ta, tb, m, n, k, alpha, a, lda, sa, b, ldb, sb, c, ldc, sc, batch, c16=True):
    """Column-major, strided-batched C[m,n] = op(A) op(B); fp16 in/out; a/b/c are device addresses (ints)."""
    if c16:
        al, be = ctypes.c_uint16(int(np.float16(alpha).view(np.uint16))), ctypes.c_uint16(0)
    else:
        al, be = ctypes.c_float(alpha), ctypes.c_float(0.0)
    r = _cublas().cublasGemmStridedBatchedEx(
        ctypes.c_void_p(torch.cuda.current_blas_handle()), ta, tb, m, n, k, ctypes.byref(al),
        a, _R16F, lda, sa, b, _R16F, ldb, sb, ctypes.byref(be), c, _R16F, ldc, sc, batch, _C16F if c16 else _C32F, -1)
    if r:
        raise RuntimeError(f"cublasGemmStridedBatchedEx returned {r}")


# ---- row softmax: p100_softmax_rows.cubin through the CUDA driver API, on torch's context and stream ----
# Built from kernels/p100_softmax_rows.cu by kernels/build.sh (no fast-math, like torch):
#   nvcc -arch=sm_60 -cubin -O3 -DHYBRID -DMINB=2 -DFASTDIV -o p100_softmax_rows.cubin p100_softmax_rows.cu
# It copies cunn_SoftMaxForward, the kernel torch.softmax uses for fp16 rows of >= 24512 keys, so there it is
# bit-identical to torch.  Rows of 16384..24511 keys fit torch's shared-memory kernel, which sums in another order:
# the cubin takes them too (LTX stage 2 on two cards: 22000 / 27280 keys), 1.25-1.32x faster with the same error
# against an fp32 softmax but not bit-identical to torch.  Below 16384 torch's kernel is as fast or faster.
_SM_CUBIN = os.environ.get("P100_SOFTMAX_CUBIN") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels",
                                                                  "p100_softmax_rows.cubin")
_SM = {"cu": None, "fns": {}, "off": False}
_SM_LOCK = threading.Lock()
_SM_MIN, _SM_MAX = 16384, 40960   # the cubin wins from 16384 keys (see above) and holds rows below 5 x 8192


def _row_softmax_fn(dev):
    fn = _SM["fns"].get(dev.index)
    if fn is not None or _SM["off"]:
        return fn
    with _SM_LOCK:
        if dev.index in _SM["fns"]:
            return _SM["fns"][dev.index]
        try:
            cu = _SM["cu"]
            if cu is None:
                cu = ctypes.CDLL("libcuda.so.1")
                cu.cuLaunchKernel.argtypes = [ctypes.c_void_p] + [ctypes.c_uint] * 7 + [ctypes.c_void_p] * 3
                cu.cuModuleLoad.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
                cu.cuModuleGetFunction.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_char_p]
                _SM["cu"] = cu
            with torch.cuda.device(dev):
                torch.cuda.synchronize()          # makes torch's primary context current on this thread
                mod, fn = ctypes.c_void_p(), ctypes.c_void_p()
                r = cu.cuModuleLoad(ctypes.byref(mod), _SM_CUBIN.encode()) or \
                    cu.cuModuleGetFunction(ctypes.byref(fn), mod, b"softmax_rows_f16")
            if r:
                raise RuntimeError(f"CUresult {r} loading {_SM_CUBIN}")
            _SM["fns"][dev.index] = fn
            return fn
        except (OSError, RuntimeError) as e:
            logging.warning("p100_h3_precision: row softmax kernel unavailable (%s); using torch.softmax "
                            "(build it with kernels/build.sh)", e)
            _SM["off"] = True
            return None


def softmax_(x):
    """softmax over the last dim of x, in place: p100_softmax_rows.cubin for fp16 rows of 16384..40959 keys (bit-identical
    to torch.softmax from 24512, e.g. H3's 38400 keys: 1.9x; same rounding error below that), torch.softmax(out=x)
    for the rest."""
    n = x.shape[-1]
    if _SM_MIN <= n < _SM_MAX and n % 8 == 0 and x.dtype == torch.float16 and x.is_cuda and x.is_contiguous() \
            and x.data_ptr() % 16 == 0:
        fn = _row_softmax_fn(x.device)
        if fn is not None:
            rows = x.numel() // n
            if rows:
                p, c = ctypes.c_void_p(x.data_ptr()), ctypes.c_int(n)
                args = (ctypes.c_void_p * 3)(*[ctypes.cast(ctypes.byref(z), ctypes.c_void_p) for z in (p, p, c)])
                smem = 128 + 16 * 1024 + 2 * (n % 8192)   # the HYBRID build's dynamic shared memory
                r = _SM["cu"].cuLaunchKernel(fn, rows, 1, 1, 1024, 1, 1, smem,
                                             torch.cuda.current_stream(x.device).cuda_stream, args, None)
                if r:
                    raise RuntimeError(f"softmax_rows_f16 launch returned CUresult {r}")
            return x
    return torch.softmax(x, dim=-1, out=x)


_DEBUG = os.environ.get("P100_H3_ATTN_DEBUG", "") not in ("", "0")   # 1: log q/k/v magnitudes per call (GPU syncs)
# query rows per pass, heads per pass (scores = HG*MQ*S*2 B, softmax in place), keys per PV chunk.  9600/1 with the
# in-place softmax_ measured 1144 vs 1168 ms per TP block against 2048/4, with 0.92 GB of score + chunk buffers per
# card instead of 1.30.  Pass sizing does not change the numbers: every variant swept was bit-identical.
GEMM_MQ, GEMM_HG, GEMM_KC = 9600, 1, 512


def gemm_attention(q, k, v, scale, qk32=False):
    """softmax(q k^T * scale) v for fp16 q [H, S, D] and k/v [H, N, D] (any head/token strides, last dim contiguous;
    N == S for self-attention).  Returns [S, H, D] fp16.  QK^T 16F (qk32: fp32 accumulation), softmax_ (fp32 inside),
    PV 16F per key chunk with fp32 chunk sums.  The caller pre-scales q (see _attn_gemm16), so scale is normally 1."""
    h, s, d = q.shape
    n = k.shape[1]
    e = 2
    out = torch.empty(s, h, d, device=q.device, dtype=torch.float16)
    sq, tq, sk, tk, sv, tv = q.stride(0), q.stride(1), k.stride(0), k.stride(1), v.stride(0), v.stride(1)
    mq, hg, kc = min(GEMM_MQ, s), GEMM_HG, GEMM_KC
    nc, tail = divmod(n, kc)
    sc = torch.empty(hg * mq * n, device=q.device, dtype=torch.float16)
    part = torch.empty(nc + (1 if tail else 0), mq, d, device=q.device, dtype=torch.float16)
    for q0 in range(0, s, mq):
        m = min(mq, s - q0)
        for h0 in range(0, h, hg):
            g = min(hg, h - h0)
            # per head: scores (col-major n x m, ld n) = K_h^T (n x d) . Q_h (d x m); batch stride m*n, so the g
            # heads' scores are one contiguous [g, m, n] (also for a shorter last chunk) for the in-place softmax
            _gemm(1, 0, n, m, d, scale, k.data_ptr() + h0 * sk * e, tk, sk,
                  q.data_ptr() + (q0 * tq + h0 * sq) * e, tq, sq, sc.data_ptr(), n, m * n, g, c16=not qk32)
            p = softmax_(sc[:g * m * n].view(g, m, n))
            for j in range(g):
                hd, pp = h0 + j, p.data_ptr() + j * m * n * e
                if nc:   # partial_c (col-major d x m) = V_h[chunk c] (d x kc) . P_h[chunk c] (kc x m)
                    _gemm(0, 0, d, m, kc, 1.0, v.data_ptr() + hd * sv * e, tv, kc * tv,
                          pp, n, kc, part.data_ptr(), d, mq * d, nc)   # part laid out [chunk, mq, d]
                if tail:
                    _gemm(0, 0, d, m, tail, 1.0, v.data_ptr() + (nc * kc * tv + hd * sv) * e, tv, 0,
                          pp + nc * kc * e, n, 0, part[nc].data_ptr(), d, 0, 1)
                out[q0:q0 + m, hd] = torch.sum(part[:, :m], dim=0, dtype=torch.float32)
    return out


def _attn_gemm16(func, q, k, v, heads, mask=None, attn_precision=None, skip_reshape=False,
                 skip_output_reshape=False, qk32=False, **kwargs):
    """optimized_attention_override: H3 passes q/k/v as [1, H, S, D] (skip_reshape) with no mask.
    q is scaled by 1/sqrt(D) BEFORE the fp16 cast: in late blocks |q| reaches 238 and |k| 384, so an unscaled q.k
    summed in fp16 hits 9e4 > 65504 and the whole clip goes NaN (black)."""
    if mask is not None or not skip_reshape or q.dim() != 4 or q.shape[0] != 1 or kwargs.get("scale") is not None \
            or k.shape[2] != q.shape[2] or not q.is_cuda:
        return _attn_fp16(func, q, k, v, heads, mask=mask, attn_precision=attn_precision, skip_reshape=skip_reshape,
                          skip_output_reshape=skip_output_reshape, **kwargs)
    dt = q.dtype
    dbg = _DEBUG   # magnitudes per call (GPU syncs: tests only)
    if dbg:
        qn, kn = q[0].float().norm(dim=-1), k[0].float().norm(dim=-1)
        logging.info("[p100_h3] attn in: max|q| %.3g  max|k| %.3g  bound|qk|*scale %.3g  max|v| %.3g  finite %s",
                     qn.max().item(), kn.max().item(), (qn.amax(1) * kn.amax(1)).max().item() * q.shape[-1] ** -0.5,
                     v.abs().max().item(), all(bool(torch.isfinite(t).all()) for t in (q, k, v)))
    with torch.cuda.device(q.device):
        out = gemm_attention((q[0] * q.shape[-1] ** -0.5).half(), k[0].half(), v[0].half(), 1.0, qk32=qk32)
    if dbg:
        logging.info("[p100_h3] attn out: max %.3g finite %s", out.float().abs().max().item(),
                     bool(torch.isfinite(out).all()))
    if skip_output_reshape:
        return out.permute(1, 0, 2).unsqueeze(0).to(dt)
    return out.view(1, out.shape[0], -1).to(dt)


def _attn_gemm16_qk32(func, *args, **kwargs):
    return _attn_gemm16(func, *args, qk32=True, **kwargs)


# ---- the same attention for any ComfyUI model that routes through optimized_attention (LTX-2.5, ...) ----
_ANY_STATS = {"fast": 0, "stock": 0}


def attn_gemm16_any(func, q, k, v, heads, mask=None, attn_precision=None, skip_reshape=False,
                    skip_output_reshape=False, **kwargs):
    """Model-agnostic optimized_attention_override.  Unmasked batch-1 calls in [1, S, H*D] or [1, H, S, D] (k/v may be
    longer or shorter than q: cross-attention) go to gemm_attention, q pre-scaled before the fp16 cast; everything
    else (masks, batch > 1, custom scale, GQA, CPU) goes to the stock kernel unchanged."""
    if mask is not None or q.shape[0] != 1 or kwargs.get("scale") is not None or kwargs.get("enable_gqa") \
            or not q.is_cuda or q.dim() != (4 if skip_reshape else 3):
        _ANY_STATS["stock"] += 1
        return func(q, k, v, heads, mask=mask, attn_precision=attn_precision, skip_reshape=skip_reshape,
                    skip_output_reshape=skip_output_reshape, **kwargs)
    if skip_reshape:
        qh, kh, vh = q[0], k[0], v[0]
    else:
        d = q.shape[-1] // heads
        qh, kh, vh = (t[0].reshape(t.shape[1], heads, d).transpose(0, 1) for t in (q, k, v))   # [H, S, D] views
    dt = q.dtype
    with torch.cuda.device(q.device):
        out = gemm_attention((qh * qh.shape[-1] ** -0.5).half(), kh.half(), vh.half(), 1.0)
    _ANY_STATS["fast"] += 1
    if _ANY_STATS["fast"] == 1:
        logging.info("[p100_attn] gemm16 attention active (first call S=%d N=%d H=%d D=%d)",
                     qh.shape[1], kh.shape[1], qh.shape[0], qh.shape[2])
    if skip_output_reshape:
        return out.permute(1, 0, 2).unsqueeze(0).to(dt)
    return out.view(1, out.shape[0], -1).to(dt)


class P100GemmAttention:
    """Attention as cuBLAS COMPUTE_16F GEMMs for any model (LTX-2.5 measured), via transformer_options."""
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"model": ("MODEL",)}}

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "apply"
    CATEGORY = "advanced/model"
    DESCRIPTION = "P100: unmasked attention through cuBLAS COMPUTE_16F (Pascal's 2:1 fp16 rate); masked calls stay stock."

    def apply(self, model):
        m = model.clone()
        to = dict(m.model_options.get("transformer_options", {}))
        to["optimized_attention_override"] = attn_gemm16_any
        m.model_options["transformer_options"] = to
        logging.info("[p100_attn] P100GemmAttention on %s", type(m.model).__name__)
        return (m,)


# ---- 16F linears for chosen output widths, scoped to this node's blocks ----
_LIN = threading.local()      # .sizes: set of out_features to run in 16F while a patched block runs
_LIN_STATS = {"fast": 0, "retry32": 0, "skip": 0}
_prev_linear = None


def _linear16(x, w, b):
    if not (x.is_cuda and x.dtype == torch.float32):
        return None
    if isinstance(w, QuantizedTensor):
        w = w.dequantize()
    k = x.shape[-1]
    m, n = x.numel() // k, w.shape[0]
    if m < 256 or k % 8 or n % 8 or w.dim() != 2 or w.shape[1] != k or w.device != x.device:
        return None
    with torch.cuda.device(x.device):
        x2 = x.reshape(m, k).half()
        wt = w.half().t().contiguous()          # [K, N]
        y = torch.empty(m, n, device=x.device, dtype=torch.float16)
        _gemm(0, 0, n, m, k, 1.0, wt.data_ptr(), n, 0, x2.data_ptr(), k, 0, y.data_ptr(), n, 0, 1)
        del x2, wt
        if not bool(torch.isfinite(y).all()):
            _LIN_STATS["retry32"] += 1
            return None
        y = y.float()
        if b is not None:
            y += b.to(y.dtype)
    _LIN_STATS["fast"] += 1
    return y.reshape(*x.shape[:-1], n)


def _install_linear_hook():
    """Wrap torch.nn.functional.linear once (chains to whatever was there, e.g. tools/ltx_fp16_hook.py's wrapper)."""
    global _prev_linear
    if _prev_linear is not None:
        return
    _prev_linear = torch.nn.functional.linear
    errors = [0]

    def linear(input, weight, bias=None):
        sizes = getattr(_LIN, "sizes", None)
        if sizes and getattr(weight, "dim", lambda: 0)() == 2 and weight.shape[0] in sizes:
            try:
                y = _linear16(input, weight, bias)
            except Exception as ex:   # noqa: BLE001 -- never let the fast path break a render
                errors[0] += 1
                if errors[0] == 1:
                    logging.warning("[p100_h3] 16F linear failed, using stock fp32 (first error: %r)", ex)
                y = None
            if y is not None:
                return y
            _LIN_STATS["skip"] += 1
        return _prev_linear(input, weight, bias)

    torch.nn.functional.linear = linear


def _amax(t):
    return t.detach().abs().amax().float().item()


def _worst(a, b):
    """max() that keeps NaN (Python's max(0.0, nan) is 0.0)."""
    return a if a != a or (b == b and a >= b) else b


def _mlp(mlp, h, chunks, stats):
    if chunks <= 1 and stats is None:
        return mlp(h)
    out = torch.empty_like(h)
    a = 0
    for c in h.chunk(max(1, chunks), dim=0):
        if stats is None:
            y = mlp(c)
        else:
            u = mlp.fc1(c)
            stats["fc1"] = _worst(stats["fc1"], _amax(u))
            u = comfy.ops._eager_input_act(u, "swiglu")
            stats["act"] = _worst(stats["act"], _amax(u))
            y = mlp.fc2(u)
            del u
        out[a:a + c.shape[0]] = y
        a += c.shape[0]
        del y
    return out


def _block_patch(block, i, opts, probe):
    # out widths that run in 16F: qkv (3*H*D) and fc1 (2*ffn); never out_proj/fc2 (their outputs reach 6e5)
    lin16 = {block.attn.qkv_proj.out_features, block.mlp.fc1.out_features} if opts["lin16"] else None

    def run(args, extra):
        x = args["img"]
        if opts["stream"] is not None and x.dtype != opts["stream"]:
            x = x.to(opts["stream"])
        t_emb, seg, rope, to = args["t_emb"], args["mod_segments"], args["rope_freqs"], args["transformer_options"]
        mm = opts["matmul"] or rope.dtype          # the rope table is built in the model's compute dtype
        if rope.dtype != mm:
            rope = rope.to(mm)
        ov = {"fp16": _attn_fp16, "gemm16": _attn_gemm16, "gemm16qk32": _attn_gemm16_qk32}.get(opts["attn"])
        if ov is not None and (mm != torch.float16 or opts["attn"] != "fp16") \
                and "optimized_attention_override" not in to:
            to = {**to, "optimized_attention_override": ov}
        attention = args.get("attention") or block.attn
        if i == 0 and opts["lin16"]:
            logging.info("[p100_h3] 16F linears so far: %s", _LIN_STATS)
        stats = None
        if probe is not None:
            if i == 0:
                probe["step"] += 1
                spans = getattr(args.get("layout"), "segments", None) or [(0, x.shape[0], "all")]
                logging.info("[p100_h3] step %d input %s", probe["step"],
                             "  ".join(f"{k} {_amax(args['img'][a:b]):.3g}" for a, b, k in spans if b > a))
            stats = {"fc1": 0.0, "act": 0.0}

        s_msa, c_msa, g_msa, s_mlp, c_mlp, g_mlp = block.adaln_proj(t_emb)
        h = h3._mod_scale_shift(block.norm1(x), s_msa, c_msa, seg).to(mm)
        _LIN.sizes = lin16
        try:
            a = attention(h, rope_freqs=rope, transformer_options=to)
        finally:
            _LIN.sizes = None
        del h
        if stats is not None:
            stats["attn"] = _amax(a)
        x = h3._mod_gate(x, g_msa, a, seg)
        del a
        h = h3._mod_scale_shift(block.norm2(x), s_mlp, c_mlp, seg).to(mm)
        _LIN.sizes = lin16
        try:
            m = _mlp(block.mlp, h, opts["chunks"], stats)
        finally:
            _LIN.sizes = None
        del h
        if stats is not None:
            stats["mlp"] = _amax(m)
        x = h3._mod_gate(x, g_mlp, m, seg)
        if stats is not None:
            logging.info("[p100_h3] step %d blk %02d  x %.3g  attn %.3g  fc1 %.3g  act %.3g  mlp %.3g  (%s)",
                         probe["step"], i, _amax(x), stats["attn"], stats["fc1"], stats["act"], stats["mlp"],
                         str(x.dtype).replace("torch.", ""))
        return {"img": x}

    return run


class MiniMaxH3P100Precision:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL",),
            "stream": (["fp32", "model"], {"default": "fp32"}),
            "matmul": (["model", "fp32", "fp16"], {"default": "model"}),
            "attention": (["fp16", "gemm16", "gemm16qk32", "model"], {"default": "fp16"}),
            "mlp_chunks": ("INT", {"default": 4, "min": 1, "max": 64}),
            "probe": ("BOOLEAN", {"default": False}),
        }, "optional": {
            "linear16": (["off", "qkv_fc1"], {"default": "off"}),
        }}

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "apply"
    CATEGORY = "advanced/model"
    DESCRIPTION = "MiniMax H3 on GPUs without bf16: fp32 residual stream, per-site dtypes, chunked MLP."

    def apply(self, model, stream, matmul, attention, mlp_chunks, probe, linear16="off"):
        dm = model.get_model_object("diffusion_model")
        if not isinstance(dm, h3.MiniMaxH3Model):
            raise ValueError("MiniMaxH3P100Precision needs a MiniMax H3 model")
        opts = {"stream": DT[stream], "matmul": DT[matmul], "attn": attention, "chunks": mlp_chunks,
                "lin16": linear16 == "qkv_fc1"}
        if opts["lin16"]:
            _install_linear_hook()
        logging.info("[p100_h3] stream=%s matmul=%s attention=%s linear16=%s mlp_chunks=%d probe=%s",
                     stream, matmul, attention, linear16, mlp_chunks, probe)
        pr = {"step": -1} if probe else None
        m = model.clone()
        for i, blk in enumerate(dm.blocks):
            m.set_model_patch_replace(_block_patch(blk, i, opts, pr), "dit", "double_block", i)
        return (m,)


NODE_CLASS_MAPPINGS = {"MiniMaxH3P100Precision": MiniMaxH3P100Precision, "P100GemmAttention": P100GemmAttention}
NODE_DISPLAY_NAME_MAPPINGS = {"MiniMaxH3P100Precision": "MiniMax H3 P100 Precision",
                              "P100GemmAttention": "P100 GEMM Attention (16F)"}
