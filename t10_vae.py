"""Fused LTX-2.5 video-VAE decoder blocks for Turing (fp16, sm_75): kernels/t10_vae.so through ctypes.

LTX-2.5's decoder (comfy/ldm/lightricks/vae/na_diffusion_decoder.py) is a neighborhood-attention transformer, and
~90% of a decode tile is its last stage: 8 blocks of 256 channels over every 4x4-pixel patch (1.1M tokens for a
384 px, 121-frame tile).  At 256 channels the GEMMs are short, and the elementwise passes between them (RMSNorm,
AdaLN modulate, the q/k/v split copies, q/k RMSNorm + RoPE through comfy_kitchen's eager path, SiLU x up, the
residual adds) took more time than the GEMMs.  The fused blocks run, per block:
    x += ctx @ Wc^T + bc
    y = rms_mod(x)                     rmsnorm(x) * w * (1 + scale) + shift, one pass
    qkv = y @ Wqkv^T + b               into one [N, 3C] buffer (in row chunks, so y stays small)
    qk_rope(qkv)                       q / k RMSNorm + RoPE in place
    na3d                               kernels/t10_na3d.cubin reads q / k / v from the buffer, writes over q
    x += o @ Wp^T + bp
    MLP in row chunks: y = rms_mod(x); g = y Wg^T; u = y Wu^T; g = silu(g) * u; x += g Wd^T
Stages 1-4 (NABlock) are the same without modulate and context.  The kernels compute in fp32 and round once where
the stock ops round after each step.  The residual adds round as the stock ones do (the branch, then x + branch):
adding inside the GEMM (addmm_ into x, bias folded into the next pass) rounds twice at the residual's magnitude, and
with cuBLAS's fp16 split-K reduction it took the blocks to 1.2-1.6x the stock fp16 error.  As it is, a block's
error against the fp32 block equals the stock fp16 block's, and a decoded tile is 77.6 dB from the fp32 decode
(stock fp16: 77.2 dB; tests/gpu_test_t10_vae.py).
int8=True (VAEDecodeTiledMultiGPU's int8_gemms) moves qkv, gate+up (one GEMM) and down to int8 tensor cores
(t10_int8's GEMM, per-token activation and per-channel weight scales).  rms_mod and silu_mul_q8 write their output as
int8 rows with a scale per row, so no separate quantize pass runs; without that pass the int8 GEMMs' gain was all
spent.  A tile 2.9 -> 2.6 s; a real tile 64 dB from the fp32 decode instead of 84.
    with t10_vae.fused(): ... decode ...   # NABlock / DiffusionNABlock run fused for fp16 CUDA inputs on sm_7x
Anything else (fp32 VAE, another card, no library, an unexpected shape) runs the stock forward.
Build: kernels/build.sh.
"""
import contextlib
import ctypes
import importlib.util
import os
import sys
import threading

import torch

_SO = os.environ.get("T10_VAE_SO") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels",
                                                   "t10_vae.so")
_ST = {"lib": None, "off": False, "err": None, "depth": 0, "saved": None, "calls": 0, "int8": False}
# The linears int8=True moves: qkv, gate+up, down, whose inputs the fused kernels quantize as they write them.  The
# attention and context projections stay fp16: a separate quantize pass costs more than their int8 GEMM saves.
I8_GEMMS = set(os.environ.get("T10_VAE_I8", "qkv,gu,down").split(","))
_LOCK = threading.Lock()
ROWS = 65536          # row chunk for the pre-attention norm and the MLP (the stock MLP_TOKEN_CHUNK)


def _lib():
    if _ST["lib"] is not None or _ST["off"]:
        return _ST["lib"]
    with _LOCK:
        if _ST["lib"] is None and not _ST["off"]:
            try:
                lib = ctypes.CDLL(_SO)
                vp, ll, i, f = ctypes.c_void_p, ctypes.c_longlong, ctypes.c_int, ctypes.c_float
                lib.t10_vae_rms_mod.argtypes = [vp, ll, vp, vp, vp, ll, ll, vp, ll, vp, vp, ll, i, f, vp]
                lib.t10_vae_qk_rope.argtypes = [vp, ll, ll, i, vp, vp] + [vp] * 6 + [i] * 6 + [f, vp]
                lib.t10_vae_silu_mul.argtypes = [vp, ll, vp, ll, ll, i, vp]
                lib.t10_vae_silu_mul_q8.argtypes = [vp, ll, vp, ll, vp, vp, ll, i, vp]
                for fn in (lib.t10_vae_rms_mod, lib.t10_vae_qk_rope, lib.t10_vae_silu_mul, lib.t10_vae_silu_mul_q8):
                    fn.restype = i
                _ST["lib"] = lib
            except OSError as e:
                _ST["off"], _ST["err"] = True, str(e)
    return _ST["lib"]


def _stream(dev):
    return ctypes.c_void_p(torch.cuda.current_stream(dev).cuda_stream)


def _chk(r, what):
    if r:
        raise RuntimeError(f"t10_vae: {what} failed ({r})")


def _p(t):
    return None if t is None else t.data_ptr()


def rms_mod(x, w, scale1=None, shift=None, rows_per_batch=None, out=None, eps=1e-6, q8=None):
    """x [M, C] fp16 (rows contiguous) -> rmsnorm(x) * w (* scale1 + shift; their row b serves x rows
    b * rows_per_batch ..).  q8 = (int8 [M, C] contiguous, fp32 [M]): the result row-quantized into those instead,
    which are returned."""
    m, c = x.shape
    sld = scale1.stride(0) if scale1 is not None else 0
    if q8 is not None:
        q, qs = q8
        _chk(_lib().t10_vae_rms_mod(x.data_ptr(), x.stride(0), w.data_ptr(), _p(scale1), _p(shift), sld,
                                    rows_per_batch or max(m, 1), None, 0, q.data_ptr(), qs.data_ptr(), m, c, eps,
                                    _stream(x.device)), "rms_mod")
        return q, qs
    y = torch.empty(m, c, device=x.device, dtype=torch.float16) if out is None else out
    _chk(_lib().t10_vae_rms_mod(x.data_ptr(), x.stride(0), w.data_ptr(), _p(scale1), _p(shift), sld,
                                rows_per_batch or max(m, 1), y.data_ptr(), y.stride(0), None, None, m, c, eps,
                                _stream(x.device)), "rms_mod")
    return y


def qk_rope(qkv, nh, qw, kw, tables, dims, eps=1e-6):
    """qkv [M, 3 * nh * 64] fp16: q and k RMSNorm (qw / kw [64]) + interleaved RoPE in place.  tables: per-axis
    (cos, sin) fp32 [length, pairs] for (t, h, w) (na_diffusion_decoder._rope_tables); dims = (T, H, W)."""
    (ct, st), (ch, sh), (cw, sw) = [(c.contiguous(), s.contiguous()) for c, s in tables]
    _chk(_lib().t10_vae_qk_rope(qkv.data_ptr(), qkv.stride(0), qkv.shape[0], nh, qw.data_ptr(), kw.data_ptr(),
                                ct.data_ptr(), st.data_ptr(), ch.data_ptr(), sh.data_ptr(), cw.data_ptr(),
                                sw.data_ptr(), *dims, ct.shape[1], ch.shape[1], cw.shape[1], eps,
                                _stream(qkv.device)), "qk_rope")


def silu_mul_(g, u):
    """g = silu(g) * u in place; g, u [M, N] fp16 with contiguous rows, N % 8 == 0."""
    _chk(_lib().t10_vae_silu_mul(g.data_ptr(), g.stride(0), u.data_ptr(), u.stride(0), g.shape[0], g.shape[1],
                                 _stream(g.device)), "silu_mul")
    return g


def silu_mul_q8(g, u, q, qs):
    """(q int8 [M, N] contiguous, qs fp32 [M]) = row-quantized silu(g) * u; g, u [M, N] fp16, contiguous rows."""
    _chk(_lib().t10_vae_silu_mul_q8(g.data_ptr(), g.stride(0), u.data_ptr(), u.stride(0), q.data_ptr(), qs.data_ptr(),
                                    g.shape[0], g.shape[1], _stream(g.device)), "silu_mul_q8")
    return q, qs


def _i8mod():
    """t10_int8 (int8 GEMM, kernels/t10_int8/t10_int8.so), loaded once by file like the other sibling modules."""
    mod = sys.modules.get("t10_int8")
    if mod is None:
        here = os.path.dirname(os.path.abspath(__file__))
        spec = importlib.util.spec_from_file_location("t10_int8", os.path.join(here, "t10_int8.py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        sys.modules["t10_int8"] = mod
    return mod


_W8 = {}   # int8 weights while fused(int8=True) is open: (tag, weight ids, device) -> (storage, int8 [N, K], fp32 [N])


def _wq8(tag, *ws):
    """int8 weights (one scale per output row) of the row-concatenation of ws.  Cached until the outermost fused()
    exits, so they hold no memory while the VAE sits offloaded; re-quantizing all of them takes ~30 ms per card."""
    key = (tag, tuple(id(w) for w in ws), ws[0].device)
    ver = tuple((w.data_ptr(), w.shape) for w in ws)   # no _version: the replicas' weights are inference tensors
    hit = _W8.get(key)
    if hit is not None and hit[0] == ver:
        return hit[1], hit[2]
    wq, sw = _i8mod().quantize_weight(torch.cat(ws) if len(ws) > 1 else ws[0])
    _W8[key] = (ver, wq, sw)
    return wq, sw


def _i8(name):
    return _ST["int8"] and name in I8_GEMMS


def _fp16_on(dev, *ts):
    return all(t is None or (t.dtype == torch.float16 and t.device == dev) for t in ts)


def _ok(block, x):
    """The fused path takes this call: fp16 CUDA x on a Turing card with the kernels, fp16 weights on that card."""
    if not (x.is_cuda and x.dtype == torch.float16 and x.dim() == 5 and x.is_contiguous()):
        return False
    if torch.cuda.get_device_capability(x.device)[0] != 7 or _lib() is None:
        return False
    a, mlp = block.attn, block.mlp
    c = x.shape[-1]
    if c not in (256, 512, 1024, 2048) or a.head_dim != 64 or a.dim != c or sum(a.rope_split) != 64:
        return False
    if mlp.w_up.weight.shape[0] % 8:
        return False
    import p100_na3d as NA
    if NA._fn16(x.device) is None:
        return False
    ws = [block.norm1.weight, block.norm2.weight, a.qkv.weight, a.qkv.bias, a.proj.weight, a.proj.bias,
          a.q_norm.weight, a.k_norm.weight, mlp.w_up.weight, mlp.w_gate.weight, mlp.w_down.weight]
    if hasattr(block, "context_proj"):
        ws += [block.context_proj.weight, block.context_proj.bias, block.scale_shift_table]
    return _fp16_on(x.device, *ws)


def _attention(a, x, norm_w, scale1, shift):
    """x [B, T, H, W, C] += attention(rms_mod(x)) with the stock module a's weights."""
    import p100_na3d as NA
    from comfy.ldm.lightricks.vae import na_diffusion_decoder as nd
    b, t, h, w, c = x.shape
    n = b * t * h * w
    x2 = x.view(n, c)
    qkv = torch.empty(n, 3 * c, device=x.device, dtype=torch.float16)
    if _i8("qkv"):
        I8 = _i8mod()
        wq8, ws8 = _wq8("qkv", a.qkv.weight)
        q8 = torch.empty(min(ROWS, n), c, device=x.device, dtype=torch.int8)
        s8 = torch.empty(min(ROWS, n), device=x.device, dtype=torch.float32)
        for r0 in range(0, n, ROWS):
            r1 = min(r0 + ROWS, n)
            rms_mod(x2[r0:r1], norm_w, scale1, shift, t * h * w, q8=(q8[:r1 - r0], s8[:r1 - r0]))
            I8.gemm(q8[:r1 - r0], s8[:r1 - r0], wq8, ws8, a.qkv.bias, torch.float16, out=qkv[r0:r1])
        del q8, s8
    else:
        y = torch.empty(min(ROWS, n), c, device=x.device, dtype=torch.float16)
        wq, bq = a.qkv.weight.t(), a.qkv.bias
        for r0 in range(0, n, ROWS):
            r1 = min(r0 + ROWS, n)
            yc = rms_mod(x2[r0:r1], norm_w, scale1, shift, t * h * w, out=y[:r1 - r0])
            torch.addmm(bq, yc, wq, out=qkv[r0:r1])
        del y
    inv = tuple(nd.rope_inv_freqs(d, a.rope_base, device=x.device) for d in a.rope_split)
    tables = nd._rope_tables((t, h, w), inv, x.device)
    qw = (a.q_norm.weight.detach() * a.scale).to(torch.float16)
    qk_rope(qkv, a.num_heads, qw, a.k_norm.weight.detach().to(torch.float16), tables, (t, h, w))
    q6 = qkv.view(b, t, h, w, 3, a.num_heads, a.head_dim)
    q, k, v = q6[:, :, :, :, 0], q6[:, :, :, :, 1], q6[:, :, :, :, 2]
    NA.na3d(q, k, v, list(a.kernel_size), None, 1.0, out=q)
    for r0 in range(0, n, ROWS):
        x2[r0:r0 + ROWS] += torch.addmm(a.proj.bias, qkv[r0:r0 + ROWS, :c], a.proj.weight.t())


def _mlp(mlp, x, norm_w, scale1, shift):
    """x += SwiGLU(rms_mod(x)) in row chunks."""
    b, t, h, w, c = x.shape
    n = b * t * h * w
    x2 = x.view(n, c)
    hd = mlp.w_gate.weight.shape[0]
    gu8, dn8 = _i8("gu"), _i8("down")
    rows = min(ROWS, n)
    if gu8 or dn8:
        I8 = _i8mod()
        s8 = torch.empty(rows, device=x.device, dtype=torch.float32)
    if gu8:   # gate and up as one int8 GEMM -> [g | u]
        wgu, sgu = _wq8("gu", mlp.w_gate.weight, mlp.w_up.weight)
        q8 = torch.empty(rows, c, device=x.device, dtype=torch.int8)
    else:
        y = torch.empty(rows, c, device=x.device, dtype=torch.float16)
    if dn8:
        wdn, sdn = _wq8("down", mlp.w_down.weight)
        h8 = torch.empty(rows, hd, device=x.device, dtype=torch.int8)
    for r0 in range(0, n, ROWS):
        r1 = min(r0 + ROWS, n)
        xc = x2[r0:r1]
        if gu8:
            rms_mod(xc, norm_w, scale1, shift, t * h * w, q8=(q8[:r1 - r0], s8[:r1 - r0]))
            gu = I8.gemm(q8[:r1 - r0], s8[:r1 - r0], wgu, sgu, None, torch.float16)
            g, u = gu[:, :hd], gu[:, hd:]
        else:
            yc = rms_mod(xc, norm_w, scale1, shift, t * h * w, out=y[:r1 - r0])
            g = torch.mm(yc, mlp.w_gate.weight.t())
            u = torch.mm(yc, mlp.w_up.weight.t())
        if dn8:
            silu_mul_q8(g, u, h8[:r1 - r0], s8[:r1 - r0])
            del g, u
            xc += I8.gemm(h8[:r1 - r0], s8[:r1 - r0], wdn, sdn, None, torch.float16)
        else:
            silu_mul_(g, u)
            del u
            xc += torch.mm(g, mlp.w_down.weight.t())


def na_block_forward(self, x):
    """NABlock.forward, fused (stages 1-4)."""
    if not _ok(self, x):
        return _ST["saved"][0](self, x)
    _ST["calls"] += 1
    _attention(self.attn, x, self.norm1.weight, None, None)
    _mlp(self.mlp, x, self.norm2.weight, None, None)
    return x


def diffusion_na_block_forward(self, x, latent_context, modulation):
    """DiffusionNABlock.forward, fused (stage 5)."""
    if not (_ok(self, x) and latent_context.shape == x.shape and latent_context.dtype == torch.float16):
        return _ST["saved"][1](self, x, latent_context, modulation)
    _ST["calls"] += 1
    b, c = x.shape[0], x.shape[-1]

    def mod(i):   # as the stock block: modulation[i] + table[i] in fp16, then 1 + scale in fp16
        return (modulation[i] + self.scale_shift_table[i].view(1, 1, 1, 1, -1)).reshape(b, c)

    s1_msa, sh_msa = (1.0 + mod(0)).float(), mod(1).float()
    s1_mlp, sh_mlp = (1.0 + mod(3)).float(), mod(4).float()
    n = x.numel() // c
    x2, l2 = x.view(n, c), latent_context.reshape(n, c)
    for r0 in range(0, n, ROWS):
        x2[r0:r0 + ROWS] += torch.addmm(self.context_proj.bias, l2[r0:r0 + ROWS], self.context_proj.weight.t())
    _attention(self.attn, x, self.norm1.weight, s1_msa, sh_msa)
    _mlp(self.mlp, x, self.norm2.weight, s1_mlp, sh_mlp)
    return x


@contextlib.contextmanager
def fused(enable=True, int8=False):
    """NABlock / DiffusionNABlock forwards -> the fused ones while inside (class-wide; nests; thread-safe enough for
    the decode workers, which run inside one such block opened by the main thread).  int8: the linears in I8_GEMMS
    run on int8 tensor cores (t10_int8) when its library loads."""
    if not enable:
        yield
        return
    from comfy.ldm.lightricks.vae import na_diffusion_decoder as nd
    with _LOCK:
        if _ST["depth"] == 0:
            _ST["saved"] = (nd.NABlock.forward, nd.DiffusionNABlock.forward)
            nd.NABlock.forward = na_block_forward
            nd.DiffusionNABlock.forward = diffusion_na_block_forward
            _ST["int8"] = bool(int8) and _i8mod()._lib() is not None
        _ST["depth"] += 1
    try:
        yield
    finally:
        with _LOCK:
            _ST["depth"] -= 1
            if _ST["depth"] == 0:
                nd.NABlock.forward, nd.DiffusionNABlock.forward = _ST["saved"]
                _ST["int8"] = False
                _W8.clear()
