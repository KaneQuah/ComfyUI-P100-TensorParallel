"""t10_vae.py (fused LTX-2.5 decoder blocks, Turing fp16) against the stock blocks: accuracy and speed.

    COMFYUI_DIR=/path/to/ComfyUI python tests/gpu_test_t10_vae.py [--no-time]

1. Each kernel against an fp64 reference, next to the stock fp16 ops' error on the same inputs:
   rms_mod (with / without the modulate, every channel count of the decoder), qk_rope (against comfy_kitchen's
   eager rms_rope_ with the decoder's own rope matrices), silu_mul.  The int8 outputs of rms_mod and silu_mul_q8
   (int8_gemms) against the fp64 result quantized per row: scales to 1e-5, values within one level.
2. na3d writing its output over q in a fused qkv buffer = na3d on contiguous copies (bit for bit).
3. Real decoder blocks (the LTX-2.5 video VAE, ltx-2.5-video-vae-bf16.safetensors), one of each stage, fused fp16
   and stock fp16 against the stock block in fp32 (fp32 na3d kernel): the fused error must stay within 1.5x the
   stock fp16 error; with int8 GEMMs, within 1e-2 (regression gate; measured 3.8e-4 to 3.3e-3).
4. One decode tile (latent 16x12x12: 384 px, 121 frames), fused vs stock fp16 vs fp32: PSNR, and the time.  With
   int8 GEMMs on the random latent: > 47 dB (measured 50.4; a random latent drives the decoder's activations harder
   than a real one).  LTX_LATENT=<a [1, 128, T, H, W] latent saved with torch.save, T >= 16, H, W >= 12>: also a
   real tile (its top-left corner): fused > 75 dB, int8 > 58 dB (measured 84.5 and 64.3 on a clip's latent).
The VAE file: LTX_VAE env var, else <ComfyUI>/models/vae/ltx-2.5-video-vae-bf16.safetensors.
"""
import copy
import os
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COMFY = os.environ.get("COMFYUI_DIR", "/home/kane/ai-stack/comfyui")
sys.path.insert(0, REPO)
os.chdir(COMFY)
sys.path.insert(0, COMFY)
NO_TIME = "--no-time" in sys.argv
sys.argv = [sys.argv[0], "--disable-dynamic-vram"]   # for ComfyUI's argument parser
import comfy.options  # noqa: E402
comfy.options.enable_args_parsing()
import torch  # noqa: E402
import comfy.sd  # noqa: E402
import comfy.utils  # noqa: E402
import comfy_kitchen  # noqa: E402
from comfy_kitchen.backends.eager import rope as eager_rope  # noqa: E402
from comfy.ldm.lightricks.vae import na_diffusion_decoder as nd  # noqa: E402

import p100_na3d as NA  # noqa: E402
import t10_vae  # noqa: E402

dev = torch.device("cuda:0")
if t10_vae._lib() is None or NA._fn16(dev) is None:
    sys.exit(f"FAIL: kernels missing ({t10_vae._ST['err']}; t10_na3d.cubin loaded: {NA._fn16(dev) is not None})")
g = torch.Generator(device=dev).manual_seed(0)
fails = 0


def check(ok, what):
    global fails
    print(("ok   " if ok else "FAIL ") + what, flush=True)
    fails += not ok


def rel(a, ref):
    return ((a.double() - ref.double()).norm() / ref.double().norm()).item()


def rn(*shape, s=1.0):
    return (torch.randn(*shape, device=dev, generator=g) * s)


# 1. kernels
for c in (256, 512, 1024, 2048):
    for with_mod in (False, True):
        m, rows_b = 3000, 1500
        x = (rn(m, c) * 3 + rn(1, c)).half()
        w = (1 + rn(c, s=0.2)).half()
        s1 = (1 + rn(2, c, s=0.3)).half().float() if with_mod else None
        sh = rn(2, c, s=0.3).half().float() if with_mod else None
        x0 = x.clone()
        y = t10_vae.rms_mod(x, w, s1, sh, rows_b)
        xb = x0
        ref = xb.double() * torch.rsqrt(xb.double().pow(2).mean(-1, keepdim=True) + 1e-6) * w.double()
        stock = nd.rms_norm(xb, w)
        if with_mod:
            bi = torch.arange(m, device=dev) // rows_b
            ref = ref * s1.double()[bi] + sh.double()[bi]
            stock = stock * s1.half()[bi] + sh.half()[bi]
        e, es = rel(y, ref), rel(stock, ref)
        check(torch.equal(x, x0) and e < 1e-3 and e <= 1.1 * es,
              f"rms_mod C={c} modulate={with_mod}: rel {e:.2e} (stock fp16 ops {es:.2e})")

nh, t, h, w_ = 4, 5, 6, 7
a = nd.NeighborhoodAttention3D(nh * 64, (3, 3, 3)).to(dev)
inv = tuple(nd.rope_inv_freqs(d, a.rope_base, device=dev) for d in a.rope_split)
tables = nd._rope_tables((t, h, w_), inv, dev)
n = t * h * w_
qkv = (rn(n, 3 * nh * 64) * 2).half()
qw = (1 + rn(64, s=0.2)).half() * 0.125
kw = (1 + rn(64, s=0.2)).half()
q0 = qkv[:, :nh * 64].reshape(1, n, nh, 64).clone()
k0 = qkv[:, nh * 64:2 * nh * 64].reshape(1, n, nh, 64).clone()
v0 = qkv[:, 2 * nh * 64:].clone()
freqs = nd._rope_matrices_slice(tables, 0, t, h, w_)
qs, ks_ = q0.clone(), k0.clone()
eager_rope.rms_rope_(qs, ks_, freqs, qw, kw)


def rope_ref(x, wt):
    xd = x.double()
    xd = xd * torch.rsqrt(xd.pow(2).mean(-1, keepdim=True) + 1e-6) * wt.double()
    xd = xd.reshape(*x.shape[:-1], 32, 1, 2)
    f = freqs.double()
    return (f[..., 0] * xd[..., 0] + f[..., 1] * xd[..., 1]).reshape(x.shape)


t10_vae.qk_rope(qkv, nh, qw, kw, tables, (t, h, w_))
qf, kf = qkv[:, :nh * 64].reshape(1, n, nh, 64), qkv[:, nh * 64:2 * nh * 64].reshape(1, n, nh, 64)
for nm, got, st, x0_, wt in (("q", qf, qs, q0, qw), ("k", kf, ks_, k0, kw)):
    e, es = rel(got, rope_ref(x0_, wt)), rel(st, rope_ref(x0_, wt))
    check(e < 1e-3 and e <= 1.05 * es, f"qk_rope {nm}: rel {e:.2e} (comfy_kitchen eager rms_rope_ {es:.2e})")
check(torch.equal(qkv[:, 2 * nh * 64:], v0), "qk_rope leaves v alone")

gt, ut = (rn(777, 1024, s=3).half() for _ in range(2))
ref = gt.double() * torch.sigmoid(gt.double()) * ut.double()
stock = torch.nn.functional.silu(gt) * ut
gg = gt.clone()
t10_vae.silu_mul_(gg, ut)
e, es = rel(gg, ref), rel(stock, ref)
check(e < 1e-3 and e <= 1.05 * es, f"silu_mul: rel {e:.2e} (stock fp16 ops {es:.2e})")



def q8_check(q, qs, ref, what):
    """int8 rows (q, qs) against fp64 ref quantized the same way: s = max|row| / 127, q = round(row / s)."""
    s_ref = ref.abs().amax(-1) / 127.0
    q_ref = torch.round(ref / s_ref[:, None])
    es = ((qs.double() - s_ref).abs() / s_ref).max().item()
    dq = (q.double() - q_ref).abs()
    check(es < 1e-5 and dq.max().item() <= 1 and (dq > 0).double().mean().item() < 1e-3,
          f"{what}: scale rel {es:.1e}, int8 off by one in {(dq > 0).double().mean().item() * 100:.3f}% "
          f"(max {dq.max().item():.0f})")


for c in (256, 2048):
    m, rows_b = 3000, 1500
    x = (rn(m, c) * 3 + rn(1, c)).half()
    w = (1 + rn(c, s=0.2)).half()
    s1, sh = (1 + rn(2, c, s=0.3)).half().float(), rn(2, c, s=0.3).half().float()
    q8 = (torch.empty(m, c, device=dev, dtype=torch.int8), torch.empty(m, device=dev))
    t10_vae.rms_mod(x, w, s1, sh, rows_b, q8=q8)
    bi = torch.arange(m, device=dev) // rows_b
    ref = x.double() * torch.rsqrt(x.double().pow(2).mean(-1, keepdim=True) + 1e-6) * w.double()
    q8_check(*q8, ref * s1.double()[bi] + sh.double()[bi], f"rms_mod int8 C={c}")
for n in (1024, 4096, 264):   # one warp per row in registers; the two-pass loop (wide, and n not 256 * k)
    gu = (rn(777, 2 * n, s=3)).half()
    ga, ua = gu[:, :n], gu[:, n:]
    q8 = (torch.empty(777, n, device=dev, dtype=torch.int8), torch.empty(777, device=dev))
    t10_vae.silu_mul_q8(ga, ua, *q8)
    q8_check(*q8, ga.double() * torch.sigmoid(ga.double()) * ua.double(), f"silu_mul_q8 n={n} (g, u in one buffer)")

# 2. na3d over q in a fused buffer
for shape, ks in (((1, 13, 24, 24, 4, 64), (11, 11, 11)), ((1, 9, 12, 12, 8, 64), (3, 5, 5))):
    b, tt, hh, ww, nh2, _ = shape
    buf = rn(b * tt * hh * ww, 3 * nh2 * 64).half()
    q6 = buf.view(b, tt, hh, ww, 3, nh2, 64)
    q, k, v = (q6[:, :, :, :, i] for i in range(3))
    ref = NA.na3d(q.contiguous(), k.contiguous(), v.contiguous(), list(ks), None, 1.0)
    NA.na3d(q, k, v, list(ks), None, 1.0, out=q)
    check(torch.equal(q6[:, :, :, :, 0], ref) and torch.equal(q6[:, :, :, :, 1].contiguous(), k.contiguous()),
          f"na3d over q in a qkv buffer {shape} k{ks}: identical to contiguous inputs")

# 3. real blocks
path = os.environ.get("LTX_VAE") or os.path.join(COMFY, "models", "vae", "ltx-2.5-video-vae-bf16.safetensors")
sd, meta = comfy.utils.load_torch_file(path, return_metadata=True)
vae = comfy.sd.VAE(sd=sd, metadata=meta, dtype=torch.float16, device=dev)
fsm = vae.first_stage_model.to(dev)
dec = fsm.decoder
orig_na = comfy_kitchen.na3d
comfy_kitchen.na3d = lambda q, k, v, ks, c=None, s=None: NA.na3d(q, k, v, ks, c, s, _fallback=orig_na)

cases = [(dec.det_stages[i][0], (1, tt, hh, ww)) for i, (tt, hh, ww) in
         enumerate([(6, 12, 12), (6, 16, 16), (9, 16, 16), (9, 24, 24)])]
cases.append((dec.diff_blocks[0], (1, 13, 24, 24)))
with torch.inference_mode():
    for blk, grid in cases:
        c = blk.attn.dim
        x = rn(*grid, c).half()
        args16, args32 = (), ()
        if isinstance(blk, nd.DiffusionNABlock):
            ctx = rn(*grid, c).half()
            t_emb = dec.t_embedder(torch.full((1,), 1000.0, device=dev), dtype=torch.float16)
            mod = dec.shared_adaln(t_emb)
            args16 = (ctx, mod)
            args32 = (ctx.float(), tuple(m_.float() for m_ in mod))
        b32 = copy.deepcopy(blk).float()
        ref = b32(x.float().clone(), *args32)
        stock = blk(x.clone(), *args16)
        with t10_vae.fused():
            calls = t10_vae._ST["calls"]
            fused = blk(x.clone(), *args16)
            took = t10_vae._ST["calls"] - calls
        with t10_vae.fused(int8=True):
            q8 = blk(x.clone(), *args16)
        e, es, e8 = rel(fused, ref), rel(stock, ref), rel(q8, ref)
        check(took == 1 and torch.isfinite(fused).all().item() and e <= 1.5 * es + 1e-4,
              f"{type(blk).__name__} {c} ch {grid}: fused rel {e:.2e}, stock fp16 {es:.2e} (vs fp32 block)")
        check(torch.isfinite(q8).all().item() and e8 < 1e-2, f"  ... int8 GEMMs rel {e8:.2e}")
        del b32

    # 4. one tile
    torch.manual_seed(0)
    z = rn(1, 128, 16, 12, 12).half()
    out_s = fsm.decode(z)
    with t10_vae.fused():
        out_f = fsm.decode(z)
    with t10_vae.fused(int8=True):
        out_8 = fsm.decode(z)
    f32 = copy.deepcopy(fsm).float()
    out_r = f32.decode(z.float())
    real = None
    if os.environ.get("LTX_LATENT"):
        zr = torch.load(os.environ["LTX_LATENT"])[:, :, :16, :12, :12].contiguous().to(dev)
        real = [f32.decode(zr.float())]
        with t10_vae.fused():
            real.append(fsm.decode(zr.half()))
        with t10_vae.fused(int8=True):
            real.append(fsm.decode(zr.half()))
    del f32
    torch.cuda.empty_cache()

    def psnr(a, ref):
        mse = (a.float() - ref.float()).pow(2).mean().item()
        return 10 * torch.log10(torch.tensor(4.0 / mse)).item()

    pf, ps = psnr(out_f, out_r), psnr(out_s, out_r)
    check(torch.isfinite(out_f).all().item() and pf > 70 and pf > ps - 1.5,
          f"one tile {tuple(out_f.shape)}: fused {pf:.1f} dB, stock fp16 {ps:.1f} dB vs fp32; fused vs stock "
          f"{psnr(out_f, out_s):.1f} dB")
    p8 = psnr(out_8, out_r)
    check(torch.isfinite(out_8).all().item() and p8 > 47, f"one tile, int8 GEMMs: {p8:.1f} dB vs fp32 (random latent)")
    if real is not None:
        pr, p8r = psnr(real[1], real[0]), psnr(real[2], real[0])
        check(pr > 75 and p8r > 58, f"real tile: fused {pr:.1f} dB, int8 GEMMs {p8r:.1f} dB vs fp32")
    if not NO_TIME:
        for nm, ctx_ in (("stock fp16", None), ("fused", t10_vae.fused),
                         ("fused + int8 GEMMs", lambda: t10_vae.fused(int8=True))):
            cm = ctx_() if ctx_ else None
            if cm:
                cm.__enter__()
            fsm.decode(z)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats(dev)
            t0 = time.time()
            fsm.decode(z)
            torch.cuda.synchronize()
            print(f"     tile {nm}: {time.time() - t0:.2f} s, peak {torch.cuda.max_memory_allocated(dev) / 2**30:.2f} GiB")
            if cm:
                cm.__exit__(None, None, None)

print("PASS" if not fails else f"FAIL ({fails})")
sys.exit(1 if fails else 0)
