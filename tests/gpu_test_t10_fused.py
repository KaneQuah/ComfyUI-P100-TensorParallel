"""t10_int8's fused elementwise kernels on one Turing card against the ATen expressions they replace, then speed.

    COMFYUI_DIR=~/ai-stack/comfyui python tests/gpu_test_t10_fused.py [--no-speed]

adaln_q8 / gelu_q8: the fp32 values to ~1e-6, and the int8 rows equal to quant_rows of the reference values (a code
may differ by one where the two fp32 results straddle a rounding boundary).  resid_, sumsq: to fp32 rounding.
norm_rope: against q * rsqrt(ss / inner + eps) * w through ComfyUI's split-half rope, cast to fp16, for every query
chunk layout.  Scale / gate layouts: one row for all, per frame (non-contiguous rows, as p100_ltx_tp._ada makes
them), per token.
"""
import os
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
COMFY = os.path.expanduser(os.environ.get("COMFYUI_DIR") or sys.exit("set COMFYUI_DIR to your ComfyUI checkout"))
sys.path.insert(0, COMFY)
import t10_int8 as T  # noqa: E402
import comfy.ldm.lightricks.model as ltxm  # noqa: E402

dev = torch.device("cuda:0")
assert T.available(dev), f"t10_int8 not available: {T._ST['err']}"
torch.manual_seed(0)
fails = 0


def check(name, ok, info=""):
    global fails
    fails += not ok
    print(f"{'ok  ' if ok else 'FAIL'} {name} {info}", flush=True)


def rel(a, b):
    return ((a.float() - b.float()).abs().max() / b.float().abs().max().clamp_min(1e-30)).item()


def q_close(q, s, ref):
    """int8 rows q, s against quant_rows(ref): scales to 1e-6, codes equal or one apart on a few elements."""
    rq, rs = T.quant_rows(ref)
    d = (q.int() - rq.int()).abs()
    return rel(s, rs) < 1e-5 and d.max().item() <= 1 and (d > 0).float().mean().item() < 1e-3, \
        f"scale rel {rel(s, rs):.1e}, codes off by one {(d > 0).float().mean().item():.1e}"


def scales(kind, m, d, f=16):
    """(scale, shift, broadcastable views for the reference) in the layouts the node passes."""
    if kind == "one":
        a, b = 0.1 * torch.randn(1, 1, d, device=dev), 0.1 * torch.randn(1, 1, d, device=dev)
        return a, b, a[0], b[0]
    if kind == "frame":    # unbind of [1, F, n, D]: rows of D with stride n*D, like _ada's
        t = 0.1 * torch.randn(1, f, 9, d, device=dev)
        a, b = t[:, :, 1].unsqueeze(2), t[:, :, 4].unsqueeze(2)
        rep = lambda v: v[0, :, 0].repeat_interleave(m // f, dim=0)   # noqa: E731
        return a, b, rep(a), rep(b)
    a, b = 0.1 * torch.randn(1, m, d, device=dev), 0.1 * torch.randn(1, m, d, device=dev)
    return a, b, a[0], b[0]


# ---- adaln_q8
for m, d in ((14080, 4096), (3520, 4096), (1000, 2048), (37, 8192)):
    for kind in ("one", "frame", "token"):
        if kind == "frame" and m % 16:
            continue
        x = torch.randn(m, d, device=dev) * 3 + 0.5
        a, b, ra, rb = scales(kind, m, d)
        ref = F.rms_norm(x, (d,), eps=1e-6) * (1 + ra) + rb
        out, q, s = T.adaln_q8(x, a, b, 1e-6)
        ok, info = q_close(q, s, ref)
        check(f"adaln_q8 M={m} D={d} {kind}", rel(out, ref) < 1e-5 and ok, f"rel {rel(out, ref):.1e}; {info}")
x = torch.randn(64, 4096, device=dev)
check("adaln_q8 refuses an fp16 scale", T.adaln_q8(x, torch.zeros(1, 1, 4096, device=dev, dtype=torch.float16),
                                                   torch.zeros(1, 1, 4096, device=dev)) is None)
_, q, s = T.adaln_q8(x, torch.zeros(4096, device=dev), torch.zeros(4096, device=dev), want_out=False)
rq, rs = T.quant_rows(F.rms_norm(x, (4096,), eps=1e-6))
check("adaln_q8 want_out=False", (q.int() - rq.int()).abs().max().item() <= 1)

# ---- gelu_q8
for m, n in ((8192, 8192), (5888, 8192), (100, 4096)):
    h = (torch.randn(m, n, device=dev) * 2).half()
    ref = F.gelu(h.float(), approximate="tanh")
    q, s = T.gelu_q8(h)
    ok, info = q_close(q, s, ref)
    check(f"gelu_q8 M={m} N={n}", ok, info)
big = (torch.randn(300, 8192 + 64, device=dev)).half()
q, s = T.gelu_q8(big[:, 64:])           # a column slice: rows strided
ok, info = q_close(q, s, F.gelu(big[:, 64:].float(), approximate="tanh").contiguous())
check("gelu_q8 strided rows", ok, info)

# ---- headgate_q8
for m, h, dh in ((14080, 16, 128), (9600, 16, 128), (126, 16, 64)):
    o = torch.randn(m, h * dh, device=dev).half()
    g = torch.randn(m, h, device=dev) * 2
    ref = (o.float().view(m, h, dh) * (2.0 * torch.sigmoid(g)).unsqueeze(-1)).view(m, h * dh)
    q, s = T.headgate_q8(o, g)
    ok, info = q_close(q, s, ref)
    check(f"headgate_q8 M={m} H={h} D={dh}", ok, info)
big = torch.randn(200, 16 * 128, device=dev).half()
gb = torch.randn(200, 32, device=dev)
q, s = T.headgate_q8(big, gb[:, 8:24])      # a column slice of a wider gate tensor
ok, info = q_close(q, s, (big.float().view(200, 16, 128) * (2.0 * torch.sigmoid(gb[:, 8:24])).unsqueeze(-1)).view(200, -1))
check("headgate_q8 strided gate", ok, info)

# ---- resid_
for m, d in ((14080, 4096), (999, 2048)):
    for pdt in (torch.float16, torch.float32):
        for kind in ("one", "frame", "token", None):
            if kind == "frame" and m % 16:
                continue
            x = torch.randn(m, d, device=dev)
            p = torch.randn(m, d, device=dev).to(pdt)
            bias = torch.randn(d, device=dev)
            g, _, rg, _ = scales(kind, m, d) if kind else (None, None, 1.0, None)
            ref = x + rg * (p.float() + bias)
            ok = T.resid_(x, p, bias, g)
            check(f"resid_ M={m} D={d} p {str(pdt)[6:]} gate {kind}", ok and rel(x, ref) < 1e-6, f"rel {rel(x, ref):.1e}")
x = torch.randn(100, 4096, device=dev)
p = torch.randn(100, 4096, device=dev).half()
ref = x + p.float()
check("resid_ no bias, no gate", T.resid_(x, p) and rel(x, ref) < 1e-6)

# ---- sumsq
for dt in (torch.float16, torch.float32):
    t = torch.randn(14080, 2048, device=dev).to(dt)
    o = torch.empty(14080, device=dev)
    T.sumsq(t, o)
    check(f"sumsq {str(dt)[6:]}", rel(o, t.float().square().sum(-1)) < 1e-5)

# ---- norm_rope
inner, eps = 4096, 1e-6
for m, h, dh, mq, rope, dt in ((14080, 16, 128, 9600, True, torch.float16), (3520, 16, 128, 9600, True, torch.float32),
                               (14080, 16, 128, 14080, False, torch.float32), (126, 16, 64, 9600, True, torch.float16),
                               (1000, 8, 128, 300, True, torch.float16)):
    q = torch.randn(m, h * dh, device=dev).to(dt)
    k = torch.randn(m, h * dh, device=dev).to(dt)
    ssq = torch.rand(m, device=dev) * inner * 2 + 1
    ssk = torch.rand(m, device=dev) * inner * 2 + 1
    wq, wk = torch.randn(h * dh, device=dev), torch.randn(h * dh, device=dev)
    ang = torch.rand(1, m, h, dh // 2, device=dev) * 6.28
    rot = torch.stack((ang.cos(), -ang.sin(), ang.sin(), ang.cos()), -1).reshape(1, m, h, dh // 2, 2, 2).contiguous()

    def ref(t, ss, w):
        y = t.float() * torch.rsqrt(ss / inner + eps)[:, None] * w
        if rope:
            y = ltxm.apply_rotary_emb(y[None], (rot, True))[0]
        return y.view(m, h, dh)

    outs = T.norm_rope([q, k], [ssq, ssk], [wq, wk], rot if rope else None, h, dh, [mq, m], inner, eps)
    errs = []
    for o, r, cq in zip(outs, (ref(q, ssq, wq), ref(k, ssk, wk)), (mq, m)):   # k in one block
        for r0 in range(0, m, cq):
            r1 = min(m, r0 + cq)
            blk = o[r0 * h * dh:r1 * h * dh].view(1, h, r1 - r0, dh)
            errs.append(rel(blk[0].transpose(0, 1), r[r0:r1]))
    check(f"norm_rope M={m} H={h} D={dh} mq={mq} rope={rope} {str(dt)[6:]} (q, k)", max(errs) < 1e-3,
          f"rel {max(errs):.1e}")
    one = T.norm_rope([q], [ssq], [wq], rot if rope else None, h, dh, [mq], inner, eps)[0]
    check("  one tensor equals the pair launch", torch.equal(one, outs[0]))
    mixed = T.norm_rope([q, k.float() if dt == torch.float16 else k.half()], [ssq, ssk], [wq, wk],
                        rot if rope else None, h, dh, [mq, m], inner, eps)
    check("  mixed dtypes (two launches) match", torch.equal(mixed[0], outs[0]) and rel(mixed[1], outs[1]) < 1e-3)

if "--no-speed" not in sys.argv:
    def tm(f, n=20):
        f()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(n):
            f()
        torch.cuda.synchronize()
        return (time.perf_counter() - t0) / n * 1e3

    m, d = 14080, 4096
    x = torch.randn(m, d, device=dev)
    a, b = 0.1 * torch.randn(1, 1, d, device=dev), 0.1 * torch.randn(1, 1, d, device=dev)
    old = tm(lambda: T.quant_rows(F.rms_norm(x, (d,), eps=1e-6) * (1 + a[0]) + b[0]))
    new = tm(lambda: T.adaln_q8(x, a, b))
    print(f"adaln + quant [{m}, {d}]: ATen + quant_rows {old:.2f} ms, adaln_q8 {new:.2f} ms")
    h = torch.randn(m, 8192, device=dev).half()
    bias = torch.randn(8192, device=dev)
    old = tm(lambda: T.quant_rows(F.gelu(torch.add(bias, h), approximate="tanh")))
    new = tm(lambda: T.gelu_q8(h))
    print(f"bias + gelu + quant [{m}, 8192]: ATen + quant_rows {old:.2f} ms, gelu_q8 {new:.2f} ms (bias in the GEMM)")
    p = torch.randn(m, d, device=dev).half()
    bias = torch.randn(d, device=dev)
    old = tm(lambda: x.addcmul_(p.float() + bias, a[0]))
    new = tm(lambda: T.resid_(x, p, bias, a))
    print(f"gate residual [{m}, {d}]: ATen {old:.2f} ms, resid_ {new:.2f} ms")
    o = torch.randn(m, 16 * 128, device=dev).half()
    g = torch.randn(m, 16, device=dev)
    old = tm(lambda: T.quant_rows((o.view(m, 16, 128) * (2.0 * torch.sigmoid(g)).unsqueeze(-1)).view(m, -1)))
    new = tm(lambda: T.headgate_q8(o, g))
    print(f"head gate + quant [{m}, 16x128]: ATen + quant_rows {old:.2f} ms, headgate_q8 {new:.2f} ms")
    hh, dh = 16, 128
    q = torch.randn(m, hh * dh, device=dev).half()
    k = torch.randn(m, hh * dh, device=dev).half()
    w = torch.randn(hh * dh, device=dev)
    ang = torch.rand(1, m, hh, dh // 2, device=dev)
    rot = torch.stack((ang.cos(), -ang.sin(), ang.sin(), ang.cos()), -1).reshape(1, m, hh, dh // 2, 2, 2).contiguous()

    def aten():
        qf, kf = q.float(), k.float()
        ss = torch.cat([qf.square().sum(-1), kf.square().sum(-1)])
        rq, rk = torch.rsqrt(ss[:m, None] / 4096 + 1e-6), torch.rsqrt(ss[m:, None] / 4096 + 1e-6)
        qq, kk = ltxm.apply_rotary_emb_qk((qf * rq * w)[None], (kf * rk * w)[None], (rot, True))
        return [t[0].view(m, hh, dh).transpose(0, 1).half() for t in (qq, kk)]

    def fused():
        ss = torch.empty(2 * m, device=dev)
        T.sumsq(q, ss[:m])
        T.sumsq(k, ss[m:])
        return T.norm_rope([q, k], [ss[:m], ss[m:]], [w, w], rot, hh, dh, [9600, m], 4096, 1e-6)

    print(f"q/k norm + rope + fp16 layout [{m}, {hh}x{dh}] x2: ATen {tm(aten):.2f} ms, sumsq + norm_rope "
          f"{tm(fused):.2f} ms")

print("PASS" if not fails else f"{fails} FAILED")
sys.exit(1 if fails else 0)
