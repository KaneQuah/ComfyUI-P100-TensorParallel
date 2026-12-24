"""t10_int8 on one Turing card: quant_rows and the int8 GEMM against exact references, then speed.

    python tests/gpu_test_t10_int8.py [--no-speed]

Checks: quant_rows gives the bytes and scales torch computes (round half to even both); the GEMM's int32 sums are
exact, so against an fp64 reference of the same int8 operands the only error is the fp16 store.  Shapes cover
sgl-kernel's four M tiles, the gate's N=16, bias / no bias, fp16 / fp32 output, and out= into a row slice of a bigger
buffer (overlap_comm writes per chunk).
"""
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import t10_int8 as T  # noqa: E402

dev = torch.device("cuda:0")
assert T.available(dev), f"t10_int8 not available: {T._ST['err']}"
torch.manual_seed(0)
fails = 0


def check(name, ok, info=""):
    global fails
    fails += not ok
    print(f"{'ok  ' if ok else 'FAIL'} {name} {info}", flush=True)


# quant_rows vs torch
for dt in (torch.float32, torch.float16):
    for m, k in ((1, 64), (37, 2048), (512, 4096), (3000, 16384)):
        x = (torch.randn(m, k, device=dev) * torch.rand(m, 1, device=dev) * 10).to(dt)
        x[0, 5] = 0 if m > 1 else x[0, 5]
        q, s = T.quant_rows(x)
        xf = x.float()
        rs = xf.abs().amax(1) / 127
        rq = torch.round(xf * torch.where(rs > 0, 127 / xf.abs().amax(1), 0)[:, None]).clamp(-127, 127).to(torch.int8)
        dq = (q.int() - rq.int()).abs().max().item()
        check(f"quant_rows {dt} {m}x{k}", dq <= 1 and torch.allclose(s, rs, rtol=1e-6, atol=0),
              f"max byte diff {dq}, bytes differing {(q != rq).sum().item()}")
    sm = torch.rand(4096, device=dev) + 0.5
    x = torch.randn(64, 4096, device=dev).to(dt)
    q1, s1 = T.quant_rows(x, sm)
    q2, s2 = T.quant_rows((x.float() * sm).to(torch.float32))
    check(f"quant_rows smooth {dt}", (q1.int() - q2.int()).abs().max().item() <= 1 and torch.allclose(s1, s2))

# GEMM vs fp64 reference
for m, n, k in ((16, 16, 2048), (33, 4096, 4096), (64, 2048, 4096), (126, 8192, 2048), (256, 4096, 8192),
                (1024, 2048, 4096), (3520, 8192, 4096), (14080, 4096, 8192)):
    xq = torch.randint(-127, 128, (m, k), device=dev, dtype=torch.int8)
    wq = torch.randint(-127, 128, (n, k), device=dev, dtype=torch.int8)
    xs = torch.rand(m, device=dev) * 1e-2
    ws = torch.rand(n, device=dev) * 1e-3
    ref0 = (xq.double() @ wq.double().t()) * xs.double()[:, None] * ws.double()[None, :]
    for odt in (torch.float32, torch.float16):
        for with_b in (False, True):
            b = (torch.randn(n, device=dev) * ref0.abs().mean().item()).to(odt) if with_b else None
            ref = ref0 + (b.double()[None, :] if with_b else 0)
            y = T.gemm(xq, xs, wq, ws, b, odt)
            err = ((y.double() - ref).abs().max() / ref.abs().max()).item()
            tol = 1e-3   # the kernel stores fp16 (fp32 = cast + bias in fp32)
            check(f"gemm M={m} N={n} K={k} {odt} bias={with_b}", err < tol, f"rel max err {err:.2e}")
    if m >= 1024:   # out= into rows [m/4, m/2) of a bigger buffer
        buf = torch.full((m, n), 7.0, device=dev, dtype=torch.float16)
        r0, r1 = m // 4, m // 2
        T.gemm(xq[r0:r1], xs[r0:r1], wq, ws, None, torch.float16, out=buf[r0:r1])
        ok = (torch.equal(buf[:r0], torch.full_like(buf[:r0], 7.0))
              and torch.equal(buf[r1:], torch.full_like(buf[r1:], 7.0)))
        err = ((buf[r0:r1].double() - ref0[r0:r1]).abs().max() / ref0[r0:r1].abs().max()).item()
        check(f"gemm out= slice M={m}", ok and err < 1e-3, f"rel max err {err:.2e}")

if "--no-speed" not in sys.argv:
    def t(fn, n=20):
        for _ in range(3):
            fn()
        torch.cuda.synchronize()
        s = time.time()
        for _ in range(n):
            fn()
        torch.cuda.synchronize()
        return (time.time() - s) / n * 1e3

    print("speed (ms): fp16 = x.half() @ w16.T (cuBLAS); int8 = quant_rows + gemm, fp32 x in, fp16 / fp32 out")
    for m, k, n in ((14080, 4096, 6144), (14080, 4096, 8192), (8192, 8192, 4096), (14080, 2048, 4096),
                    (3520, 4096, 8192), (3520, 8192, 4096), (3520, 4096, 2048), (1024, 4096, 2048)):
        x = torch.randn(m, k, device=dev)
        w16 = torch.randn(n, k, device=dev).half()
        wq, ws = T.quantize_weight(w16)
        xh = x.half()
        f16 = t(lambda: xh @ w16.t())
        q = t(lambda: T.quant_rows(x))
        i8h = t(lambda: T.linear(x, wq, ws, out_dtype=torch.float16))
        i8f = t(lambda: T.linear(x, wq, ws, out_dtype=torch.float32))
        xq, xs = T.quant_rows(x)
        g = t(lambda: T.gemm(xq, xs, wq, ws, None, torch.float16))
        cfgs = []
        for c in (1, 2, 3, 4):
            T.CFG = c
            cfgs.append(f"{t(lambda: T.gemm(xq, xs, wq, ws, None, torch.float16)):.2f}")
        T.CFG = 0
        print(f"  M={m} K={k} N={n}: fp16 {f16:.2f} | quant {q:.2f} + gemm {g:.2f} = int8 {i8h:.2f} (fp32 out "
              f"{i8f:.2f}) | x{f16 / i8h:.2f} | gemm with tiles 1-4: {' '.join(cfgs)}", flush=True)

print("ALL OK" if not fails else f"{fails} FAILED")
sys.exit(1 if fails else 0)
