"""kernels/p100_na3d.cubin (p100_na3d.na3d) against comfy_kitchen's eager na3d: accuracy and speed.

    python tests/gpu_test_na3d.py [--no-time]

The five call shapes of LTX-2.5's video VAE decoder (384 px / 128-frame tile) plus border, odd-size, clamped-kernel,
causal and batch > 1 cases, compared with the eager na3d in fp32 (and, on the small ones, both against the eager
na3d in fp64).  Then the hot call (1, 129, 96, 96, 4, 64), kernel 11^3, timed both ways (eager at its default tile
budget and at 2^22).  Build the cubin first (kernels/build.sh).  Needs comfy_kitchen (ComfyUI's venv).
"""
import os
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
import torch  # noqa: E402
from comfy_kitchen.backends.eager import na as eager  # noqa: E402

import p100_na3d  # noqa: E402

dev = torch.device("cuda:0")
if p100_na3d._fn(dev) is None:
    sys.exit(f"FAIL: {p100_na3d._CUBIN} did not load (build it with kernels/build.sh)")
g = torch.Generator(device=dev).manual_seed(0)


def inputs(shape, qscale=0.125 * 3):
    q = torch.randn(shape, device=dev, generator=g) * qscale
    k = torch.randn(shape, device=dev, generator=g)
    v = torch.randn(shape, device=dev, generator=g)
    return q, k, v


CASES = [  # shape (B, T, H, W, NH, 64), kernel, causal, scale
    ((1, 129, 96, 96, 4, 64), (11, 11, 11), None, 1.0),
    ((1, 73, 48, 48, 8, 64), (3, 5, 5), None, 1.0),
    ((1, 37, 24, 24, 8, 64), (3, 5, 5), None, 1.0),
    ((1, 19, 24, 24, 16, 64), (3, 7, 7), None, 1.0),
    ((1, 19, 12, 12, 32, 64), (3, 7, 7), None, 1.0),
    ((2, 13, 11, 17, 3, 64), (11, 11, 11), None, 1.0),     # kernel clamped on every axis, B = 2
    ((1, 7, 9, 23, 2, 64), (5, 3, 9), None, None),          # odd sizes, default scale
    ((1, 5, 6, 6, 2, 64), (4, 4, 2), None, 0.3),            # even kernels
    ((1, 1, 1, 1, 1, 64), (3, 3, 3), None, 1.0),            # one query
    ((1, 9, 10, 11, 2, 64), (1, 1, 1), None, 1.0),          # window of one
    ((1, 21, 14, 14, 2, 64), (5, 7, 7), (True, False, False), 1.0),   # causal time
    ((1, 9, 12, 13, 2, 64), (4, 3, 5), (True, True, True), 0.7),      # causal everywhere, k > some positions
    ((1, 33, 40, 40, 4, 64), (11, 11, 11), None, 1.0),     # hot kernel, small grid (interior + borders)
]

fails = 0
for shape, ks, causal, scale in CASES:
    q, k, v = inputs(shape)
    ref = eager.na3d(q, k, v, list(ks), list(causal) if causal else None, scale)
    out = p100_na3d.na3d(q, k, v, list(ks), list(causal) if causal else None, scale)
    torch.cuda.synchronize()
    err = (out - ref).abs()
    rel = (err.norm() / ref.norm()).item()
    line = f"{str(shape):26s} k{ks} causal={causal} scale={scale}: max abs {err.max().item():.2e}, rel {rel:.2e}"
    if q.numel() <= 2 ** 22:   # both against fp64
        r64 = eager.na3d(q.double(), k.double(), v.double(), list(ks), list(causal) if causal else None, scale)
        line += (f"  | vs fp64: kernel {(out.double() - r64).abs().max().item():.2e}, "
                 f"eager {(ref.double() - r64).abs().max().item():.2e}")
    ok = bool(torch.isfinite(out).all()) and err.max().item() < 1e-5 and rel < 1e-6
    fails += not ok
    print(f"{'ok  ' if ok else 'FAIL'} {line}", flush=True)
    del q, k, v, ref, out

if "--no-time" not in sys.argv:
    def bench(f, n=3):
        f()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(n):
            f()
        torch.cuda.synchronize()
        return (time.perf_counter() - t0) / n

    q, k, v = inputs((1, 129, 96, 96, 4, 64))
    ks = [11, 11, 11]
    tk = bench(lambda: p100_na3d.na3d(q, k, v, ks, None, 1.0), 5)
    flop = 4 * 64 * 1331 * q.shape[1] * q.shape[2] * q.shape[3] * q.shape[4]
    print(f"hot call (1,129,96,96,4,64) k11^3: kernel {tk:.3f} s ({flop / tk / 1e12:.2f} useful TFLOPS)", flush=True)
    old = eager.NA_SCORE_BUDGET
    for lg in (25, 22):
        eager.NA_SCORE_BUDGET = 2 ** lg
        te = bench(lambda: eager.na3d(q, k, v, ks, None, 1.0), 1)
        print(f"hot call eager, budget 2^{lg}: {te:.3f} s ({te / tk:.1f}x the kernel)", flush=True)
    eager.NA_SCORE_BUDGET = old

print("ALL OK" if not fails else f"{fails} FAILED")
sys.exit(1 if fails else 0)
