"""kernels/t10_na3d.cubin (fp16 tensor-core na3d, Turing) against comfy_kitchen's eager na3d: accuracy and speed.

    python tests/gpu_test_t10_na3d.py [--no-time]

The cases of tests/gpu_test_na3d.py.  Inputs are fp16; the reference is the eager na3d in fp32 on the same fp16
values.  The kernel rounds P to fp16 before P V and stores fp16, so the gate is relative error < 2e-3 and no
non-finite output; for scale, the fp32 kernel on the same inputs (output rounded to fp16) is printed next to it.
Then the hot call (1, 129, 96, 96, 4, 64), kernel 11^3: tensor cores vs the fp32 kernel (fp16 cast around it).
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
if p100_na3d._fn16(dev) is None:
    sys.exit(f"FAIL: {p100_na3d._CUBIN16} did not load (or not a Turing card / no fp32 cubin)")
g = torch.Generator(device=dev).manual_seed(0)


def inputs(shape, qscale=0.125 * 3):
    q = torch.randn(shape, device=dev, generator=g) * qscale
    k = torch.randn(shape, device=dev, generator=g)
    v = torch.randn(shape, device=dev, generator=g)
    return q.half(), k.half(), v.half()


def f32_kernel(q, k, v, ks, causal, scale):
    """the fp32 kernel on the same fp16 values"""
    fn16 = p100_na3d._ST["fns16"].pop(dev.index)
    p100_na3d._ST["off16"] = True
    try:
        return p100_na3d.na3d(q, k, v, ks, causal, scale)
    finally:
        p100_na3d._ST["off16"] = False
        p100_na3d._ST["fns16"][dev.index] = fn16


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
    c = list(causal) if causal else None
    ref = eager.na3d(q.float(), k.float(), v.float(), list(ks), c, scale)
    out = p100_na3d.na3d(q, k, v, list(ks), c, scale)
    o32 = f32_kernel(q, k, v, list(ks), c, scale)
    torch.cuda.synchronize()
    rel = ((out.float() - ref).norm() / ref.norm()).item()
    rel32 = ((o32.float() - ref).norm() / ref.norm()).item()
    ok = out.dtype == torch.float16 and bool(torch.isfinite(out).all()) and rel < 2e-3
    fails += not ok
    print(f"{'ok  ' if ok else 'FAIL'} {str(shape):26s} k{ks} causal={causal} scale={scale}: rel {rel:.2e}, max abs "
          f"{(out.float() - ref).abs().max().item():.2e} | fp32 kernel + fp16 store: rel {rel32:.2e}", flush=True)
    del q, k, v, ref, out, o32

if "--no-time" not in sys.argv:
    def bench(f, n=5):
        f()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(n):
            f()
        torch.cuda.synchronize()
        return (time.perf_counter() - t0) / n

    q, k, v = inputs((1, 129, 96, 96, 4, 64))
    ks = [11, 11, 11]
    flop = 4 * 64 * 1331 * q.shape[1] * q.shape[2] * q.shape[3] * q.shape[4]
    t16 = bench(lambda: p100_na3d.na3d(q, k, v, ks, None, 1.0))
    t32 = bench(lambda: f32_kernel(q, k, v, ks, None, 1.0))
    print(f"hot call (1,129,96,96,4,64) k11^3: tensor cores {t16:.3f} s ({flop / t16 / 1e12:.1f} useful TFLOPS) | "
          f"fp32 kernel with casts {t32:.3f} s | x{t32 / t16:.2f}", flush=True)
print("ALL OK" if not fails else f"{fails} FAILED")
sys.exit(1 if fails else 0)
