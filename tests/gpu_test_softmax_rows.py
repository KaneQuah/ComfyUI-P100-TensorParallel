"""kernels/p100_softmax_rows.cubin (p100_h3_precision.softmax_) against torch.softmax: bit-identity and speed.

    COMFYUI_DIR=/path/to/ComfyUI python tests/gpu_test_softmax_rows.py

Rows of 24512..40952 fp16 keys (H3's attention rows are 38400) from several score distributions, compared with
torch.softmax bit for bit; rows of 16384..24504 keys (LTX stage 2 on two cards: 22000), where torch uses another
kernel, compared with an fp32 softmax (error no larger than torch's); then 8192 rows x 38400 keys timed both ways.  Build the cubin
first (kernels/build.sh).
"""
import os
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COMFY = os.environ.get("COMFYUI_DIR") or sys.exit("set COMFYUI_DIR to your ComfyUI checkout")
os.chdir(COMFY)
sys.path.insert(0, COMFY)
sys.path.insert(0, REPO)
sys.argv = [sys.argv[0], "--disable-auto-launch"]
import comfy.options  # noqa: E402

comfy.options.enable_args_parsing()
import torch  # noqa: E402

import p100_h3_precision as prec  # noqa: E402

dev = torch.device("cuda:0")
if prec._row_softmax_fn(dev) is None:
    sys.exit(f"FAIL: {prec._SM_CUBIN} did not load (build it with kernels/build.sh)")
g = torch.Generator(device=dev).manual_seed(0)
fails = 0
for n in (24512, 30000, 38400, 40952):
    for name, scale, shift in (("normal", 1.0, 0.0), ("wide", 8.0, 0.0), ("peaked", 30.0, -5.0), ("flat", 0.01, 3.0)):
        x = (torch.randn(64, n, device=dev, generator=g) * scale + shift).half()
        ref = torch.softmax(x, dim=-1)
        out = prec.softmax_(x.clone())
        same = torch.equal(ref, out)
        fails += not same
        print(f"{'ok  ' if same else 'FAIL'} n={n:5d} {name:6s} bit-identical {same}", flush=True)

# 16384..24511 keys: torch uses its shared-memory kernel (another summation order), so compare both with fp32
for n in (16384, 22000, 24504):
    for name, scale, shift in (("normal", 1.0, 0.0), ("wide", 8.0, 0.0), ("peaked", 30.0, -5.0), ("flat", 0.01, 3.0)):
        x = (torch.randn(64, n, device=dev, generator=g) * scale + shift).half()
        ref32 = torch.softmax(x.float(), dim=-1)
        et = (torch.softmax(x, dim=-1).float() - ref32).abs().max().item()
        ec = (prec.softmax_(x.clone()).float() - ref32).abs().max().item()
        good = ec <= et * 1.01 + 1e-7
        fails += not good
        print(f"{'ok  ' if good else 'FAIL'} n={n:5d} {name:6s} max|err| vs fp32: cubin {ec:.3g}, torch {et:.3g}",
              flush=True)

x = torch.randn(8192, 38400, device=dev, generator=g).half()


def ms(fn, reps=10):
    fn()
    torch.cuda.synchronize(dev)
    t0 = time.time()
    for _ in range(reps):
        fn()
    torch.cuda.synchronize(dev)
    return (time.time() - t0) / reps * 1e3


print(f"8192 x 38400 fp16: torch.softmax {ms(lambda: torch.softmax(x, dim=-1)):.2f} ms, "
      f"softmax_ in place {ms(lambda: prec.softmax_(x)):.2f} ms", flush=True)
print("PASS" if not fails else f"{fails} FAILED", flush=True)
sys.exit(1 if fails else 0)
