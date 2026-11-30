"""fp16-accumulate linears for the LTX-2.x DiT on Pascal (sm_60), installed before ComfyUI starts (tools/launch_comfyui.py).
Nothing in ComfyUI is edited.

Inside LTXAVModel.forward only, an fp32 F.linear with >= 256 rows runs as a GEMM with fp16 inputs and fp16 accumulation
(cuBLAS COMPUTE_16F, weight pre-transposed to [K, N]); the result is cast back to fp32 and the bias added.  The
residual stream stays fp32.  Everything else (small matmuls, other models) is stock.  torch only uses COMPUTE_16F on
cc >= 7, so on a P100 this is the only way to its 2:1 fp16 rate: one card, LTX-2.5 sampling went 1.52x (stage 1) and
1.70x (stage 2) faster.  The same seed gives a different but clean clip, so compare runs in the same mode.

Mode, read at the start of every DiT pass from the file named by LTX_FP16_MODE_FILE (default: ltx_fp16_mode next to
this script):  cublas16f (default when the file is missing) | fp32 (patch off).  LTXAVTensorParallel's linear16="auto"
reads the same file, so the tensor-parallel blocks and the rest of the DiT always agree.  Change it only while the
queue is idle.  Any error in the fast path logs once and falls back to stock fp32 for that call.  Linux only (libcublas
is found through /proc/self/maps).
"""
import ctypes
import os
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
MODE_FILE = os.environ.setdefault("LTX_FP16_MODE_FILE", os.path.join(HERE, "ltx_fp16_mode"))
ROOT_CLS = "LTXAVModel"
MIN_M = 256
MODES = ("cublas16f", "fp32")


def log(msg):
    print(f"[ltx-fp16] {msg}", file=sys.stderr, flush=True)


def read_mode():
    try:
        m = open(MODE_FILE).read().strip() or "cublas16f"
    except OSError:
        return "cublas16f"
    if m not in MODES:
        log(f"unknown mode {m!r} in {MODE_FILE}, using fp32")
        return "fp32"
    return m


class Patch:
    def __init__(self, torch):
        self.t = torch
        self.mode, self.active, self.passes = "fp32", False, 0
        self.fast = self.slow = self.errors = 0
        self.cb = None

    def cublas(self, x2, wt, m, n, k):
        if self.cb is None:
            self.t.cuda.current_blas_handle()
            path = [l.split()[-1] for l in open("/proc/self/maps") if "libcublas.so" in l and "Lt" not in l][0]
            self.cb = ctypes.CDLL(path)
        y = self.t.empty(m, n, device=x2.device, dtype=self.t.half)
        one, zero = ctypes.c_uint16(0x3C00), ctypes.c_uint16(0)
        h = ctypes.c_void_p(self.t.cuda.current_blas_handle())
        # column-major C[n, m] = W^T[n, k] . x^T[k, m]: fp16 in/out (CUDA_R_16F = 2), COMPUTE_16F = 64
        r = self.cb.cublasGemmEx(h, 0, 0, n, m, k, ctypes.byref(one), ctypes.c_void_p(wt.data_ptr()), 2, n,
                                 ctypes.c_void_p(x2.data_ptr()), 2, k, ctypes.byref(zero),
                                 ctypes.c_void_p(y.data_ptr()), 2, n, 64, -1)
        if r:
            raise RuntimeError(f"cublasGemmEx returned {r}")
        return y

    def linear(self, orig, x, w, b):
        t = self.t
        if not (x.is_cuda and x.dtype == t.float32 and w.dim() == 2 and w.dtype == t.float32 and w.is_cuda):
            self.slow += 1
            return orig(x, w, b)
        k, n = x.shape[-1], w.shape[0]
        m = x.numel() // k
        if m < MIN_M or k % 16 or n % 4 or x.device != w.device:
            self.slow += 1
            return orig(x, w, b)
        try:
            with t.cuda.device(x.device), t.no_grad():
                y = self.cublas(x.reshape(m, k).half().contiguous(), w.half().t().contiguous(), m, n, k).float()
                if b is not None:
                    y += b
        except Exception as e:  # noqa: BLE001 - never let the fast path break a render
            self.errors += 1
            if self.errors == 1:
                log(f"fast path failed, falling back to stock fp32 (first error: {e!r})")
            self.slow += 1
            return orig(x, w, b)
        self.fast += 1
        return y.reshape(*x.shape[:-1], n)


def install(torch):
    import torch.nn.functional as F
    from torch.nn.modules import module as M
    p, orig = Patch(torch), F.linear

    def linear(input, weight, bias=None):
        if p.active and p.mode != "fp32":
            return p.linear(orig, input, weight, bias)
        return orig(input, weight, bias)

    F.linear = linear

    def pre(module, args):
        if type(module).__name__ == ROOT_CLS:
            m = read_mode()
            if m != p.mode:
                log(f"mode {p.mode} -> {m}")
            p.mode, p.active, p.fast, p.slow = m, True, 0, 0
            p.passes += 1

    def post(module, args, out):
        if type(module).__name__ == ROOT_CLS:
            p.active = False
            log(f"pass {p.passes} mode={p.mode} fast={p.fast} stock={p.slow} errors={p.errors}")

    M.register_module_forward_pre_hook(pre)
    M.register_module_forward_hook(post)
    return p


def install_when_torch_ready():
    def run():
        while "torch" not in sys.modules or not hasattr(sys.modules["torch"], "nn"):
            time.sleep(0.2)
        time.sleep(0.5)
        install(sys.modules["torch"])
        log(f"installed, mode file {MODE_FILE}")
    threading.Thread(target=run, daemon=True).start()
