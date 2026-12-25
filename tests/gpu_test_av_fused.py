"""The audio <-> video cross attentions through the fused norm + rope kernels (LTXTensorParallel._attention_av) against
the torch-op path they replace, on two cards, block 0 of the real GGUF.

    COMFYUI_DIR=~/ai-stack/comfyui python tests/gpu_test_av_fused.py GGUF [CAPTURE_DIR] [--frames 121] [--stage1]

Inputs: with CAPTURE_DIR (rows of each linear's input saved during a clip, <dir>/b00.<name>.to_q.pt etc. holding
{"x": [rows, K]}), those real rows tiled up to the clip's token count; else random.  The reference is the same
sub-layer in fp32: the exact Q8_0 weights in fp32 linears and fp32 attention (attention="sdpa", int8 and 16F off).
Gate: the fused path's error against the reference within 1.5x the stock path's own error, for each attention.
Then speed, old against new interleaved (the sub-layer with its linears, the all-reduce and the out projection).
"""
import argparse
import os
import sys

import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
COMFY = os.path.expanduser(os.environ.get("COMFYUI_DIR") or sys.exit("set COMFYUI_DIR to your ComfyUI checkout"))
sys.path.insert(0, COMFY)
ap = argparse.ArgumentParser()
ap.add_argument("gguf")
ap.add_argument("cap", nargs="?", default="")
ap.add_argument("--frames", type=int, default=121)
ap.add_argument("--stage1", action="store_true")
ap.add_argument("--reps", type=int, default=9)
A = ap.parse_args()
os.chdir(COMFY)
sys.argv = [sys.argv[0], "--disable-auto-launch"]
import comfy.options  # noqa: E402
comfy.options.enable_args_parsing()
from comfy.ldm.lightricks import model as ltxm  # noqa: E402
import p100_ltx_tp as tpm  # noqa: E402
sys.path.insert(0, os.environ.get("SKILL_SCRIPTS", os.path.join(REPO, "tools")))
try:
    from ab_timer import ab_time, print_table
except ImportError:
    ab_time = None

DEVS = ["cuda:0", "cuda:1"]
PPF = 11 * 20 if A.stage1 else 22 * 40
S = ((A.frames - 1) // 8 + 1) * PPF
SA = round(A.frames / 24 * 25)
VD, AD, AH, ADH = 4096, 2048, 32, 64
SPEC = {"attn": {"attn1": (32, 128, 1e-6), "attn2": (32, 128, 1e-6), "audio_attn1": (AH, ADH, 1e-6),
                 "audio_attn2": (AH, ADH, 1e-6), "audio_to_video_attn": (AH, ADH, 1e-6),
                 "video_to_audio_attn": (AH, ADH, 1e-6)},
        "ff": {"ff": 16384, "audio_ff": 8192}, "nblocks": 48, "cross_attention_adaln": True}
torch.manual_seed(0)


class _Mod:
    attn_precision = None
    comfy_attention = None


MODULE = type("M", (), {n: _Mod() for n in tpm.ATTNS})()


def rows(name, n, k):
    """[1, n, k] fp32 on cuda:0: the captured rows of this linear's input tiled to n, or random"""
    p = os.path.join(A.cap, f"b00.{name}.pt")
    if A.cap and os.path.exists(p):
        x = torch.load(p)["x"].float()
        assert x.shape[1] == k, (p, x.shape)
        x = x.repeat((n + x.shape[0] - 1) // x.shape[0], 1)[:n]
    else:
        x = torch.randn(n, k)
    return x[None].to(DEVS[0])


def pe(tokens):
    return ltxm.freqs_cis_matrix(3 * torch.randn(1, tokens, AH * ADH // 2, device=DEVS[0]), 0, True, AH,
                                 torch.float32)


v_pe, a_pe = pe(S), pe(SA)
CASES = {   # name: (query input, kv input, q table, k table)
    "audio_to_video_attn": (rows("audio_to_video_attn.to_q", S, VD), rows("audio_to_video_attn.to_k", SA, AD),
                            v_pe, a_pe),
    "video_to_audio_attn": (rows("video_to_audio_attn.to_q", SA, AD), rows("video_to_audio_attn.to_k", S, VD),
                            a_pe, v_pe),
}


def per_card(t):
    return [t.to(d) for d in DEVS]


def cut(p):
    return [tpm._pe(p, torch.device(d), k * AH // 2, (k + 1) * AH // 2, AH) for k, d in enumerate(DEVS)]


def run(tp, name):
    x, c, qp, kp = CASES[name]
    outs = tp._attention(0, name, per_card(x), per_card(c), [None, None], cut(qp), cut(kp), {}, getattr(MODULE, name))
    return outs[0].float()


def make(**kw):
    tp = tpm.LTXTensorParallel(tpm.GGUFSource(A.gguf), DEVS, SPEC, blocks=[0], release="after_sampling", **kw)
    tp.build()
    return tp


ref = make(int8="off", attention="sdpa", linear16="off")
ref_out = {n: run(ref, n) for n in CASES}
ref.release()
tp = make(int8="on", attention="int8")
assert tp.fused, "fused kernels unavailable"
fails = 0
for n in CASES:
    tp.av_fused = False
    old = run(tp, n)
    tp.av_fused = True
    new = run(tp, n)
    r = ref_out[n]
    e_old = ((old - r).norm() / r.norm()).item()
    e_new = ((new - r).norm() / r.norm()).item()
    d = ((new - old).norm() / r.norm()).item()
    ok = e_new <= 1.5 * e_old
    fails += not ok
    print(f"{'ok  ' if ok else 'FAIL'} {n}: vs fp32 reference stock {e_old:.2e}, fused {e_new:.2e} "
          f"(fused vs stock {d:.2e})", flush=True)

if ab_time is not None:
    for n in CASES:
        def f(flag, n=n):
            tp.av_fused = flag
            return run(tp, n)
        # ab_timer synchronizes the current card only; card 0's output waits on card 1 through the all-reduce
        res = ab_time({"stock": lambda: f(False), "fused": lambda: f(True)}, reps=A.reps, device=0)
        print(f"--- {n}, {S} video tokens")
        print_table(res)
print("PASS" if not fails else f"{fails} FAILED")
sys.exit(1 if fails else 0)
