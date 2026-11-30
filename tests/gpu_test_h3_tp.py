"""Correctness + speed of p100_h3_tp.py (tensor-parallel H3 blocks) on the real checkpoint (and optionally a LoRA).

    COMFYUI_DIR=/path/to/ComfyUI H3_DIT=/path/to/minimax_h3_fl2va_pruned_fp8_scaled.safetensors \
    H3_LORA=/path/to/lora.safetensors python tests/gpu_test_h3_tp.py [S_check=6144] [S_time=38400]

Reference: H3's own DiTBlock module on cuda:0 in fp32, loaded with the dequantized fp8 weights plus the LoRA merged by
ComfyUI's comfy.lora.calculate_weight (an independent LoRA path from the TP node's sliced factors).
  1. TP exact (fp32 linears, fp32 SDPA) vs reference: gate rel err < 1e-4 (only summation order differs).
  2. TP fast (gemm16 attention + 16F qkv/fc1) vs reference: no worse than 1.25x the single-card fast path's own
     error (p100_h3_precision._block_patch on the same block).
  Blocks 0 and 49 (49 has the large late-block magnitudes).  Inputs: random stream, two timesteps, mixed mod
  segments incl. a per-token row tensor, real rope table from the checkpoint's inv_freq.
  3. Time per block at S_time over 4 cards (fast path), and peak memory per card.
Needs four visible GPUs with ~16 GB each.  Check P2P first (bench/bench_comm.py).
"""
import os
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COMFY = os.environ.get("COMFYUI_DIR") or sys.exit("set COMFYUI_DIR to your ComfyUI checkout")
os.chdir(COMFY)
sys.path.insert(0, COMFY)
sys.path.insert(0, REPO)
sys.argv, ARGV = [sys.argv[0], "--disable-auto-launch"], sys.argv
import comfy.options  # noqa: E402

comfy.options.enable_args_parsing()
import torch  # noqa: E402
from safetensors import safe_open  # noqa: E402

import comfy.lora  # noqa: E402
import comfy.ops  # noqa: E402
import comfy.utils  # noqa: E402
from comfy.ldm.minimax import model as h3  # noqa: E402

import p100_h3_precision as prec  # noqa: E402
import p100_h3_tp as tp  # noqa: E402

DIT = os.environ.get("H3_DIT") or sys.exit("set H3_DIT to the MiniMax H3 fp8_scaled DiT .safetensors")
LORA = os.environ.get("H3_LORA", "")   # optional: a plain LoRA for H3 (the measurements used a 4-step turbo LoRA)
S_CHECK = int(ARGV[1]) if len(ARGV) > 1 else 6144
S_TIME = int(ARGV[2]) if len(ARGV) > 2 else 38400
BLOCKS = (0, 49)
DEVS = [f"cuda:{i}" for i in range(4)]
d0 = torch.device("cuda:0")
fails = 0


def check(name, ok, detail):
    global fails
    fails += not ok
    print(f"{'PASS' if ok else 'FAIL'} {name}: {detail}", flush=True)


def rel(a, b):
    a, b = a.float(), b.float().to(a.device)
    return ((a - b).norm() / b.norm()).item()


patches = {}
if LORA:
    print("loading LoRA", flush=True)
    lsd = comfy.utils.load_torch_file(LORA)
    to_load = {f"diffusion_model.blocks.{i}.{n}": f"diffusion_model.blocks.{i}.{n}.weight"
               for i in BLOCKS for n in tp.LINEARS}
    adapters = comfy.lora.load_lora(lsd, to_load, log_missing=False)
    patches = {k: [(1.0, a, 1.0, None, None)] for k, a in adapters.items()}
    check("LoRA adapters found", len(patches) == len(to_load), f"{len(patches)}/{len(to_load)}")

with safe_open(DIT, framework="pt", device="cpu") as f:
    table = f.get_tensor("adaln_t_table").to(d0)
    inv = f.get_tensor("rope.inv_freq").to(d0)


def ref_block(i):
    with safe_open(DIT, framework="pt", device="cpu") as f:
        blk = h3.DiTBlock(5376, 56, 128, 14336, 8, 1e-5, 1e-5, apply_silu=False, adaln_dtype=torch.float32,
                          dtype=torch.float32, device=d0, operations=comfy.ops.disable_weight_init)
        sd = {}
        for k in blk.state_dict():
            name = f"blocks.{i}.{k}"
            t = f.get_tensor(name).to(d0)
            if t.dtype == torch.float8_e4m3fn:
                t = t.float() * f.get_tensor(name + "_scale").item()
                key = f"diffusion_model.{name}"
                if key in patches:
                    t = comfy.lora.calculate_weight(patches[key], t, key)
            sd[k] = t.float()
        blk.load_state_dict(sd)
        return blk.eval().requires_grad_(False)


def inputs(s, seed):
    g = torch.Generator(device=d0).manual_seed(seed)
    x = torch.randn(s, 5376, device=d0, generator=g) * 30
    tv = torch.tensor([0.35, 1.0], device=d0)
    pos = tv * (table.shape[0] - 1)
    i0 = pos.floor().long().clamp(max=table.shape[0] - 2)
    t_emb = torch.lerp(table[i0], table[i0 + 1], (pos - i0).unsqueeze(1))           # [2, 8] -> 6 mod rows
    per_tok = torch.tensor([0, 3], device=d0).repeat_interleave(s // 8)[: s // 4]
    per_tok = torch.cat([per_tok, per_tok.new_zeros(s // 4 - per_tok.numel())])
    seg = [(0, 300, 1), (300, s // 4, 4), (s // 4, s // 2, per_tok), (s // 2, s, 0)]
    grid = torch.stack(torch.meshgrid(torch.arange(-(-s // 1024)), torch.arange(32), torch.arange(32), indexing="ij"),
                       -1).reshape(-1, 3)[:s].to(d0).float()
    per_axis = grid.unsqueeze(-1) * inv.view(1, 1, -1)
    half = torch.cat(per_axis.unbind(dim=1), dim=-1)
    rope = h3.rope_rotation_table(torch.cat((half, half), dim=-1), torch.float32)
    return x, t_emb, seg, rope


torch.manual_seed(0)
with torch.inference_mode():
    exact = tp.H3TensorParallel(DIT, DEVS, patches, linear16=False, attention="sdpa", blocks=BLOCKS)
    fast = tp.H3TensorParallel(DIT, DEVS, patches, linear16=True, attention="gemm16", blocks=BLOCKS)
    exact.build()
    fast.shards = exact.shards                  # same shards, different math
    w = exact.shards[0][1]["attn.qkv_proj"].weight()
    check("fp8 shard dequant finite", bool(torch.isfinite(w).all()), f"card1 qkv shard {tuple(w.shape)}")
    del w
    for i in BLOCKS:
        ref = ref_block(i)
        x, t_emb, seg, rope = inputs(S_CHECK, i)
        r = ref(x.clone(), t_emb, seg, rope)
        args = {"t_emb": t_emb, "rope_freqs": rope, "mod_segments": seg}
        # the single-card fast path (p100_h3_precision: gemm16 + 16F qkv/fc1) on the same block
        prec._install_linear_hook()
        run1 = prec._block_patch(ref, i, {"stream": torch.float32, "matmul": torch.float32, "attn": "gemm16",
                                          "chunks": 4, "lin16": True}, None)
        s1 = run1({"img": x.clone(), "transformer_options": {}, **args}, {})["img"]
        e1 = rel(s1 - x, r - x)
        print(f"INFO block {i} single-card fast path vs DiTBlock: block-output rel err {e1:.2e}", flush=True)
        for name, eng, gate in (("exact", exact, 1e-4), ("fast", fast, None)):
            eng._last = None
            o = eng.block(i, x.clone(), args)
            e = rel(o, r)
            delta = rel(o - x, r - x)       # error of the block's own contribution (x dominates the stream)
            if gate is None:                # fast: no worse than the single-card fast path that gives the same take
                gate = 1.25 * e1 + 1e-3
                print(f"INFO block {i} TP fast vs single-card fast: block-output rel err {rel(o - x, s1 - x):.2e}",
                      flush=True)
            ok = bool(torch.isfinite(o).all()) and delta < gate
            check(f"block {i} TP {name} vs DiTBlock", ok, f"stream rel err {e:.2e}, block-output rel err {delta:.2e}"
                  f" (gate {gate:.2e}); replicas equal {all(torch.equal(o, eng._xs[k].to(d0)) for k in range(1, 4))}")
        del ref, r, o, s1
        torch.cuda.empty_cache()
    check("no 16F retries", tp.STATS["retry32"] == 0, str(tp.STATS))

    # speed at full size: fast path, block 0 and 49, after a warm-up
    for d in (DEVS if S_TIME else []):
        torch.cuda.reset_peak_memory_stats(d)
    x, t_emb, seg, rope = inputs(S_TIME or 1024, 7)
    args = {"t_emb": t_emb, "rope_freqs": rope, "mod_segments": seg}
    for i in (BLOCKS if S_TIME else ()):
        fast._last = None
        fast.block(i, x.clone(), args)                      # warm-up (NCCL comm, cuBLAS heuristics)
        for d in DEVS:
            torch.cuda.synchronize(d)
        ts = []
        for _ in range(2):
            fast._last = None
            xi = x.clone()
            t0 = time.time()
            fast.block(i, xi, args)
            for d in DEVS:
                torch.cuda.synchronize(d)
            ts.append(time.time() - t0)
        print(f"TIME block {i} S={S_TIME} 4 cards: {min(ts):.2f} s/block  (x50 = {50 * min(ts):.0f} s/step)", flush=True)
    print("peak GiB per card:", [round(torch.cuda.max_memory_allocated(d) / 2**30, 1) for d in DEVS], flush=True)

print("ALL PASS" if not fails else f"{fails} FAILED", flush=True)
sys.exit(1 if fails else 0)
