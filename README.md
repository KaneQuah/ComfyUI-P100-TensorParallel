# ComfyUI-P100-TensorParallel

ComfyUI custom nodes that run the **LTX-2.5** and **MiniMax H3** video DiTs on several 16 GB Pascal cards at once
(Tesla P100, sm_60). Each card holds its share of every transformer block (a quarter on four cards, half on two) and
computes that share, Megatron-style. The VAE decode is spread over the same cards. Pascal-specific fp16 GEMM paths
make up for the missing bf16 and flash-attention kernels.

Measured on Tesla P100 16 GB cards. Times are end to end per clip: text encode, model load, sampling, decode.

**Four cards:**

| | best one-card path | four cards, these nodes |
|---|---|---|
| LTX-2.5 distilled Q8_0, 704×1280, 121 frames, two stages (8 + 3 steps) | 580 s | **255 s** |
| MiniMax H3 fp8 + 4-step turbo LoRA, 768×1344, 124 frames, 4 steps | 2310 s | **666 s** |

"One-card path" means one card computes while a second card's memory holds part of the weights (DisTorch). It already
uses this repo's fp16 attention and linears. Stock ComfyUI is slower still, and stock H3 runs out of memory at this
size (forced to fp16, it decodes black).

**Two cards** (one on x16, one on x4 behind the chipset), LTX-2.5 text-to-video at 704×1280 with audio, two stages
(8 + 3 steps):

| | first two-card run | now |
|---|---|---|
| 8 s clip, 193 frames | 588 s | **447 s** (−24%) |
| 10 s clip, 241 frames | 801 s | **558 s** (−30%) |

The first-run times include a cold model load (28 s and 85 s); per stage the gain is 24–25% per clip.

- **Decode 2.6× faster:** a fused fp32 neighborhood-attention kernel for sm_60 (`p100_na3d`) replaces comfy_kitchen's
  eager fallback, 195 → 77 s on the 8 s clip.
- **Stage 2 ~9% faster:** `overlap_comm` hides the all-reduces behind the next chunk's compute, and the row-softmax
  kernel now takes 16384+ key rows.
- A 63-clip batch went from 10.75 h to ~8.1 h. Same take as before (46–50 dB PSNR, SSIM 0.995). Where the time goes
  now: stage 2 43%, stage 1 32%, decode 18%, text encode 6%.
- MiniMax H3 was not measured on two cards.

Across both setups:

- **Same take as one card.** The split changes summation order, not the math. The LTX blocks are 2–5× *closer* to an
  all-fp32 reference than the one-card fp16 path.
- **Bit-identical decode.** The multi-GPU VAE decode matches the one-card decode exactly.
- **Deterministic.** Rerunning the LTX graph gave a byte-identical mp4.

Details: [docs/method.md](docs/method.md) (how the split works) and [docs/results.md](docs/results.md) (all
measurements, including a head-to-head with Raylight).

## Nodes

| Node | What it does |
|---|---|
| `LTXAVTensorParallel` | Splits all 48 LTX-2.x audio-video blocks over N cards by attention heads and FFN columns. Shards are read straight from the Q8_0 GGUF. |
| `MiniMaxH3TensorParallel` | Splits all 50 MiniMax H3 blocks the same way. fp8 shards come from the safetensors file, and a plain LoRA is sliced along. |
| `VAEDecodeTiledMultiGPU` | `VAEDecodeTiled`, with the same tiles decoded on several cards and blended by ComfyUI's own code. `p100_na3d=True` runs LTX-2.5's fp32 neighborhood attention through a fused Pascal kernel, so a 193-frame clip decodes in 75 s instead of 190 s on 2 cards. |
| `VAEDecodeMultiGPU` | `VAEDecode`, with MiniMax H3's temporal chunks decoded on several cards. |
| `MiniMaxH3P100Precision` | H3 on one Pascal card: fp32 residual stream, cuBLAS 16F attention and qkv/fc1, chunked MLP. |
| `P100GemmAttention` | Any model's unmasked attention as cuBLAS COMPUTE_16F GEMMs (used for LTX). |
| `VAELoaderP100` | Loads a VAE with an explicit device and dtype. bf16 is the slowest choice on Pascal. |

All nodes are opt-in: nothing changes unless a graph uses them.

## How the split works (short version)

- **Attention:** q/k/v are column-split by heads (LTX 32 → 8 per card, H3 56 → 14), and attention runs locally on
  each card. The output projection is row-split, so each card produces a partial sum, and one NCCL all-reduce
  combines them.
- **FFN:** the up projection (H3: gate and up rows together) is column-split, and the down projection is row-split,
  followed by one all-reduce.
- **Everything else is replicated:** norms, adaLN, gates and the residual adds run on every card, in fp32.
  - LTX's q/k RMS norms span all heads, so their sums of squares are all-reduced first (a `[tokens, 1]` tensor).
- **Each card stores only its share**, in the checkpoint's own format (GGUF Q8_0 or fp8), and dequantizes only
  that share per use. That is how a 23.6 GB Q8_0 LTX-2.5 runs on 16 GB cards: 4.6 GiB of shards per card on four
  cards, 9.2 GiB on two.
- **`skip_blocks`:** the sampler gets a copy of the model without its blocks, so the loader never moves ~18 GB it
  will not use.
- **Pascal fp16:** torch only uses cuBLAS `COMPUTE_16F` on compute capability ≥ 7, so on a P100 every fp16 matmul
  runs at the fp32 rate. These nodes call cuBLAS directly to reach Pascal's 2:1 fp16 rate (14.8 vs 6.9 TFLOPS on
  H3's linears).
  - Attention is QKᵀ and PV as 16F GEMMs, with PV accumulated in 512-key chunks summed in fp32.
  - An optional row-softmax kernel is bit-identical to `torch.softmax` and 1.9× faster on 38k-key rows.

## Prior art

Checked before writing this, and Raylight was benchmarked on the same cards
([docs/results.md](docs/results.md#raylight-on-the-same-cards)):

| Project | How it splits | LTX-2.5 / H3 | Notes |
|---|---|---|---|
| [Raylight](https://github.com/komikndr/raylight) | Tokens (xDiT Ulysses/Ring) + FSDP weight sharding, on Ray workers | Yes / yes, with a parallel H3 decode | Same take as ours on H3, but **1.5× slower per step** on 4× P100 (212 vs 138 s). GGUF runs only in its token-split mode, with the whole model on every card, so a 23.6 GB LTX GGUF does not fit 16 GB. |
| [xDiT](https://github.com/xdit-project/xDiT) / [xdit-comfyui](https://github.com/xdit-project/xdit-comfyui) | Tokens (USP); weight spreading for H3 | Yes / yes, with parallel decodes | Its docs say none of its current models split by heads. |
| [ComfyUI built-in multi-GPU](https://docs.comfy.org/built-in-nodes/MultiGPU_WorkUnits) | Runs the negative-prompt (CFG) pass on a second card | LTX-2.3 listed | No speed-up at CFG 1, which distilled models use. |
| [ComfyUI_LTX-2_VRAM_Memory_Management](https://github.com/RandomInternetPreson/ComfyUI_LTX-2_VRAM_Memory_Management) | Tokens, despite the "tensor parallel" name | LTX-2 | Tested on 7× RTX 4090. |
| [ComfyUI-MultiGPU](https://github.com/pollockjj/ComfyUI-MultiGPU) (DisTorch) | Places weights on several cards; one card computes | Any | Memory pooling, not parallel compute. The example graphs use its loaders. |
| [ComfyUI-FastVideo](https://github.com/kevin314/ComfyUI-FastVideo) | Heads and tokens | Wan only | |

What this repo adds:
- Head/FFN tensor parallelism, with quarter-weight shards read straight from GGUF Q8_0 / fp8 files.
- Pascal 16F GEMM attention and linears.
- A multi-GPU VAE decode that reproduces the one-card output exactly.

## Requirements

- **System:** Linux and NVIDIA GPUs. cuBLAS and the CUDA driver are reached through ctypes.
- **ComfyUI:** a build with LTX-2.x audio-video and MiniMax H3 support. These nodes mirror ComfyUI's own block code,
  so a ComfyUI that changed those blocks may need updates. Run the CPU tests first.
- **Software versions tested:**
  - ComfyUI `0df64eb` (2026-10-09)
  - torch 2.14.0+cu126, with NCCL 2.29.3 bundled
  - Python 3.12
  - [ComfyUI-GGUF](https://github.com/city96/ComfyUI-GGUF) `6ea2651`
  - [ComfyUI-MultiGPU](https://github.com/pollockjj/ComfyUI-MultiGPU) `37a73fe`
- **Cards:** identical cards in one machine, ideally with working peer-to-peer access. A card behind the chipset
  works: NCCL then stages through host memory (~2 GB/s all-reduce on the two-card machine), and forcing P2P with
  `NCCL_P2P_LEVEL` made it slower, not faster. Run `bench/bench_comm.py` first: some PCIe-switch / IOMMU setups
  corrupt P2P copies silently, and the result is black clips.
  - Four and two cards were measured.
  - Other counts must divide the head and FFN sizes (LTX 32 heads; H3 56 heads, FFN 14336). The nodes check this.
- **Models** (not included; each has its own licence; read it before use):
  - **LTX-2.5:** the distilled Q8_0 GGUF. The shard reader supports Q8_0, F16 and F32 tensors.
    - Text encoder: Gemma (LTX-2.5 repack).
    - Plus the LTX-2.5 video VAE, audio VAE and ×2 latent upscaler.
    - Licence: LTX-2 Community License.
  - **MiniMax H3:** the `fp8_scaled` DiT safetensors, its video VAE and a Qwen3-VL text encoder.
    - Optionally a plain LoRA; the measurements used a 4-step turbo LoRA.
    - Licence: MiniMax H3 Community License, which is not OSI open source.

## Install

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/KaneQuah/ComfyUI-P100-TensorParallel
pip install -r ComfyUI-P100-TensorParallel/requirements.txt
```

The row-softmax kernel is optional. It needs `nvcc` with sm_60 support (CUDA 12.x). Without it, H3 attention uses
`torch.softmax`: same output, about 8% slower per H3 clip. The same script builds the neighborhood-attention kernel
behind `p100_na3d=True`. Without it, that option falls back to comfy_kitchen's own `na3d`.

```bash
ComfyUI-P100-TensorParallel/kernels/build.sh
```

You also need ComfyUI-GGUF (the LTX GGUF loader). ComfyUI-MultiGPU is needed to run the example graphs as they are.

## Use

The graph order is: loader with a small GPU allocation → (LoRA) → tensor-parallel node → guider/sampler →
multi-GPU VAE decode. The examples are in ComfyUI API format. Queue one with `POST /prompt`, or drop it on the
canvas.

- [examples/ltx25_i2v_4gpu_api.json](examples/ltx25_i2v_4gpu_api.json): image-to-video, two stages.
  - GGUF loader keeps 1 GB on `cuda:0`.
  - Then `P100GemmAttention` → `LTXAVTensorParallel`.
  - Text encoder on `cuda:2`, fp32 VAE on `cuda:3`, decode with `VAEDecodeTiledMultiGPU`.
- [examples/minimax_h3_i2v_4gpu_api.json](examples/minimax_h3_i2v_4gpu_api.json): image-to-video.
  - UNET loader keeps 1 GB on `cuda:0`, then the turbo LoRA → `MiniMaxH3TensorParallel`.
  - Qwen3-VL text encoder split over `cuda:2`/`cuda:3`, fp16 VAE, decode with `VAEDecodeMultiGPU`.

- [examples/ltx25_t2v_2gpu_api.json](examples/ltx25_t2v_2gpu_api.json): text-to-video on two cards, 8 s with audio.
  This is the graph behind the two-card numbers above.
  - `devices=cuda:0,cuda:1` on `LTXAVTensorParallel` and `VAEDecodeTiledMultiGPU`.
  - Gemma (bf16, ~26 GB) split by DisTorch: 12 GB on each card, the rest on the CPU. It runs before the shards are
    built.
  - fp32 VAE on `cuda:1`; `overlap_comm`, `p100_na3d` and `ff_chunk_tokens=8192` on.
  - For 241 frames (10 s) change `length` on `EmptyLTXVLatentVideo` and `frames_number` on
    `LTXVEmptyLatentAudio`. That peaks at 16.2 GiB on `cuda:0`, so 10 s is the longest clip at this size on two
    16 GB cards.

Replace the image, prompt and model file names with yours. Notes:

- **Shard lifetime:** shards are built at the first block of a sampling run, after other models on those cards
  are unloaded. They are freed after sampling (`release="after_sampling"`) or by the multi-GPU decode
  (`"at_decode"`, which keeps them across LTX's two stages). So the text encoder and VAE get their memory back.
- **`check_blocks`** on the LTX node (for example `0,47`) runs ComfyUI's own block next to the split one on the first
  forward of each stage and logs how far each is from an all-fp32 run. It turns `skip_blocks` off.
- **`ff_chunk_tokens`** on the LTX node (default 0, off) runs the FFN on row chunks when a pass has more tokens
  than this. On two cards, 8192 lets a 241-frame stage 2 fit. Stage 1 is untouched.
- **`na_tile_budget`** on `VAEDecodeTiledMultiGPU` (default 0, off) sets comfy_kitchen's eager neighborhood-attention
  tile budget to 2^n for the decode. 22 makes the LTX-2.5 decode 1.5x faster on Pascal with the same output to fp32
  rounding (see `docs/results.md`).
- **`overlap_comm`** on the LTX node (default off) all-reduces the attention out projections and the FFN down
  projection in row chunks on a second CUDA stream while the next chunk computes. Outputs are bit-identical. On two
  cards behind the chipset it makes a stage-2 block 8% faster; stage 1 is too short to gain.
- **`linear16="auto"`** on the LTX node means 16F linears. If ComfyUI was started through
  `tools/launch_comfyui.py`, it instead follows that launcher's mode file, so the rest of the DiT and the split
  blocks always agree. The launcher installs `tools/ltx_fp16_hook.py`, the one-card 16F path for LTX's other
  linears.
- **Launch flags:** the measurements ran ComfyUI with
  `--bf16-unet --bf16-text-enc --bf16-vae --disable-dynamic-vram --cache-lru 100`. `VAELoaderP100` overrides the VAE
  dtype per graph.

## Tests

CPU only, no weights needed (random small blocks, simulated cards):

```bash
COMFYUI_DIR=/path/to/ComfyUI CUDA_VISIBLE_DEVICES= python tests/test_ltx_tp_cpu.py
```

```bash
COMFYUI_DIR=/path/to/ComfyUI CUDA_VISIBLE_DEVICES= python tests/test_without_blocks_cpu.py
```

```bash
COMFYUI_DIR=/path/to/ComfyUI CUDA_VISIBLE_DEVICES= python tests/test_vae_h3_parallel_cpu.py
```

GPU tests need the real weights, plus a video for the decode tests. Each script's docstring has its usage line:
- `tests/gpu_test_h3_tp.py`: TP blocks against H3's own `DiTBlock`, and the speed per block.
- `tests/gpu_test_vae_tiled.py` and `tests/gpu_test_vae_h3.py`: the multi-GPU decode must be bit-identical to the
  one-card decode.
- `tests/gpu_test_softmax_rows.py`: the kernel must be bit-identical to `torch.softmax`.
- `tests/gpu_test_na3d.py`: the fused neighborhood-attention kernel against comfy_kitchen's eager `na3d`, and its speed.

Benchmarks: `bench/bench_comm.py` (P2P correctness and bandwidth, NCCL all-reduce) and `bench/bench_attn.py`
(16F GEMM attention and linears against SDPA on one card).

## Limitations

- **One process, one machine:** `torch.cuda.nccl` on lists of tensors, not `torch.distributed`.
- **Batch size 1.**
- **LTX:** no LoRA on the blocks, and no STG or guide masks with `skip_blocks`. Set it off to get ComfyUI's own block
  for those calls.
- **H3:** plain LoRA only.
- **Shard rebuild:** shards are rebuilt for every clip, which takes ~18–20 s including freeing the cards (12–20 s
  on two cards). The host link was the bottleneck here (3.3 GB/s).
- **Two cards, memory:** a 10 s clip at 704×1280 nearly fills `cuda:0` (16.2 GiB peak); longer clips or options
  that add per-card memory run out.
- **Hardware:** only measured on P100s. On Volta and newer, torch already has fast fp16 and flash kernels, so the
  precision parts matter less. The split itself should still apply, but it is untested there.

## Licence and credits

GPL-3.0 ([LICENSE](LICENSE)), because the nodes build on ComfyUI (GPL-3.0). No model weights are included.

- [ComfyUI](https://github.com/Comfy-Org/ComfyUI): the LTX-2.x and MiniMax H3 block math these nodes split, and the
  tiling/blending they reuse.
- [ComfyUI-GGUF](https://github.com/city96/ComfyUI-GGUF) (Apache-2.0): the Q8_0 dequantization is reproduced bit for
  bit.
- [PyTorch](https://github.com/pytorch/pytorch) (BSD-3-Clause): `kernels/p100_softmax_rows.cu` reproduces the
  arithmetic order of `cunn_SoftMaxForward`, so its output matches `torch.softmax` exactly.
- Megatron-LM: the column/row-split pattern.
