# Measurements

## Setup

- **Cards:** 4× Tesla P100 PCIe 16 GB (sm_60), power-capped at 150 W each, behind one PCIe switch.
  - P2P: exact on all 12 pairs; 6.57 GB/s per link, 24.8 GB/s with all four sending at once.
  - Host→GPU: 3.3 GB/s (the host link is PCIe 3.0 x4).
- **Host:** 62 GB RAM.
- **Software:**
  - ComfyUI `0df64eb` (2026-10-09)
  - torch 2.14.0+cu126, with NCCL 2.29.3 bundled
  - Python 3.12
  - ComfyUI-GGUF `6ea2651`
  - ComfyUI-MultiGPU `37a73fe`
- **Clips:** each benchmark is one image-to-video clip from a fixed first-frame image, prompt and seed (42), run
  through the graphs in [../examples](../examples). Clip times are wall-clock end to end: text encode, model load,
  sampling and decode.
- **Comparing clips:** every variant was compared with the reference clip by PSNR over all frames. Where a change
  should not alter the output, the decoded frames were checked for identity.

## LTX-2.5 (distilled Q8_0 GGUF, 704×1280, 121 frames)

The graph has two stages:
- **Stage 1:** 352×640, 8 steps, 3520 video tokens.
- **Stage 2:** ×2 latent upscale, then 3 steps at 704×1280, 14080 video tokens.

The VAE is fp32, with tiles 384/64 px and 128/16 frames.

| Configuration | Clip |
|---|---|
| One card computing, 16F linears, stock attention, bf16 VAE | 1044 s |
| + 16F GEMM attention, fp32 VAE, longer VAE tiles | 580 s |
| **Tensor parallel over 4 cards + multi-GPU decode** | 298 s (285 s with `check_blocks` off) |
| + `skip_blocks` | 258.6 s |
| + row-softmax kernel | **255.3 s** |

- **Per step:**
  - Stage 2: 55.5 → ~23 s.
  - Stage 1: 14 → ~6 s. At 3520 tokens, launch overhead is ~31% of a stage-1 block.
- **Decode:** 237 → 66 s, with 2 tiles per card. It is bit-identical to the one-card decode, and standalone it runs
  239.4 → 65.1 s (3.68×).
- **Shards:** 4.59 GiB per card.
  - In the clip they build in 18.2 s: 6.2 s unloading other models from the cards, then 12.0 s reading.
  - Standalone with warm page cache: 6.1 s, at the host-link limit. Pinned staging buys nothing.
- **Loader:** with `skip_blocks`, 21.4 → 2.5 s; the sampler's model is 3.59 GiB instead of 22.1. All 121 decoded
  frames are identical with and without it.
- **Accuracy:** `check_blocks 0,47` compares each against ComfyUI's block run all-fp32 (max|diff| / max|ref|).
  - Video: TP 0.008–0.017, the one-card 16F path 0.017–0.057.
  - Audio: ~3e-4 for both.
- **Clip vs the one-card clip:** PSNR 25.2 dB, the same take. For scale, the one-card clip against its own
  bf16-VAE / stock-attention variant is 26.4 dB.
- **Determinism:** a rerun gave a byte-identical mp4.
- **Where a stage-2 block's 469 ms goes:**

  | Part | Time |
  |---|---|
  | linears (12–15 TFLOPS) | 145 ms |
  | attention | 111 ms |
  | all-reduces (NCCL at ~85% of the P2P link rate) | 122 ms |
  | audio parts, norms and Python | 90 ms |

### Two cards (x16 + x4 through the chipset, 2026-12-11)

These are text-to-video runs of the same two-stage graph with `devices=cuda:0,cuda:1`. The setup:
- Gemma is split over both cards by DisTorch (12 GB each plus CPU).
- The fp32 VAE is on `cuda:1`.
- The x4 card is behind the chipset (PHB). P2P is exact, but an NCCL all-reduce runs at only ~2.0 GB/s.

| Clip | Total | Text enc. | Stage 1 (8 steps) | Stage 2 (3 steps) | Decode | Other |
|---|---|---|---|---|---|---|
| 193 frames (8 s) | 588 s | 8.5 s | 140 s (14.2 s/step, 5500 tokens) | 205 s (66.5 s/step, 22000 tokens) | 195 s, 16 tiles | 28 s |
| 241 frames (10 s), `ff_chunk_tokens=8192` | 801 s | 8.7 s | 165 s (17.6 s/step, 6820 tokens) | 267 s (88 s/step, 27280 tokens) | 260 s, 24 tiles | 85 s |

- **Memory:** shards are 9.18 GiB per card and build in 12.4–20.5 s.
  - Without chunking, the 241-frame stage 2 runs out of memory on `cuda:0`. That card also holds the sampler's
    3.6 GiB model, and the FFN's `[27280, 8192]` fp32 hidden needs 852 MiB.
  - `ff_chunk_tokens=8192` runs the FFN in row chunks only when a pass has more tokens than that, so stage 1 is
    untouched. The CPU test covers it, uneven chunks included.
- **Decode** costs about 1 s per frame over the two cards, whatever the tiling. Measured on the 241-frame clip:

  | VAE | Tiles | Decode | PSNR vs fp32/384 |
  |---|---|---|---|
  | fp32, 384 px / 128 frames | 24 | 257 s | reference |
  | fp16, 384 px / 128 frames | 24 | 255 s | 49.9 dB |
  | fp16, 512 px / 256 frames | 6 | 244 s | 40.5 dB |

  fp32 with 512 px tiles runs out of memory. So decode time is set by the work per pixel, not by tile overlap.

- **Where fp32 decode time goes** (one 384 px / 128-frame tile on one P100, `torch.profiler`): LTX-2.5's decoder is a
  neighborhood-attention transformer, not a conv VAE. 79% of a 34.7 s tile is PyTorch's fp32 memory-efficient SDPA
  kernel (`fmha_cutlassF_f32`), 12% the linears (sgemm), the rest elementwise.
  - `comfy_kitchen`'s fused `na3d` needs sm_80 and fp16/bf16, so on Pascal every call takes its eager path: query tiles
    with masked SDPA over the tile's whole key region. Its default tile budget (2^25) makes the 8 full-resolution
    calls (`[129, 96, 96]` tokens, 4 heads, 11x11x11 window, 27.4 s of the tile) attend 13068 keys per query for a
    1331-key window: 9.8x the needed work.
  - `na_tile_budget=22` on `VAEDecodeTiledMultiGPU` (2^22) gives `[9, 6, 6]` query tiles, 3.7x waste:

    | Budget | Hot call | Tile (1 card) | 193-frame decode (2 cards, 16 tiles) | vs default |
    |---|---|---|---|---|
    | 2^25 (default) | 3.33 s | 34.7 s | 189.9 s | reference |
    | 2^23 | 1.95 s | 23.1 s | | 142 dB |
    | 2^22 | 1.65 s | 20.2 s | **125.5 s** | 143 dB, max diff 4.7e-6 |

    Same peak memory. Smaller budgets get slower (Python per tile). On the 63-clip run this would save ~65 s a clip,
    ~1.1 h of 10.75 h. The remaining 3.7x is the next lever: a direct na3d kernel for sm_60 (fp32, or 16F GEMMs like
    the DiT attention) would compute only the 1331-key window, ~2-3 s instead of ~13 s per tile.

- **Fused neighborhood attention (`VAEDecodeTiledMultiGPU(p100_na3d=True)`, kernels/p100_na3d.cu).** LTX-2.5's
  decoder is a neighborhood-attention transformer. Below sm_80, comfy_kitchen runs its fp32 `na3d` as masked SDPA
  over each query tile's whole key region: 9.8x the 1331-key window per query at its default tile budget, 3.7x at
  2^22 (`na_tile_budget=22`). The kernel streams only the region of a 64-query block through shared memory, with an
  fp32 online softmax, and each warp skips key chunks outside its rows' windows. It keeps exact NATTEN semantics,
  causal axes included; anything else (not fp32, head dim != 64, sm >= 80, no cubin) goes to comfy_kitchen.

  | | Eager, default budget | Eager, 2^22 | p100_na3d |
  |---|---|---|---|
  | Hot call `(1,129,96,96,4,64)`, k 11^3, one card | 3.34 s | 1.70 s | 0.68 s (2.4 useful TFLOPS) |
  | One 384 px / 128-frame tile, one card | 34.5 s | 20.1 s | 11.8 s |
  | 193-frame 704x1280 clip, 16 tiles, 2 cards | 189.9 s | 125.5 s | 75.2 s |

  - Accuracy: `tests/gpu_test_na3d.py` compares 13 cases with the eager `na3d` (the 5 decoder shapes; clamped,
    odd and even kernels; causal axes; B = 2). Max abs error 4.8e-6, rel <= 4.8e-7. Against fp64 the kernel's
    error matches eager's (6.2e-6 vs 6.5e-6). A whole tile is 141.4 dB from eager at the default budget, and
    141.4 dB from eager at 2^22. The clip is 141.7 dB from eager at 2^22 (max diff 2.7e-6), measured in the same run where eager took 128.6 s.
  - Peak memory per tile is 10.1 GiB, against 11.6 GiB for eager at 2^22.
  - With both cards busy the hot call takes 0.84 s for 121 frames, about 1.3x its one-card speed per frame. 96 hot
    calls make up ~81 s of GPU time, about 40 s of the clip's 75 s wall time.
  - It misses the 0.5 s target: the per-thread tile for Q K^T is 4x2, so the inner loop issues one shared load per
    4 FMAs. A wider tile, and launching the blocks in cache-friendly order, are the next things to try.

- **Batching two clips (B=2) was not pursued.** Sampling and decode are compute-bound and make up ~90% of a clip;
  the fixed costs that batching would share (text encode, shard build, loads) are 30–90 s of 600–800 s. The 16F
  attention fast path is also batch-1 only.

## MiniMax H3 (fp8_scaled DiT + 4-step turbo LoRA, 768×1344, 124 frames, 4 steps res_multistep)

- **Tokens:** ~38400 per step.
- **Text encoder:** Qwen3-VL 32B, split over two cards.
- **VAE:** fp16.

| Configuration | Per step | Clip |
|---|---|---|
| Stock, one card (fp32 cast, as Pascal has no bf16) | — | out of memory in the MLP |
| Stock with whole-model fp16 | — | fits, decodes black (stream overflow) |
| `MiniMaxH3P100Precision`: fp32 stream, SDPA fp16 attention, chunked MLP | 745 s | 3591 s |
| + 16F GEMM attention + 16F qkv/fc1 | 471 s | 2310 s |
| **Tensor parallel over 4 cards** | **138 s** | 1012 s |
| + multi-GPU decode (348 → 104 s) | | 765 s |
| + `skip_blocks` | | 723.5 s |
| + row-softmax kernel | | **665.6 s** |

- **Same take:**
  - TP vs the one-card fast clip: PSNR 25.4 dB.
  - TP fp32 mode vs H3's own `DiTBlock`: 2e-6 relative error. The fast mode is within 8e-5 of the one-card fast path
    (`tests/gpu_test_h3_tp.py`).
  - `skip_blocks`, the multi-GPU decode and the softmax kernel each left all 124 decoded frames identical.
- **Decode:** standalone 350.6 → 101.9 s (3.44×), bit-identical.
  - 7 temporal chunks over 4 cards is two rounds, so ~100 s is this split's floor.
  - 5.1 GiB peak per extra card.
- **Shards:** 5.21 GiB per card.
  - In the clip they build in 19.6 s: 7.1 s unloading, then 12.5 s reading.
  - Standalone: 7.5 s.
- **Loader:** with `skip_blocks`, 40.8 → 2.6 s; the sampler's model is 2.98 GiB instead of 21.1.
- **Host RAM:** with `skip_blocks`, never below 44.6 GB available while sampling and decoding. Without it, 8 GB were
  available.
- **Where a block's 2.69 s goes** (before the softmax kernel; per card):

  | Part | Time |
  |---|---|
  | attention core (8.1 TFLOPS; the 16F GEMM ceiling on this card is 15.0) | 1.31 s |
  | two fp32 all-reduces | 0.43 s |
  | qkv/fc1 in 16F (~14 TFLOPS) | 0.37 s |
  | out_proj/fc2 in fp32 (at the fp32 ceiling) | 0.31 s |
  | the rest | 0.26 s |

  - **Row-softmax kernel:** the softmax on 8192 rows × 38400 keys went 5.74 → 2.97 ms (424 GB/s).
  - The TP attention went 1390 → 1156 ms per block, bit-identical.

## Raylight on the same cards

[Raylight](https://github.com/komikndr/raylight) v1.12.1 (`cd80cec`, Apache-2.0) is the closest prior art. It splits
the tokens over the cards with xDiT's Ulysses sequence parallel (USP) and shards the weights with FSDP2, on Ray
workers. It supports LTX-2.5 and MiniMax H3, and decodes H3's temporal VAE chunks in parallel. It also has an
"fp16 attention/MLP + fp32 residual" option for H3, the same idea as `MiniMaxH3P100Precision`.

- **Inputs:** H3 with identical inputs to the clip above. The host-side text encoder and first-frame VAE nodes were
  the same; Raylight ran the DiT, sampler and decode.
- **Raylight settings:**
  - 4 GPUs, Ulysses 4, ring 1, FSDP on (no CPU offload).
  - `TORCH_EFFICIENT` attention, `use_mmap`.
  - `attention_fp16` + `mlp_fp16` + `fp32_residual`.
  - `clear_vram_after_sampling` off.
  - Decode with `RayVAEDecodeDistributed`.

| | Raylight (USP + FSDP) | this repo (TP, `skip_blocks`) | this repo + softmax kernel |
|---|---|---|---|
| clip, end to end | 1048 s | 723.5 s | 665.6 s |
| worker spawn + shard load | 44–61 s | 2.6 s loader + 19.6 s shards | |
| sampling, 4 steps | 847 s (212 s/step) | ~552 s (138 s/step) | |
| VAE decode, 4 cards | ~128 s (incl. 4 VAE loads) | 104 s | |
| VRAM per card while sampling | 15.7 of 16 GB | | |
| lowest available host RAM | 8.1 GB | 44.6 GB | |

- **Quality: the same take.**
  - PSNR of Raylight's clip vs ours: 27.7 dB.
  - Both clips sit at 25.4 dB from the one-card clip.
- **Speed:** Raylight's sampling is 1.53× slower per step, and the whole clip is 1.45× slower (1.58× against the
  softmax-kernel build). Its distributed decode is about as fast as ours, since both decode H3's own temporal chunks,
  one per card.
- **Why it is slower** (inferred, not profiled). USP and TP do the same FLOPs per card, so the gap comes from
  elsewhere:
  - **Precision kernels:** Raylight's fp16 runs through SDPA and cuBLAS with fp32 accumulation, which is the fp32 rate
    on sm_60. This repo runs attention, qkv and fc1 as `COMPUTE_16F` GEMMs.
  - **Weight gathering:** FSDP all-gathers each block's fp8 weights on every forward, ~16 GB per card per step.
  - **Redundant work:** every card dequantizes the whole block. Under TP, each card dequantizes only its quarter.
  - **Stalls:** cards 1–3 dropped to ~45 W every 14–20 s while card 0 stayed at 150 W.
- **LTX-2.5 was not compared.** Raylight's GGUF support runs in USP mode only, with the whole model on every card,
  and the 23.6 GB Q8_0 does not fit a 16 GB P100. FSDP would need a non-GGUF checkpoint (~23 GB fp8), and Raylight
  lists FSDP for LTX-2.5 as unverified.

### Running Raylight 1.12.1 on ComfyUI 0df64eb

Raylight targets a newer ComfyUI. These small local compatibility patches were needed; none of them changes its
parallel scheme:

1. **H3 image class:** guard `MiniMaxH3Image`, which does not exist in 0df64eb.
2. **torchaudio:** import it lazily in `nodes_lt.py`.
3. **H3 forward helpers:** backport the newer ComfyUI's USP H3 forward helpers (`SEG_TAG`, `_tag_runs`, `pdd_grid`,
   `_time_embedding`).
4. **fp8 dtype:** cast the dequantized fp8 weight to the activation dtype. The older ComfyUI multiplied fp32 weights
   against fp16 activations.
5. **VAE `noncausal`:** default the attribute to causal when it is missing.
6. **VAE dtype in workers:** pass `--fp16-vae` to the Ray workers. They did not inherit it, so each built an fp32
   VAE. This one looks worth reporting upstream.
7. **Nested latent:** pass the video part of H3's nested (video, audio) latent to `RayVAEDecodeDistributed`.

Host RAM trap: with `clear_vram_after_sampling` on, each worker moved ~5.4 GB of shards to host RAM. Each then loaded
its own VAE, and Ray's memory monitor killed a worker at 95% of 62.5 GB.

## Tried and dropped

- **Overlapping H3's all-reduce with the next chunk's compute** on side streams: 2.70 → 2.60 s per block, ~4%. NCCL's
  kernels compete with the GEMMs for SMs and memory bandwidth.
- **Pinned host staging for the shard build:** no gain, because the host link is the limit either way.
- **Keeping the shards in host RAM between clips:** the copy back is the same link-bound ~6–7 s, and H3 has no RAM to
  spare for it.
- **H3 at 3 steps instead of 4:** 589 s per clip, but the turbo LoRA is distilled for 4 steps and the picture breaks
  up after ~1.5 s (PSNR 22.1 dB vs 4 steps). Kept at 4.
- **Attention pass sizing** (query rows × heads per pass, per-head vs batched PV): every variant was bit-identical,
  and the best saved ~3% of attention time. The softmax kernel was the real lever.
