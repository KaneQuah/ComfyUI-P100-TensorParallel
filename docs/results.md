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

- **Where a stage-2 block's time goes on two cards** (`bench/bench_ltx_block.py`: block 0's real Q8_0 shards,
  synthetic activations, CUDA events on each card's stream; cuda:0 shown, cuda:1 is within 1–4%). The bench's
  unlabelled wall time matches the real run: 68.4 s/step against 66.5 measured at 193 frames, 88.8 against 88 at
  241. Softmax gate as before the change below.

  | Part | 193 frames, 22000 tokens | 241 frames, 27280 tokens |
  |---|---|---|
  | linears: 16F GEMMs (~15 TFLOPS, the card's 16F ceiling) | 394 ms | 485 ms |
  | linears: Q8_0 dequant + transpose, fp16/fp32 casts, fp32 small-M | 53 ms | 63 ms |
  | video self-attention: QK^T GEMM | 180 ms (11.0 TFLOPS) | 283 ms (10.8) |
  | video self-attention: softmax | 119 ms (torch, ~260 GB/s) | 131 ms (cubin, ~360 GB/s) |
  | video self-attention: PV GEMMs + fp32 chunk sums | 155 + 9 ms (12.8 TFLOPS) | 235 + 13 ms (13.0) |
  | text and audio↔video cross-attention cores | 40 ms | 47 ms |
  | all-reduces: 4 × [tokens, 4096] fp16 at 2.0 GB/s, plus 10 small | 363 ms | 452 ms |
  | norms, rope, adaLN, gates, Python | 118 ms | 145 ms |
  | **block** | **1430 ms** | **1854 ms** |

  - **Attention is the largest part, only just:** video self-attention is 32% / 36%, the linears 31% / 30%, the
    all-reduces 25% / 24%. The all-reduces timed alone take the same time as in the block (361 / 448 ms), so they
    are link time, not one card waiting for the other.
  - **Inside attention the GEMMs are not the lever.** QK^T and PV run at 73–87% of the 15 TFLOPS 16F ceiling, and a
    sweep of `GEMM_MQ` (2752–11000), `GEMM_HG` (1–4) and `GEMM_KC` (256–4096) at 16 heads × 22000 × 128 moved the
    time by −1% to +3%, all within the same error against an fp32 reference.
  - **The softmax was.** At 22000 keys a row fits torch's shared-memory kernel, and the cubin's gate (from 24512
    keys, where it is bit-identical to torch) skipped it. The cubin is 1.25–1.32× faster than torch from 16384 keys
    (9600 rows: 22000 keys 2.92 → 2.22 ms) and slower at 12288–14080, with the same max error against an fp32
    softmax on every distribution tested. The gate is now 16384: the 22000-token softmax goes 119 → 92 ms and the
    block 1422 → 1402 ms (1.4%, ~3 s per 8 s clip). One block's video output moves by 9.6e-4 of its max
    (audio 2e-6), against 0.008–0.017 for TP vs fp32 on four cards. The 241-frame clips already used the cubin;
    stage 1 (5500–6820 keys) and the four-card stage 2 (14080) stay on torch's kernel, so their numbers above hold.
  - **A fused attention kernel would save at most the softmax and the chunk sums (~100 ms, 7%)** and would need a
    hand-written fp16 GEMM that keeps up with cuBLAS on sm_60. Not worth it.
  - **The bigger lever is hiding the all-reduces.** On this link NCCL mostly waits on PCIe, so it leaves the SMs
    alone: a [22000, 4096] fp16 all-reduce on a side stream next to the video FFN's two 16F GEMMs (195 ms) hid
    72.6 of its 89.6 ms, the GEMMs slowing by 17 ms. On four cards with 6.6 GB/s P2P the same idea gave H3 only 4%
    (see Tried and dropped), because there NCCL competed with the GEMMs for SMs and memory bandwidth.

- **`overlap_comm`** (LTX node, off by default) does that. Every NCCL call goes through one comm stream per card,
  in program order. Each attention's out projection runs per 9600-row query chunk as soon as that chunk's attention
  is done on every card; the FFN's down projection runs per `ff_chunk_tokens` chunk (8192 rows when that is 0).
  Each chunk is written straight into the layer's output buffer and all-reduced on the comm stream while the next
  chunk computes; the sub-layer waits once at the end. The all-reduce is elementwise, so nothing changes: one
  block's video and audio outputs are bit-identical with and without it at both lengths.

  | Stage-2 block, softmax gate 16384 | without | `overlap_comm` |
  |---|---|---|
  | 193 frames, 22000 tokens | 1405 ms (67.5 s/step) | **1290 ms (61.9 s/step), −8.2%** |
  | 241 frames, 27280 tokens | 1864 ms (89.5 s/step) | **1706 ms (81.9 s/step), −8.5%** |

  - That is ~17 s per 8 s clip and ~23 s per 10 s clip (3 stage-2 steps), against the 14–19% hoped for. The
    video self-attention and FFN all-reduces hide behind the next chunk's attention or GEMMs, but the text and
    audio→video cross-attentions have only the gate and out projection (~8 ms per 9600 rows) to hide a ~39 ms
    chunk behind, and every sub-layer's last chunk is exposed.
  - FFN chunks of 4096 or 5504 instead of 8192: 1295 / 1297 ms, no better.
  - Stage 1 (5500–6820 tokens) is one query chunk and one FFN chunk, so nothing overlaps there, and the
    comm-stream hops alone made its block 3% slower (303 → 312 ms). So a forward overlaps only when its pass is
    longer than one chunk; stage 1 then runs the old path (303 ms both ways).
  - **In ComfyUI** (E01C1, 193 frames, the run's graph plus `overlap_comm`, a private server on this branch): stage 2
    66.0 → 60.9 s/step, 200.6 → 185.0 s for the sampler node. That render had the 3% stage-1 loss above
    (14.2 → 14.8 s/step), since fixed and re-measured only in the bench. All 193 decoded frames and the audio are
    identical to the render without it; the two mp4s differ only in the embedded graph (`"overlap_comm": true`).
  - Not measured on four cards, where the H3 result above suggests little gain.

- **Everything together, in ComfyUI** (2026-12-13, `main` after the merges): the run's graph plus `overlap_comm`
  and `p100_na3d`, same prompts and seeds as the first two clips of the 63-clip run.

  | Clip | Total | Stage 1 | Stage 2 | Decode |
  |---|---|---|---|---|
  | E01C1, 193 frames, before | 588 s | 139.8 s | 205.2 s | 194.9 s |
  | E01C1, now | **447 s** | 137.9 s | 185.6 s | 76.8 s |
  | E01C3, 241 frames, before | 801 s | 165.4 s | 267.3 s | 259.8 s |
  | E01C3, now | **558 s** | 169.4 s | 244.9 s | 99.2 s |

  - The "before" totals include a cold model load (28 s / 85 s "other"); per stage, stage 2 is ~9% faster and
    decode 2.5–2.6× faster.
  - Against the old clips: 46.5 / 50.2 dB PSNR, SSIM 0.995, the same take (the softmax gate changes stage 2's
    rounding at 22000 keys; the decode matches eager to fp32 rounding). Frame counts, audio and length identical.
  - Peak memory is unchanged: the 241-frame clip still peaks at 16.2 GiB on `cuda:0`.

- **Per stage, before and after** (before: means over the 63-clip run; after: those means with the measured stage 2
  and decode above swapped in):

  | Stage | 8 s clip before | after | 10 s clip before | after | What changed |
  |---|---|---|---|---|---|
  | Text encode (Gemma reload + encode) | 24.8 s | 24.8 s | 24.6 s | 24.6 s | nothing |
  | Stage 1, 8 steps | 137.2 s | 137.2 s | 164.4 s | 164.4 s | nothing kept |
  | Upscale, audio decode, save | 10.6 s | 10.6 s | 12.5 s | 12.5 s | nothing |
  | Stage 2, 3 steps | 204.8 s | 185.6 s | 268.1 s | 244.9 s | `overlap_comm`, softmax gate 16384 |
  | Video decode | 197.3 s | 76.8 s | 261.9 s | 99.2 s | `p100_na3d` |
  | **Clip** | **575 s** | **~436 s (−24%)** | **732 s** | **~546 s (−25%)** | |

  The 63-clip run (38 × 8 s, 23 × 10 s, plus the two pilots) goes from 10.75 h to ~8.1 h. Of the new ~436 s clip,
  stage 2 is 43%, stage 1 32%, decode 18%, text encode 6%; sampling is now mostly GEMMs and attention at 73–87% of
  the 16F ceiling.

- **Forcing NCCL P2P** (`NCCL_P2P_LEVEL=PHB` or `SYS`). By default NCCL uses its SHM transport (through host memory)
  for these two cards behind the chipset; with the variable it uses P2P/direct pointer. Raw P2P copies run at
  3.27 / 3.29 GB/s each way and are exact.

  | [22000, 4096] fp16 all-reduce | Time | Bus |
  |---|---|---|
  | default (SHM) | 89.7 ms | 2.01 GB/s |
  | `NCCL_P2P_LEVEL=PHB` or `SYS` (P2P) | **82.1 ms** | 2.20 GB/s |
  | P2P with `NCCL_SHM_DISABLE=1` | 82.3 ms | 2.19 GB/s |
  | 4 channels, P2P / SHM | 86.0 / 84.9 ms | 2.10 / 2.12 GB/s |
  | `NCCL_P2P_DISABLE=1` (SHM) | 89.3 ms | 2.02 GB/s |

  All exact. But in ComfyUI with `overlap_comm` (E01C1, one render each, output bit-identical) P2P made stage 2
  slower, 185.6 → 194.3 s (+4.7%), and stage 1 1.6% faster. P2P/direct pointer has NCCL's kernels write across
  PCIe themselves, so they hold SMs longer and get in the way of the overlapped GEMMs (inferred, not profiled).
  Left at the default.

### Two Tesla T10s (Turing, 2026-12-24)

- **Cards:** 2× Tesla T10 (sm_75, 14.6 GiB, capped at 100 W) behind one PCIe 4.0 switch, uplink 16 GT/s x16.
- **Clip:** text-to-video, 704×1280, 121 frames with audio, seeds 11/12, two stages (8 + 3 steps). The graph is
  [../examples/ltx25_t2v_2xt10_api.json](../examples/ltx25_t2v_2xt10_api.json) with another prompt.
- **Matmul under the 100 W cap:** cuBLAS fp16 ~30 TFLOPS, `torch._int_mm` int8 68-70 TOPS. Sustained, fp16 runs at
  585 MHz and 100 W, int8 at 735 MHz and 75 W.

Clip phases (s). The first column is the P100 path unchanged (16F linears, `gemm16`, fp32 VAE with the fp32 na3d
kernel built for sm_75):

| | P100 path | + `int8=on` | + fp16 VAE, na3d cast to fp32 | + tensor-core na3d | + `sdpa16` |
|---|---|---|---|---|---|
| stage 1 (8 steps, incl. ~12 s shard build) | 47 | 41 | 40 | 41 | 37 |
| stage 2 (3 steps) | 61 | 52 | 50 | 53 | 47 |
| VAE decode (8 tiles, 4 per card) | ~60 | ~60 | 38.7 | 18.2 | 18.0 |
| whole clip | 220 | 205 | 179 | 163 | **153** |

The rest (~22 s Gemma text encode, ~8 s upscale, ~22 s model loads, audio decode and mp4) was not changed in this
table; the text encoder and the shard build come later in this section. Stage times move ±1-3 s between runs of the
same settings (the cards' clocks follow temperature under the power cap).

**One block, per card** (`bench/bench_ltx_block.py 121 --int8 [--attention sdpa16] [--stage1]`, ms):

| | stage 2, 16F | int8 | int8 + `sdpa16` | stage 1, 16F | int8 | int8 + `sdpa16` |
|---|---|---|---|---|---|---|
| linears | 119 | 55 | 56 | 37.5 | 14.4 | 14.5 |
| video self-attention | 123 | 124 | 94 | 10.8 | 9.7 | 5.3 |
| other attention | 16.5 | 16.3 | 8.6 | 6.3 | 6.1 | 2.3 |
| all-reduces | 45 | 43 | 43 | 12.3 | 12 | 12 |
| norms, adaLN, gates, rope, Python | 124 | 123 | 122 | 32.7 | 32.6 | 31.7 |
| block | 428 | 377 | 338 | 99.7 | 81.5 | 72.0 |
| block with `overlap_comm` | | 366 | 333 | | 81 | 74 |

**int8 accuracy.** Real activations captured during a clip (blocks 0/16/32/47, both stages), each linear against an
fp64 product with the exact Q8_0 weights, relative Frobenius error:

- 16F path: 0.001-0.003.
- int8: 0.009-0.04 for most layers; `ff.down` 0.039. The weight requantization alone is 0.002-0.016; the per-token
  activation quantization is most of it.
- `attn2.to_q` (text-attention queries): 0.164, with max/rms 52 in its input. Kept at 16F (`int8_skip`).
- SmoothQuant (alpha 0.5, scales from the same activations, so optimistic) would bring every layer to ≤ 0.022. Not
  implemented.
- The clip: same take; PSNR 18.0 dB against the 16F clip with the same seeds, the sampler's divergence (pose and
  expression differ, sharpness does not). `sdpa16` on top: 17.5-17.6 dB against both. For scale, a capture rerun of the
  16F path was 138 dB from the original (deterministic).

**The int8 GEMM** (`kernels/t10_int8`, sgl-kernel's sm75 CUTLASS kernel without torch): activation quantization plus
GEMM is 1.5-1.9× faster than the 16F GEMM at the large LTX shapes. At 14080×4096×8192 the GEMM takes 15.3 ms with the
256×128 tile (the default from M ≥ 2048), against 13.9 ms for `torch._int_mm`, which has no scale epilogue. The
kernel's fp32 output store was wrong for two tile shapes, so it always stores fp16 and the cast and bias run in torch.

**VAE decode, one tile on one card** (latent 16×12×12, so 384 px and 121 frames; random latent):

| | tile | peak | na3d | decoded vs fp32 |
|---|---|---|---|---|
| fp32, fp32 na3d kernel | 13.68 s | 10.05 GiB | 6.76 s (48%) | |
| fp16, na3d cast to the fp32 kernel | 9.83 s | 8.78 GiB | 6.77 s (68%) | 77.2 dB |
| fp16, comfy_kitchen eager na3d | 16.43 s | | 12.8 s | 77.2 dB |
| fp16, tensor-core na3d (`t10_na3d.cu`) | **3.84 s** | 5.06 GiB | 1.15 s (30%) | 77.2 dB |

The tensor-core kernel on the hot call (1, 129, 96, 96, 4, 64), window 11³: 0.162 s (10.0 useful TFLOPS) against
0.832 s for the fp32 kernel with casts. Its error against the eager na3d in fp32 is 2.2e-4 relative, the same as the
fp32 kernel's once rounded to fp16 (2.1e-4). Building it for 3 CTAs per SM (168 registers, a small spill) ran at
the same speed.

**Attention, one card, 16 heads × 128** (fp16 q/k/v, error against fp64):

| tokens | `gemm16` | memory-efficient SDPA | math SDPA |
|---|---|---|---|
| 3520 | 10.8 ms, 6.0e-3 | 6.0 ms, 2.8e-4 | 13.4 ms |
| 14080 | 121.2 ms, 5.9e-3 | 93.7 ms, 2.8e-4 | |

**Launch flags:** with `--fp16-text-enc --fp16-vae` in place of the bf16 ones the clip took 149.7 s instead of
153.8: latent upscaler 3.5 → 0.9 s, audio VAE decode 1.75 → 0.85 s; Gemma's two encodes stayed at 11.0 and 5.9 s.
PSNR 33.9 dB against the bf16-flag clip, audio correlation 0.988.

**adaLN per frame:** when the video timestep differs per latent frame (image-to-video: the conditioned first frame),
ComfyUI's `get_ada_values` expands each adaLN value to a [tokens, 4096] copy before it is used. The node keeps them
per frame and broadcasts instead (same arithmetic, bit-identical block output): a stage-2 block 325 → 293 ms, stage 1
72 → 65 ms (`bench_ltx_block.py 121 --int8 --attention sdpa16 --overlap`, default `--timestep frame`). In this
text-to-video graph every token shares one timestep, the values are single vectors already, and the clip time did not
change (`--timestep clip` benches that case).

**int8 attention** (`attention="int8"`: comfy_kitchen 0.2.37's `int8_attention`, Q/K int8 after a Hadamard
rotation, P uint8, V int8, fp32 softmax). One call at stage-2 shapes on one T10: video self-attention (14080 × 14080
tokens, 16 heads of 128) 89.4 → 28.4 ms, text attention (1024 keys) 6.3 → 2.9 ms. Block 0 with real weights against
the same block with fp32 attention, error of the block's video update: `sdpa16` 3.9e-3, `int8` 6.2e-3 (stage 1: 3.7e-3,
6.2e-3). Taking the audio attentions to int8 as well raised the audio update's error from 8e-5 to 2.4e-3 and saved
nothing, so they stay `sdpa16`. Block time 284 → 221 ms (stage 1 63 → 58). Clip, with the fp16 flags above: 148.8 →
132.7 s, stage 2 48.5 → 36.4 s (a step 15.3 → 11.4 s; more than the block bench predicts, the cards hold higher
clocks under the cap). Same take, 20.0 dB against the `sdpa16` clip, audio correlation 0.962.

**Fused elementwise kernels** (`kernels/t10_int8/t10_fused.cu`, on whenever `int8=on`; `LTX_TP_FUSED=0` turns them
off). A profile of the stage-2 block put ~95 ms of its card time in ATen elementwise chains, each pass reading and
writing a [14080, 4096] fp32 tensor. Five kernels replace the chains; one call each at stage-2 size on one T10:

| | ATen | fused |
|---|---|---|
| adaLN (rms_norm, × (1 + scale), + shift) and the int8 quantization of the result | 6.97 ms | 1.82 ms |
| FFN bias + gelu + int8 quantization (bias moved into the GEMM epilogue) | 9.03 ms | 1.09 ms |
| all-reduced fp16 partial → fp32, + bias, × gate, + residual | 4.97 ms | 1.92 ms |
| q / k: sums of squares, norm, rope, fp16 in the attention layout | 15.75 ms | 2.43 ms |
| attention output × per-head gate, int8 quantization | 1.51 ms | 0.28 ms |

Block (`--attention int8 --overlap --timestep clip`): stage 2 215 → 153 ms, stage 1 58 → 43 ms; block update error
against fp32 attention 6.20e-3 → 6.21e-3 (unchanged). Clip 132.7 → 115.8 s: a stage-1 step 3.0 → 2.1 s, a stage-2
step 11.4 → 8.0 s. Same take, 20.3 dB against the unfused clip, audio correlation 0.989.

**Shard build from block buffers.** The build sliced every shard out of the GGUF's memmap, so the file came in
through page faults with 128 KiB readahead: ~2 GB/s off an NVMe that reads 4.6 GiB/s with four 16 MiB preads in
parallel. In a clip it was worse than that (11.9 s for 48 blocks): ComfyUI moves the text encoder to RAM (~26 GB)
just before the build, the host is then short of memory, and pages read ahead were evicted before the builders used
them, so 27 GB came off the disk for 18.4 GiB of blocks. A reader thread now reads each block once (both cards slice
from the same buffer), with O_DIRECT and parallel preads, up to three blocks ahead of the slower card, and frees a
block's buffer once both cards have their shard; there is no page cache to reclaim or lose. The shards are
byte-identical. 48 blocks from a cold cache, outside ComfyUI: 10.4 → 4.7 s (reading the blocks into buffers through
the page cache instead: 6.0 s). In the clip: build 11.9 → 5.3 s, clip 115.8 → 109.1 s. `LTX_TP_DIRECT=0` reads
through the page cache, `LTX_TP_PREFETCH=0` goes back to the memmap.

**Gemma text encoder** (`TextEncoderLayerSplit`, `p100_te_split.py`). Gemma 4 12B in fp16 is 24.4 GiB; DisTorch2 kept
11 GB on each card and 2.4 GB in RAM. A clip spent ~29 s on it: load 6 s, first encode 10.3 s (4.2 s of it moving the
weights to the cards), second encode 5.8 s, and ~7 s copying it back to RAM at the start of stage 1 with the cards
idle. Three causes:

- ComfyUI runs every text encoder with fp32 activations (`sd1_clip` passes `dtype=float32`), so the linears cast
  their fp16 weights to fp32 and run fp32 GEMMs, without tensor cores: a profile put ~3.7 s of the 5.8 s in the 48
  layers' GPU time. The node runs the encoder's linears with fp16 inputs and fp32 output (fp32 accumulation,
  `torch.mm`'s `out_dtype`), scaling any row past fp16's range into it first. At Gemma's MLP shapes that is 5-7×
  faster (2e-4 relative error per GEMM).
- LTX-2.5 moves the Gemma output back to the card only where bf16 is supported (`lt.py`). On Turing it stays in RAM,
  so ComfyUI copied the 2.3 GB projection (all 49 layer outputs, 188160 features, to 6144) to RAM on every prompt
  and ran it on the CPU: 1.3 s. The node sends the input to the weights' card instead.
- Unloading for the sampler copies the encoder back to RAM. The node keeps the RAM tensors the encoder was loaded
  with, and the move back points each weight at them again: no copy. Peak RAM is unchanged (the encoder sat in RAM
  during sampling before too).

The node also runs each layer on the card that holds its weights (DisTorch2 runs all of them on one card and copies
the other card's layers over on every prompt). With fp32 activations that alone changed nothing (5.81 → 5.75 s per
encode, the copies hid behind the compute); with fp16 linears it keeps them out of the way, and with every layer on a
card (allocation `cuda:0,12gb;cuda:1,13gb;cpu,*`) nothing streams from RAM. Second encode 5.85 → 1.83 s,
first 10.3 → 5.9 s, stage 1 34.5 → 27.3 s; clip 109.1 → 93.0 s. In one server, a second clip with a new prompt:
85 s. The conditioning against the fp32 encode: relative error 2.5e-4 (prompt) and 7.4e-4 (negative), cosine 1.0.
The clip is the same take, 22.4 dB against the fp32-encoder clip (the sampler's divergence again).

ComfyUI's dynamic VRAM (on by default; these runs use `--disable-dynamic-vram`) crashes in its allocator (aimdo)
with an illegal memory access on the TP node's first forward.

**The clip after each change**, with the fp16 flags from the launch notes:

| | clip (s) |
|---|---|
| all of the table above (`sdpa16`) | 153 |
| `--fp16-text-enc --fp16-vae` | 149.7 |
| per-frame adaLN values (no change for text-to-video: one timestep for the whole clip) | 148.8 |
| `attention="int8"` | 132.7 |
| fused elementwise kernels | 115.8 |
| shard build from block buffers | 109.1 |
| `TextEncoderLayerSplit` | 93.0 |
| prompt padding trimmed, text connectors cached and fp16, Gemma reloaded from page-locked RAM | 89.7 (hotter cards: 1102 MHz average against 1157) |
| fused VAE decoder blocks (`fused_blocks`) | 86.6 (1108 MHz) |
| int8 decoder GEMMs (`int8_gemms`) | **83.7** (1108 MHz; the decode is 1.2 s of the 2.9, the rest model-load time) |
| *2026-12-25, second pass: host quiet (qwen-fast stopped), Gemma read from disk; the same graph* | 80.8–83.8 cold, 68.1–69.2 warm |
| fused norm + rope for the audio ↔ video cross attentions | step sums −0.6 s |
| `keep_cuda_cache` | **78.6–78.9** cold, **65.0–65.2** warm |
| `SaveVideoFrameThreads` (save 1.96 → 1.0 s) | **77.9** cold, **64.2** warm |
| VAE loaded during stage 1 (`VAELoaderP100`) | **75.8** cold, 64.2–65.1 warm (the VAE is cached when warm) |
| one-kernel Q8_0 → int8 build, no transposed copy in the 16F linear, one-kernel dequant for the audio linears | **75.8** cold, **63.2–64.1** warm (stage-1 steps 2.1 → 2.0 s cold) |

**Smaller levers.** A timing hook on ComfyUI's load, unload and conditioning calls (card-synchronized) accounted
for the time outside the sampler steps and the decode. Four changes:

- **Prompt padding** (`trim_padding` on `TextEncoderLayerSplit`). ComfyUI's LTX tokenizer left-pads every prompt
  to 1024 tokens; Gemma masks the padding out of attention, its RoPE sees only relative positions, and the encoder
  keeps only the prompt's tokens of the output. Without the padding a prompt encodes in 0.47 s instead of 1.83. In
  fp32, trimmed against padded differs by 1.4e-5 and 2.8e-6 (rounding). The fp16 encode trimmed is 3.1e-4 and 2.2e-4
  from ComfyUI's fp32 padded encode, closer than the padded fp16 encode was (7.4e-4 and 2.5e-4).
- **Text connectors.** The step that turns a prompt into the cross-attention context (8 + 8 transformer blocks
  over 1024 tokens, padded with learned registers, so the trim does not shorten them) runs when each sampler
  starts, for each prompt: 4 × 0.93 s per clip, in fp32 on Turing. `LTXAVTensorParallel` now caches its results, so
  stage 2 reuses stage 1's (the video frames are identical to the clip without the cache), and `connector16` runs
  its linears with fp16 inputs and fp32 output: 0.93 → 0.42 s, the context 7e-5 from fp32, the same take (30 dB).
  Together 3.7 → 0.8 s per clip.
- **Gemma reload.** The sampler evicts Gemma, so every clip, warm or cold, loads it again. DisTorch2 loads each
  module onto the compute card from pageable memory, then moves those assigned to the other card on: 3.4 s.
  `keep_ram_copy` now page-locks the kept RAM copy (1.6–2.1 s, once per load of the encoder) and copies each module
  straight to its assigned card, asynchronously, so both cards fill at once: 1.1 s.
- **Shard build buffers.** With 24 GB page-locked, the build's read slowed from 4.3 to 12.5 s in the clip (not in
  a standalone read, without the clip's memory pressure). numpy advises huge pages for large arrays; with the
  cgroup near its cap and a third of RAM unmovable, each fault in a new block buffer compacted memory (the host's
  compaction stall count climbs during a clip). The reader now reuses a few anonymous-mmap buffers: read 5.2 s,
  shards identical to the memmap's (1836 tensors over 9 blocks, read windows 1 and 3).

Cold clip 93.0 → 89.7 s, with the cards ~5% slower in the new run (1102 against 1157 MHz average SM clock); a
second clip in the same server with a new prompt 85.2 → 77.1 s at the same clocks (1090 and 1102 MHz). The changes
that leave values alone check out exactly: the cache, page-locking and the buffer pool give bit-identical video
frames. Not changed: 0.7 s emptying the CUDA cache when stage 1 starts (ComfyUI's `free_memory`), 2.3 s loading
the sampler's model (1.1 s warm), 2.0 s loading the VAE (cold server only), 2.1 s encoding the mp4. Moving the
sampler's 2.65 GB of non-block weights from RAM to `cuda:1` changed nothing: the connectors are compute-bound and
the per-step adaLN tables are small.

The audio of two runs whose video frames are identical still differs (~32 dB): the vocoder's transposed
convolutions run nondeterministic cuDNN algorithms (2e-5 between decodes of one latent, identical with
`torch.backends.cudnn.deterministic`), and the AAC encoder turns that into coding-noise-sized differences. Compare
clips by their video frames.

**Video decode: fused decoder blocks** (`fused_blocks` on `VAEDecodeTiledMultiGPU`; `t10_vae.py`,
`kernels/t10_vae.cu`). One tile (384 px, 121 frames) on one T10, fp16 with the tensor-core na3d, took 3.63 s. Its last
stage, 8 blocks of 256 channels over 1.1M tokens, was 3.22 s of that: na3d 1.05 s, GEMMs ~0.6 s, and ~1.5 s of
elementwise passes. Those passes are RMSNorm, AdaLN modulate, the copies that split qkv into q, k and v, q/k RMSNorm
+ RoPE, SiLU × up and the residual adds. comfy_kitchen's CUDA backend is off under torch cu12x, so its `rms_rope_` runs
as a chain of eager torch ops. Stages 1-4 took 0.36 s.

The fused blocks run RMSNorm + modulate as one kernel, write qkv to one buffer, and normalize and rotate q and k in
place there. The tensor-core na3d reads q, k and v from that buffer and writes its output over q (each CTA reads only
its own queries, before its key loop). SiLU × up is one more kernel.

| one tile, one T10 | time | peak | from the fp32 decode |
|---|---|---|---|
| stock blocks, fp16 | 3.63 s (3.89 s in the test run) | 5.06 GiB | 77.2 dB |
| fused blocks | 2.52 s (2.82 s) | 4.35 GiB | 77.6 dB |

- Each kernel is closer to an fp64 reference than the stock fp16 ops it replaces, since it rounds once
  (`tests/gpu_test_t10_vae.py`). A real block of each stage is as far from the fp32 block as the stock fp16 block
  (2.9e-4; 3.7e-4 against 3.8e-4 for stage 5).
- That needed the residual adds to round as the stock ones do: the branch first, then x + branch. Adding inside the
  GEMM (`addmm_` into x, with the bias folded into the next pass) saved ~4% of the tile. But it rounds twice at the
  residual's magnitude, and with cuBLAS's fp16 split-K reduction the blocks reached 1.2-1.6× the stock error (tile
  76.7 dB).
- Decode node in the clip 17.5 → 13.8 s (tiles 16.0 → 12.2 s). Clip 89.7 → 86.6 s cold, and 77.1 → 74.1 s for a
  second clip in the same server, at the same clocks.
- The two-card decode equals the one-card decode with the same option, bit for bit (`tests/gpu_test_vae_tiled.py
  --fp16-fused`, a real 121-frame 704×1280 clip).
- The mp4s against the previous run's (same seeds; the sampler is deterministic) are 48 and 46 dB apart. That is the
  encoder's floor, not the decode: on this clip, frames 77 dB apart in float flip 2.9% of the 8-bit values, and they
  come out 44.5 dB apart after SaveVideo's H.264 CRF 18 encode. As with the audio, compare decoded frames.
- The tile now: stage 5 2.2 s, of which na3d 1.05 s and GEMMs ~0.75 s.

**Decode tiles.** The 384/64 px tiles of a 704×1280 frame cover 25% more latent than the frame (8 tiles over
24×46 latent pixels for 22×40). With the fused blocks a 672×704 px tile fits a T10 (10.9 GiB peak, against ~15 GiB
with the stock blocks), and costs the same per pixel as a small one. `tile_size_w` (new, the tile width; `tile_size` is
then the height) lets two such tiles cover the frame evenly, one per card: `tile_size=672, tile_size_w=704`. In the
clip the decode pool took 11.5 s instead of 12.2 (decode node 13.8 → 13.1 s, with the cards ~4% slower). The cards
were balanced (busy 10.0 and 10.4 s), and 1.1 s went on ComfyUI's CPU blend of the last tile. The example keeps 384 px
tiles, which fit without the fused kernels.

Tile size is not a quality lever. On a real clip, a 672×704 px region decoded in one piece and in 384/64 tiles is
40.1 dB apart (max difference 0.25 of the range, 66% of 8-bit values differ). With one seam (two full-width tiles) it
is 40.3 dB, with the same profile: rows next to the region's own top edge agree at 53-57 dB, and rows more than
~200 px from it are at 37-39 dB. The decoder sees far: stage 1 alone is 4 blocks of 7-wide windows at 32 px per latent
pixel (±380 px), and its windows shift inward at a tile edge as at a frame edge. So any tiling moves most of a tile.
That is ~37 dB more than the fp16 and fused-block changes do (77 dB from the fp32 decode). An untiled decode of the
frame would need ~22 GiB on one card.

**int8 decoder GEMMs.** The decoder's linears were ~1.0 s of a 384 px tile in fp16. On int8 tensor cores (t10_int8,
per-token activation and per-channel weight scales) they take 0.71 s, but a separate pass to quantize the activations
took back all of it: a tile 2.80 → 2.71 s. So the fused kernels now write their output as int8 rows with a scale per
row: rms_mod before qkv and before gate+up (now one GEMM), and SiLU × up before down. The attention and context
projections stay fp16; their inputs come from na3d and the latent context, where a quantize pass costs more than
their int8 GEMM saves. The weights are quantized when a decode starts (~30 ms a card) and dropped at its end, so they
take no memory while the VAE sits offloaded. The default CUTLASS tile shapes are within 15 ms per tile of the best one
for each GEMM.

| one tile, one T10 (test run) | time | peak | real tile from fp32 | random latent from fp32 |
|---|---|---|---|---|
| fused blocks | 2.91 s | 5.25 GiB | 84.5 dB | 77.6 dB |
| fused blocks + int8 GEMMs | 2.56 s | 5.57 GiB | 64.3 dB | 50.2 dB |

- 64 dB is 0.2 of an 8-bit level RMS. On another 384 px region of the clip the worst pixel was off by 0.038 of the
  [-1, 1] range (5 levels). Each GEMM costs about the same: int8 qkv alone gives 67.6 dB, gate+up 67.2, down 64.7.
  A random latent drives the decoder's activations harder, hence its lower figure.
- Per block, int8 is within 3.3e-3 of the fp32 block (stage 5), against 3.7e-4 in fp16.
- Clip: decode node 13.8 → 12.6 s and 14.9 → 13.6 s for the second clip (8 tiles in 11.0 s; cards busy 10.3 and
  10.6 s), at the same average clock (1108 MHz). Clip 86.6 → 83.7 s cold, 74.1 → 73.1 s warm. The rest of the cold
  gain is the text encoder's load (7.5 → 6.3 s), and sampling ran ~1 s slower on hotter cards.
- The two-card decode equals the one-card decode, bit for bit (`tests/gpu_test_vae_tiled.py --fp16-fused --int8`).
- The tile is now ~2.55 s: na3d 1.05 s, the int8 GEMMs and fp16 projections ~0.5 s, the rest elementwise.

**The tensor-core na3d kernel, tuned.** No profiler counters here (they need admin rights), so the cost of each part
came from ablation: builds that drop one part, timed interleaved with the original in one process on the hot call
(stage 5, (1, 121, 96, 96, 4, 64), window 11³; the clock drifts with heat, so A/B pairs, never runs minutes apart).
Each chunk keeps its real coordinates in these builds, so the per-warp chunk skipping stays as it is. A first try
that froze the coordinates also skipped three warps' work and read 2.3×.

| build (results wrong, timing only) | stage 5 | clock |
|---|---|---|
| original | 1.00 | 930 MHz |
| no K / V loads after the first chunk | 1.37× | 1140 MHz |
| the same load instructions, served from L1 | 1.23× | 1215 MHz |
| K loads only | 1.20× | 1065 MHz |
| half the S = QKᵀ products | 1.10× | |
| half the PV products | 1.09× | |
| no exponentials | 1.06× | |
| 3 CTAs per SM (168 registers) | 0.99× | |

- The K / V traffic is ~27% of the time, and under the 100 W cap it also costs clock: the builds without it run
  200-300 MHz faster. A CTA streams 2744 keys for its 64 queries, 50 GB from L2 per call.
- The blocks launched w-fastest: neighbours in t share 10/14 of their key frames but launch ~7 waves apart, after
  L2 (4 MiB) has dropped them. A grouped launch order (t in pairs, h in eights, as Triton groups GEMM tiles) keeps
  neighbours in all three axes resident together: 1.065, 1.067 and 1.083× in three interleaved runs (1.10× in the
  test run, on hot cards), bit-identical. Groups of 4×4, 1×8, 2×12, 2×16 and 4×8 were 1.03-1.07×; heads innermost
  0.78×. The 112 resident CTAs' key regions take ~6.5 MB whatever the order, so this is about the limit for it. On
  the decoder's 3×5×5 windows (stage 4) the order costs ~2%, so the launcher turns it on only for windows ≥ 8× the
  query block.
- Tried and dropped: 128-query CTAs (8 warps; keys streamed per query 42.9 → 27.6) ran 0.94× even with ~150 MHz more
  clock: at 232 registers only one CTA fits an SM, and each `__syncthreads` then stalls it. `ex2.approx.f16x2` for
  P: no change on stage 5, 1.04× on stage 4. More CTAs per SM: no change.
- Left: each warp's 16 queries (1×4×4) see a 11×14×14 union of windows, so 62% of its products are useful (2×2×4
  warps: 66%). Double-buffered shared memory with one barrier per chunk needs the 144-byte padded rows swapped for a
  swizzle to fit two CTAs per SM.

**8 s clip (193 frames) on two T10s**, the graph above with 193 frames: the same prompts, seeds and settings as the
two-P100 example (`ltx25_t2v_2gpu_api.json`), apart from the Turing options. It fits in memory as it is
(`ff_chunk_tokens=8192`). Against the two-P100 clip measured on 2026-12-13 ("Everything together" above):

| | 2× P100 | 2× T10 |
|---|---|---|
| power caps | 2 × 150 W | 2 × 100 W |
| stage 1 (8 steps, shard build included) | 137.9 s | 36.1 s (3.3 s/step) |
| stage 2 (3 steps) | 185.6 s | 43.8 s (~14 s/step) |
| video decode (16 tiles) | 76.8 s | 29.1 s |
| clip | 447 s | **132.6 s** (a second clip in the same server, new prompt: 129.1 s) |

The P100 pair had one card behind the chipset (NCCL all-reduce ~2 GB/s); the T10s share one PCIe 4.0 switch, so part
of the gap is the link.

Flash and cuDNN SDPA have no sm_75 kernels. The node's `sdpa` mode passes fp32 q/k/v, which misses the tensor cores;
`sdpa16` casts to fp16 first and runs in the same query chunks as `gemm16`, so `overlap_comm` works with it.

### Second pass on two T10s (2026-12-25)

A second pass over the same clip, measured stage by stage against ceilings taken from these cards' own peaks at the
100 W cap. The stage table, the peaks and one row per idea (adopted, dropped, open) are in
[lever-ledger-t10.md](lever-ledger-t10.md).

**Cold loads and page cache.** With Gemma's safetensors already in page cache, the cold load OOMed the host (a global
OOM, raised while the driver page-locked memory): ComfyUI held the 24 GiB mapped file and `keep_ram_copy`'s 24 GiB
page-locked copy at once, and the kernel did not reclaim the mapped pages. Read from disk (cache dropped first, as a
fresh boot has it), the same clip passes. The runs below drop the file from page cache before each cold clip.
Baseline that way: **80.0 s cold, 67.4 s warm**.

**Where the time went.** A stage-2 block (one card, 161 ms of kernels): NCCL all-reduces 49 ms, int8 GEMMs 38,
attention 30, fused kernels 26, other ATen ops 17. Skipping the large all-reduces (wrong output, timing only) takes
the block from 150 to 128 ms (stage 2) and 40 to 31 ms (stage 1). That is the most any all-reduce lever can save:
about 3 s of stage 2 and 3 s of stage 1.

**Audio ↔ video cross attentions through the fused kernels.** The two cross attentions between the streams kept
the torch path: q / k norm and rope as fp32 ops over the video side's 14080 rows, then a cast. They now take the
path `attn1` / `attn2` use: q / k / v out of their linears as fp16 (bias in the int8 epilogue), one `norm_rope` pass
each into SDPA's layout. SDPA itself stays fp16, as before. Error against an fp32 reference on captured stage-2 rows:
1.13e-2 (a2v) and 1.10e-2 (v2a), the same as the stock path (fused against stock 2.7e-5 and 1.3e-4). Sub-layers:
a2v 51.2 → 47.2 ms, v2a 37.8 → 34.0 ms. Block: 153 → 147 ms (stage 2), 42.5 → 40 ms (stage 1). In the clip (old, new,
old; whole-clip times drift with card temperature, so the step sums are the comparison):

| | stage 1 steps | stage 2 steps | clip cold / warm | busy SM clock |
|---|---|---|---|---|
| old | 14.8 s | 21.9 s | 80.8 / 68.1 s | 1248 MHz |
| new | 14.7 s | 21.6 s | 82.7 / 70.1 s | 1141 MHz |
| old | 15.0 s | 22.4 s | 83.6 / 72.1 s | 1204 MHz |

About 0.6 s of steps per clip, at a lower clock than either old run. `LTX_TP_AV_FUSED=0` turns it off;
`tests/gpu_test_av_fused.py` checks it.

**Cold loads, fixed.** Two causes, two commits in `TextEncoderLayerSplit`:

- ComfyUI's Gemma tokenizer keeps its model data (0.1 GiB) as a view of the checkpoint's safetensors mapping, which
  kept the whole 26 GB file mapped and resident next to the encoder's 24.4 GiB of weights. The node now copies the
  tensors the tokenizer holds: RSS after the node 26.6 GB anonymous + 26.1 GB file → 27.7 GB.
- That alone still lost one clip in four. Page-locking the 24.4 GiB copy (`keep_ram_copy`) is a long-term pin, and
  the kernel migrates pages before pinning them. The migration needed free memory that the checkpoint's 26 GB of
  freshly read page cache did not give up in time: the OOM trace runs through `pin_user_pages` →
  `migrate_longterm_unpinnable_folios`. The node now drops that file's page cache before pinning. Later loads of
  the encoder come from the kept copy anyway.

Since then every cold clip has passed (b7, ne7, kc1). A cold clip with Gemma still in page cache (a restarted
server) now loads it in 2.9 s instead of 7.0, for 75.6 s.

**`keep_cuda_cache`** (`LTXAVTensorParallel`, on in the example). ComfyUI calls `soft_empty_cache` after every model
load and unload (31 times in a two-clip run). Each call synchronizes and hands torch's cached blocks back to the
driver, and the next allocations take them back. With the option, calls without `force` return at once.
ComfyUI counts torch's cache as free memory, so its load decisions do not change. Warm clips: 66.0 / 67.5 / 68.7 s
without, 65.0–66.3 s with (four runs); `free_memory` 2.5 → 1.0 s and `load_models_gpu` 4.1 → 2.9 s per clip. Six
clips with it on, no errors. Memory that other custom nodes allocate outside torch would find less free, hence an
option.

**`SaveVideoFrameThreads`** (in the example). Save Video took 1.96 s of every clip. Its encode loop converts
each float frame to uint8, and the VAE's frames are channel-planar, so the conversion and PyAV's wrap of each frame
copy strided memory (~1.3 s of the 2). PyAV also opens libx264 with slice threads only. The node converts all frames
once to packed uint8, with the same truncation, so the encoder gets the same bytes, and opens H.264 with frame
threads. Then it runs Save Video's own code. Bench on the clip's frames: 2.07 → 0.98 s, 45.64 vs 45.75 dB against
the source frames. In the clip: 1.01 / 0.97 s; the same take's two encodes differ by 47.9 dB (encode only).
Frame threads alone gave little (1.94 → 1.88 s): the conversion was the bottleneck once the encoder ran in the
background.

**VAE load during stage 1.** ComfyUI runs `VAELoaderP100` after the first sampler, and the load took 1.9 s with
the cards idle. The node's `IS_CHANGED` (ComfyUI calls it for every node when a prompt starts) now records the
request, and `LTXAVTensorParallel` starts the load in a thread once its shards are built; the node then joins it.
Started at the sampler's start instead, the load slowed the shard build (stage 1 +0.6 s). Cold clip 77.9 → 75.8 s;
the video's frame hashes match the clip before.

**Three exact kernels for leftover work** (each bit-identical; `tests/gpu_test_t10_requant.py`):

- the shard build's Q8_0 → int8 requantization in one pass per row (`t10_requant.so`, its own library without
  CUTLASS), with torch's arithmetic, including its reciprocal for scalar division. The build alone takes
  3.8–3.9 s instead of 4.7–4.8; in the clip it now waits on the O_DIRECT read of 18.4 GiB (3.4–3.8 s). Reading
  through the page cache instead is slower (7 s): the GGUF does not stay cached between clips.
- the fp16 linear (`attn2.to_q`) hands cuBLAS its dequantized weight transposed instead of copying it: 1.72 → 1.47 ms
  at 3520 rows, nothing visible in the clip.
- the audio-token linears (126 rows, exact fp32) dequantized their weights through an fp16 multiply and a cast on
  every call; one kernel now writes the fp32 weights. Kernel time per block 40.4 → 39.1 ms at stage 1; cold
  stage-1 steps 2.1 → 2.0 s.

**Cold loads still need free host memory.** ComfyUI's text-encoder loader copies Gemma from its mapping at
~10 GB/s, so the process holds ~23 GB anonymous plus ~22 GB of mapped checkpoint for a moment. With the host's page
cache full, that peak OOMs host-wide, even though tens of GB of cache could be dropped: reclaim does not keep up
(traced: MemFree reaches 0 while 28 GB of inactive cache stays). Five cold clips in a row died this way until the
cache was dropped first; a clip that dies before `TextEncoderLayerSplit` runs also leaves Gemma cached, which sets
up the next one. The test script now drops its own cgroup's cache (`memory.reclaim`) before each clip. A real fix
belongs in the loader (copy in pieces, dropping each piece's file pages).

**The denoise stages run at the power cap**, both cards at 95–102 W and 97–99% busy through both stages. There,
time follows energy, and a lever that only hides work behind other work gives its gain back as clock. A
copy-engine all-reduce was the test case. Two-card swaps through `cudaMemcpyPeerAsync` on each card's own stream
move 12.9 GB/s each way at once, so a 110 MiB partial takes 8.9 ms against NCCL's 10.8, with no SMs. Results:

- bit-identical outputs;
- block 150 → 145.5 ms (stage 2) and 41 → 37 ms (stage 1, overlapped in 128-row-aligned quarters);
- clip steps 2.102 → 2.096 s (stage 1) and 8.03 → 7.97 s (stage 2).

Not kept. By the same bound (skipping the all-reduces altogether saves 22 ms of a 150 ms block), sequence
parallelism and int8 all-reduces are not worth their size here. What does carry over is removing work (bytes
moved, fp16 → int8, as the cross-attention change did) and host-side time.

**Tried and lost.**

- Copy-engine all-reduce, above.
- NCCL settings (1–2 channels, 128 threads, Simple protocol, 16 MiB buffers): no gain; `NCCL_P2P_USE_CUDA_MEMCPY=1`
  hung.
- Finer overlap chunks. The overlap path all-reduces each query chunk of attention (9600 rows) and each 8192-row FFN
  chunk while the next one runs, and stage 1 (3520 rows) fits in one chunk, so it never overlaps. Smaller chunks:
  stage 1 40 → 39-40 ms, stage 2 151 → 152-158 ms. A NCCL kernel running next to the compute slows the compute
  about as much as it hides.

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
- **CUDA graphs for the LTX TP blocks on two cards:** a stage-1 block replays at 302.7 ms against 302.9 eager
  (bit-identical); the GPUs are idle only 0.3% of a block, so the 4-card launch overhead does not carry over.
  Stage-1 all-reduce overlap gained ~1% (299.5 → 296.2 ms). Details and the opt-in `replicate_a2v` / lossy
  `reduce8` byte cuts are on branch `claude/lucid-austin-4162a3`, not merged.
- **`replicate_a2v` (a2v cross attention whole on every card):** ported onto main and tested, then removed. Stage 2 1283 → 1239 ms per block, but only ~2% per 8 s clip (446.5 → 438.3 s), and it needs ~1 GiB more per card, so a 10 s clip runs out of memory in stage 2. Code kept on local branch `backup/replicate-a2v`.
- **Forcing NCCL P2P on two cards behind the chipset:** see "Two cards" above; +4.7% stage 2 with `overlap_comm`.
- **Pinned host staging for the shard build:** no gain, because the host link is the limit either way.
- **Keeping the shards in host RAM between clips:** the copy back is the same link-bound ~6–7 s, and H3 has no RAM to
  spare for it.
- **H3 at 3 steps instead of 4:** 589 s per clip, but the turbo LoRA is distilled for 4 steps and the picture breaks
  up after ~1.5 s (PSNR 22.1 dB vs 4 steps). Kept at 4.
- **Attention pass sizing** (query rows × heads per pass, per-head vs batched PV): every variant was bit-identical,
  and the best saved ~3% of attention time. The softmax kernel was the real lever.
