# Lever ledger: LTX-2.5 text-to-video on 2× Tesla T10 (100 W cap)

The clip: [../examples/ltx25_t2v_2xt10_api.json](../examples/ltx25_t2v_2xt10_api.json), 704×1280, 121 frames with
audio, 8 + 3 steps, every option on. One row per idea, including the ones that lost. Estimates are seconds of the
whole clip. Statuses: **open**, **trying**, **adopted** (default path), **opt-in** (behind a flag; on in the example
graph unless noted), **dropped**, **blocked**. Numbers before 2026-12-25 are from [results.md](results.md) ("Two Tesla
T10s").

## Where the clip stands (2026-12-25)

After this pass: **75.8 s cold, 63.2–64.1 s warm** (from 80.8–83.8 / 68.1–69.2 on the same quiet host), and
cold loads no longer OOM. Rows 25, 26, 27, 33, 34, 37, 40 and 45 landed; the ranked remainder is at the end.

Baseline b1: **84.6 s cold, 70.3 s warm** (second clip in the same server, new prompt), busy SM clock 1155 MHz
(cards ~1210 MHz in the cold clip's GPU stages). It reproduces the recorded 83.7 / 73.1 s. With Gemma dropped from
page cache before each cold clip (row 40) and qwen-fast stopped: **80.0–81.7 s cold, 67.4–69.2 s warm**.

**The denoise stages run at the power cap.** In the clip both cards sit at 95–102 W and 97–99% utilization through
stage 1 and stage 2, the clock floating 1000–1250 MHz. There, time follows energy: a lever that hides work behind
other work (overlap, copy engines) saves no energy, the clock drops, and the gain goes. The block benchmark runs in
bursts too short to reach that state, so it overstates such levers: the copy-engine all-reduce was 3–10% faster per
block and 0.3–0.75% faster per step in the clip. Levers that remove work (bytes moved, fp16 → int8) carry over, as
row 25 did. Host-side waits (loads, `empty_cache`, encode, mp4) are outside the cap altogether.

Measured peaks of these cards at the 100 W cap (`peaks.py`: sustained 8 s, second half):

| | peak | clock | note |
|---|---|---|---|
| fp16 GEMM 8192³ (cuBLAS) | 32.5 TFLOPS | ~640 MHz, 97 W | 50.5 GFLOPS per MHz |
| int8 GEMM 8192³ (`torch._int_mm`) | 63 TOPS | ~716 MHz, 98 W | 87.4 GOPS per MHz |
| DRAM copy | 293 GB/s | 1590 MHz | read + write |
| host → card, pinned | 13 GB/s one card, 25 GB/s both | | each T10 is PCIe 3.0 x16 behind a Gen4 switch |
| NCCL all-reduce, fp16, 2 cards | 10.7 GB/s algbw | | 110 MiB partial: 10.8 ms |
| NVMe, O_DIRECT 4 × 16 MiB | 4.1–4.6 GiB/s (shard reader, quiet disk); 1.1 GiB/s while qwen-fast streams ~1 GB/s | | |

Inside a block the int8 GEMMs ran at ~100 TOPS (bench clock 1270–1490 MHz): back-to-back GEMMs are held to ~716 MHz
by the power cap, but mixed with memory-bound kernels they burst higher. So the ceilings below use the per-MHz peak
at the stage's own busy clock; the sustained figure would put the GEMM floor above the measured time.

| stage | cold | warm | busy SM clock (card 0/1) | ceiling | basis |
|---|---|---|---|---|---|
| Gemma load (24.4 GB fp16) | 7.1 + 1.7 pin | 1.1 | | 5.3 s cold / 1.0 s warm | 24.4 GB off disk at 4.6 GB/s; from pinned RAM at 25 GB/s |
| two prompt encodes | 2.8 (incl. reload 1.2) | 1.5 (incl. reload 1.1) | 1590 | ~0.1 s per prompt | 24.4 GB of weights at 293 GB/s, layer split = one card at a time |
| shard read + build (18.4 GiB) | 5.7 / 6.4 | 6.1 / 7.3 | | 4.0 s | disk 4.6 GiB/s (contended disk: 5.7–6.1 s) |
| stage 1, 8 steps | 28.0 (7 × 2.1 s + build) | 27.2 | 1340/1308 | 1.1 s per step serial, 0.6 overlapped | per block: GEMM 0.95 TOP at 114 TOPS = 8.3 ms, attention ~1 ms, all-reduce 4 × 28.8 MB = 10.8 ms, residual traffic ~3 ms |
| VAE load | 2.1 | 0 | | ~0.5 s | 1.6 GB bf16 → fp16, mostly CPU |
| latent upscaler | 0.9 | 0.7 | | <0.2 s | |
| stage 2, 3 steps | 25.1 (5.9 + 2 × 8.2) | 25.9 | 1194/1158 | 5.0 s per step serial, 3.1 overlapped | per block: GEMM 3.78 TOP/card at 103 TOPS = 37 ms, int8 attention 1.62 TOP = 16 ms, all-reduce 4 × 115 MB = 41 ms, residual traffic ~12 ms |
| audio VAE decode | 0.8 | 0.7 | | | |
| video decode (8 tiles, 4 per card) | 11.5 (pool 9.9, cards busy 9.4/9.6) | 12.0 | 1020/1131 | ~3.4 s | per tile: na3d 12.2 TFLOP at ~50 TFLOPS = 0.25–0.38 s, int8 GEMMs 18.7 TOP = 0.19 s, elementwise ~36 GB = 0.12 s, stages 1–4 ~0.15 s |
| mp4 (H.264 CRF 18) | 2.2 | 2.1 | CPU | ~0.5 s | x264 with frame threads 0.4 s, conversion vectorised |
| `soft_empty_cache` (8 calls, inside the rows above) | 2.2 | 2.5 | | 0 | |

A stage-2 block, one card, 161 ms of kernel time (`kprof3.py`, timed blocks only): NCCL all-reduces 49, int8 GEMMs and
the 16F `attn2.to_q` 38, int8 attention and audio SDPA 30, fused t10 kernels 26, leftover ATen ops 17.

## Ledger

| # | stage | lever | estimate | measured | accuracy | status | notes / commit |
|---|---|---|---|---|---|---|---|
| 1 | denoise linears | int8 tensor cores, per-token / per-channel scales | ~20 s | clip 220 → 205 s | per layer 0.009–0.04 vs 16F 0.001–0.003 | adopted | `int8=on` |
| 2 | VAE | fp16 VAE | | decode ~60 → 38.7 s | 77 dB vs fp32 | adopted | launch flag |
| 3 | VAE attention | tensor-core na3d (fp16 mma) | | decode 38.7 → 18.2 s | 2.2e-4, same as fp32 kernel rounded | adopted | `t10_na3d.cu` |
| 4 | denoise attention | memory-efficient SDPA in fp16 (`sdpa16`) | | clip 163 → 153 s | 2.8e-4 vs 6e-3 for `gemm16` | adopted | |
| 5 | text encoder, VAE | fp16 launch flags instead of bf16 | | 153.8 → 149.7 s | 33.9 dB clip | adopted | |
| 6 | denoise other | per-frame adaLN broadcast | 0 for t2v | block 325 → 293 ms (i2v only) | bit-identical | adopted | no change for text-to-video |
| 7 | denoise attention | int8 attention for attn1 / attn2 | | clip 148.8 → 132.7 s | block update 6.2e-3 vs 3.9e-3 | opt-in | `attention="int8"` |
| 8 | denoise attention | int8 for the audio attentions | | no time saved | 30× the error | dropped | |
| 9 | denoise other | five fused elementwise kernels with the int8 quantization | ~15 s | clip 132.7 → 115.8 s | 6.20e-3 → 6.21e-3 | adopted | |
| 10 | load | shard build from O_DIRECT block buffers | ~6 s | build 11.9 → 5.3 s | byte-identical | adopted | |
| 11 | text encoder | layer split, fp16 linears, no copy back | | clip 109.1 → 93.0 s | 2.5e-4 | opt-in | `TextEncoderLayerSplit` |
| 12 | text encoder | trim prompt padding | | encode 1.83 → 0.47 s | 1e-5 in fp32 | opt-in | |
| 13 | conditioning | cache text connectors, fp16 connector linears | | 3.7 → 0.8 s | bit-identical / 7e-5 | opt-in | |
| 14 | load | Gemma reload from pinned RAM, straight to each card | | 3.4 → 1.1 s | bit-identical | opt-in | |
| 15 | load | pooled anonymous-mmap read buffers | | read 12.5 → 5.2 s | identical | adopted | huge-page compaction trap |
| 16 | load | sampler's non-block weights to cuda:1 | | no change | | dropped | |
| 17 | VAE decode | fused decoder blocks | | clip 89.7 → 86.6 s | 77.6 dB vs 77.2 stock | opt-in | `fused_blocks` |
| 18 | VAE decode | residual add inside the GEMM | ~4% of tile | | 1.2–1.6× stock error | dropped | rounding order |
| 19 | VAE decode | int8 GEMMs with a separate quantize pass | 0.3 s/tile | tile 2.80 → 2.71 s | | dropped | see 20 |
| 20 | VAE decode | int8 GEMMs, quantization fused into the producers | | clip 86.6 → 83.7 s | real tile 84.5 → 64.3 dB | opt-in | `int8_gemms` |
| 21 | VAE decode | 672×704 tiles, one per card | ~0.7 s | decode 13.8 → 13.1 s | tiling error unchanged (~40 dB from untiled) | opt-in (off in example) | `tile_size_w` |
| 22 | VAE attention | grouped launch order | 5–10% of na3d | 1.065–1.10× on stage 5 | bit-identical | adopted | |
| 23 | VAE attention | 128-query CTAs | ~10% | 0.94× | | dropped | one CTA per SM |
| 24 | VAE attention | `ex2.approx.f16x2`, 3 CTAs/SM | | no change | | dropped | |
| 25 | denoise attention | fused norm + rope for the audio ↔ video cross attentions | ~1.5–2 s: ~8 ms/block stage 2 in torch ops | block 153.5 → 147 ms (stage 2), 42.5 → 40 ms (stage 1); clip old/new/old step sums s1 14.8/14.7/15.0, s2 21.9/21.6/22.4 s: ~0.6 s | error vs fp32 1.13e-2 / 1.10e-2, same as stock (fused vs stock 3e-5 / 1.3e-4) | adopted (3a59337) | `_attention_av`, `LTX_TP_AV_FUSED=0` off; `tests/gpu_test_av_fused.py` |
| 26 | pipeline | keep torch's GPU cache through ComfyUI's `soft_empty_cache` (`keep_cuda_cache`) | ~2 s (2.2 cold / 2.5 warm in the timed calls) | warm 66.0/67.5/68.7 → 65.0–66.3 s (4 runs); `free_memory` 2.5 → 1.0 s, `load_models_gpu` 4.1 → 2.9 s | exact | adopted, opt-in (eb807a5; on in the example) | 31 calls skipped per two-clip run, no errors in 6 clips; other nodes' own cudaMalloc would see less free memory |
| 27 | output | convert the frames to packed uint8 once + libx264 frame threads (`SaveVideoFrameThreads`) | ~1.2 s | save 1.96 → 1.0 s; clip 78.6/65.1 → 77.9/64.2 s | same encoder input; 45.75 vs 45.64 dB vs source | adopted (6457fb6; in the example) | frame threads alone 1.94 → 1.88 s: the per-frame conversion of channel-planar float frames (~1.3 s) was the bottleneck |
| 28 | denoise all-reduce | sequence-parallel residual: reduce-scatter fp16, norms on half the tokens, all-gather the int8 rows the next GEMM reads | ≤ 1 s: the all-reduces' exposed time is 22 ms/block stage 2, 9 ms stage 1 (skipping them: 150 → 128, 40 → 31 ms), and in the power-bound clip hiding or shrinking transfers barely moves the step (row 30) | not built | exact (the int8 rows are already quantized) | open, not worth it | large refactor of the TP block; fewer bytes on the link save little energy |
| 29 | denoise all-reduce | int8 partials in the all-reduce (per-row scales) | ≤ 0.5 s, by the same bound as row 28 | not built | adds ~int8-activation-sized error at the residual | dropped | lossy and bounded small |
| 30 | denoise all-reduce | copy-engine all-reduce (P2P swaps, no SMs) behind the GEMMs | ~0.3 s measured | peer copies on the source card's stream: 12.9 GB/s each way at once, a 110 MiB swap 8.9 ms vs NCCL 10.8 (the first bench issued them on the destination's stream and serialized them). Built (swap via `cudaMemcpyPeerAsync` + add, NCCL for small tensors; stage-1 passes overlapped in 128-row-aligned quarters): bit-identical; block 150 → 145.5 ms (stage 2), 41 → 37 ms (stage 1); clip steps 2.102 → 2.096 s (stage 1), 8.03 → 7.97 s (stage 2) | bit-identical | dropped | the clip is power-bound (see above); diff kept in scratch `ce_allreduce.diff` |
| 31 | denoise attention | int8 attention kernel at ~1.7× its ceiling (27.5 vs ~16 ms/block) | ~1.5 s | not built | | not pursued | comfy_kitchen's kernel. In a stage at the power cap, a faster kernel doing the same MMA work at the same energy gains little; its K/V quantization repeats per query chunk, but that is ~0.3 ms per stage-2 block |
| 32 | denoise linears | SmoothQuant so `attn2.to_q` runs int8 | ~1 s | not built | estimated ≤ 0.022 rel. error vs the 16F path's own 3.3e-3 | not pursued | fails the accuracy rule (judged against the replaced path's error) before any build |
| 33 | denoise other | leftover ATen ops: the audio linears' per-call dequant (fp16 multiply + cast to fp32) | ~1 s | kernel time 40.4 → 39.1 ms/block (stage 1); cold stage-1 steps 2.1 → 2.0 s | bit-identical | adopted (b16f3c2) | the rest (attention-output transposes, query layout copies, ~0.2–0.5 ms each, ~3% of a stage-2 block) would need layout changes |
| 34 | denoise linears | 16F `attn2.to_q`: read the weight transposed (no transposed copy); caching the fp16 weight instead | ~0.25 s | no-transpose 1.72 → 1.47 ms at 3520 rows, 0 at 14080; a cached weight 0.3–0.5 ms/call more | bit-identical | no-transpose adopted (eba0aa3); cache dropped | the cache costs 0.8 GB VRAM per card for ~0.15 s |
| 35 | load | keep the int8 shards in pinned RAM between clips | ~4 s warm | | bit-identical | dropped | needs ~18 GB more pinned RAM next to Gemma's 24 GB |
| 36 | load | start the shard read at the sampler's start, before the build can run | ~2–3 s (estimated) | lost: 82.9 / 67.1 s vs 78.6 / 65.1; build 4.0 → 4.5–4.8 s | exact | dropped (skill/early_read.diff) | the read is not what bounds the build (host slicing is), and reading ahead competes with ComfyUI's model loads |
| 37 | VAE load | load the VAE in a thread during stage 1 (`VAELoaderP100`: IS_CHANGED records it, the TP node starts it after its build) | ~2 s cold | cold 77.9 → 75.8 s; VAE node 1.88 → 0 s | bit-identical (video framemd5) | adopted (7fa99c9) | started at the sampler's start it slowed the shard build (+0.6 s) |
| 38 | VAE decode | finish the last tile's blend on the card | 0.3–1.1 s normally; 8 s with a busy CPU | | | open | tail after the last tile was 0.3–0.4 s in b1, 8 s during the DKMS build |
| 39 | VAE attention | double-buffered swizzled shared memory, 2×2×4 warp tiles | ~7% of na3d ≈ 0.3 s | not built | identical math | not pursued | the decode also runs at the cap (~1030 MHz): same MMA work, little to gain |
| 40 | load | cold Gemma load: the tokenizer's 0.1 GiB view kept the 26 GB checkpoint mapped next to the 24.4 GiB weights; page-locking the copy then needed migration memory the fresh page cache did not give up | reliability (+ ~4 s when Gemma is still in page cache: clip loader 7.0 → 2.9 s) | before: 7 of 7 cold clips OOM with Gemma cached, 1 in 4 even with the file dropped first; after both fixes: all cold clips pass (b7, ne7, kc1) | exact | adopted (d97a65b, 739ae32) | the node copies the tokenizer's tensors and drops the file's page cache before pinning; trace: `pin_user_pages` → `migrate_longterm_unpinnable_folios` |
| 41 | denoise all-reduce | finer overlap chunks (attention query chunks / FFN row chunks), stage 1 overlapped | ~1 s | NCCL: stage 1 40 → 39–40 ms, stage 2 151 → 152–158 ms; NCCL kernels slow the compute they overlap | exact (128-row-aligned chunks) | dropped | with copy engines: stage 1 39 → 37 ms in the bench, nothing in the clip (row 30) |
| 42 | denoise all-reduce | NCCL settings: 1–2 channels, 128 threads, Simple protocol, 16 MiB buffers | | stage 2 150 → 151–154 ms (16 MiB buffers 213); `NCCL_P2P_USE_CUDA_MEMCPY=1` hung | exact | dropped | NCCL already uses 2 channels, P2P direct pointers |
| 43 | load | build: copy block i+1's shards (side stream) while block i requantizes | ~1.4 s (int8 time per card) | warm build 4.0–4.3 → 3.7–4.1 s | bit-identical | dropped (skill/pipe_build.diff) | 0.3 s: the host's slicing, not the requantization, bounds the build |
| 44 | load | keep the built int8 shards in host RAM between clips; later builds copy them back | ~3 s warm | restore 0.8 s page-locked / 1.5 s pageable vs build 4.1–4.4 s | bit-identical (9792 tensors) | dropped (skill/ram_shards.diff) | 17.6 GiB more RAM beside Gemma's 24.4 GiB copy: the clip OOMs at a 50 GB cap during decode. Worth it on a host with ~16 GB more RAM |
| 45 | load | shard build: Q8_0 → int8 requantization in one kernel (`t10_requant.so`) | ~1.4 s per card of GPU time | build alone 4.7–4.8 → 3.8–3.9 s; in the clip 4.0/4.0–4.3 → 4.0/4.0 s (now bound by the O_DIRECT read, 3.4–3.8 s) | bit-identical (9792 tensors) | adopted (4979b36) | |
| 46 | load | read the GGUF through the page cache (`LTX_TP_DIRECT=0`) so warm builds read RAM | ~2 s warm | reads 3.8 → 6.8–7.3 s; clip 80.1 / 69.1 s | exact | dropped | the 22 GB GGUF does not stay cached between clips (9.9 GiB left) |
| 47 | load (reliability) | cold load with a full host page cache: ComfyUI copies Gemma at ~10 GB/s, reclaim lags, host-wide OOM | — | 5 cold clips in a row OOM'd until the cache was dropped first | — | open | a fix belongs in the loader (copy in pieces, dropping file pages); the test script drops its cgroup's cache first |

## Ranked remainder (2026-12-25, after the last round)

Every row has been measured or ruled out. What is left:

1. **#47, cold-load reliability**: not speed, but the one open problem. ComfyUI's Gemma load needs ~45 GB nearly
   free for a moment; a wrapper around its loader that copies in pieces and drops each piece's file pages would
   cap the peak near 24 GB.
2. **#44, shards kept in RAM**: ~3 s per warm clip, exact and built (skill/ram_shards.diff), blocked only by host
   RAM next to Gemma's 24.4 GiB copy.
3. **The shard read** (3.4–3.8 s per clip from NVMe with O_DIRECT) is now the build's floor; only #44 removes it.
4. **#31 / #39 kernels** and the last ATen copies (#33): work at the power cap, where faster kernels give little.

Not worth it here: #28 sequence parallelism, #29 int8 all-reduce, #30 copy-engine all-reduce, #32 SmoothQuant
(accuracy), #36 early read, #41–43, #46.
