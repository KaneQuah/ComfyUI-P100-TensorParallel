# To test: batching on 2 cards

Not run yet. Baseline is the 2026-12-12 LTX-2.5 run on 2× P100 (x16 + x4): 61 clips, 704×1280, 193/241 frames,
B=1, `ff_chunk_tokens=8192`. Per-clip means and run totals are below; the full rows are in that run's `timings.csv`
(`~/ai-stack/comfyui/output/jwa2027_ltx/`).

| Stage | Mean per clip | Run total | Share |
|---|---|---|---|
| text encode (incl. moving Gemma 12B bf16 back onto the cards) | 24.7 s | 0.42 h | 4% |
| stage 1, 8 steps | 147.5 s | 2.50 h | 23% |
| stage 2, 3 steps | 228.6 s | 3.87 h | 36% |
| video decode (fp32, 384 px / 128 frames) | 221.6 s | 3.76 h | 35% |
| upscale + audio decode + save | 11.3 s | 0.19 h | 2% |
| **total** | **634 s** | **10.75 h** | |

- Shards were rebuilt 64 times at 10.7 s each (included in stage 1).
- Every model was loaded once per clip (~65 times each). Nothing was unloaded to disk.
- Encoding alone took 8.5 s on the first clip. Later clips took 16–35 s, so most of each later encode was the
  move back onto the cards.

## 1. Encode all prompts first, in one batched pass

**Idea:** load Gemma once and encode all 63 prompts in batches. Save the conditionings, then render every clip
without touching the text encoder.

- [ ] A save/load-conditioning node pair. Stock ComfyUI has none; it could be a small custom node, or a script
      that runs `CLIPTextEncode` and saves the result with `torch.save`. The negative prompt is shared, so it is
      encoded once.
- [ ] Batch the prompts through Gemma (pad to the same length) instead of one per call. Measure seconds per
      prompt at batch 1, 4, 8 and 16.
- [ ] Check that a batched conditioning matches the batch-1 one (max|diff| / max|ref|, and a clip rendered from it
      against the same clip from the B=1 run: PSNR, or byte-identical).
- [ ] Render 2 clips from the saved conditionings and compare their per-stage times with the baseline above.
- [ ] Check that the sampler graph no longer loads Gemma at all (watch for `Requested to load LTXAVTEModel_` in the log).

**Expected:** ~16–27 s saved per clip, so ~20–30 min over 63 clips (3–4%). The saving should be larger for H3: its
Qwen3-VL 32B text encoder (15.7 GB) shares the 2 cards with 10.5 GiB per card of DiT shards.

## 2. Two clips at once (B=2) in stage 1

**Idea:** two clips of the same length share each step's fixed costs. These are per-block launches, the
all-reduce latency and the per-use dequant of the Q8_0 shard, which matter at 5500–6820 tokens.

- [ ] `p100_ltx_tp.py`: the 16F attention fast path requires `q.shape[0] == 1` and falls back to stock attention
      otherwise. Make it loop over the batch: one `_attn_chunks` generator per item, writing into
      `o[b]` with shape `[B, S, H, D]`, and use `o.view(b, s, hl * dh)`. Extend `tests/test_ltx_tp_cpu.py` to B=2,
      including masks.
- [ ] Batched conditioning with different prompts per item. ComfyUI repeats one conditioning across the batch, so
      this needs a node that concatenates two encodings along the batch dimension (same padded length).
- [ ] Noise: `RandomNoise` with B=2 draws `[2, ...]` from one seed. Item 0 matches the B=1 noise and item 1 does
      not. Decide whether the second clip may differ from a B=1 render.
- [ ] Measure stage-1 seconds per clip at B=1 and B=2 (193 and 241 frames) and peak VRAM per card.
- [ ] Check that item 0 of a B=2 run matches the same clip at B=1 (PSNR / max diff of the stage-1 latent).

**Expected:** maybe 10–20% off stage 1, so 15–30 min over the run, if it fits in memory.

## 3. Two clips at once (B=2) in stage 2

- [ ] Same changes as test 2, at 22000/27280 tokens.
- [ ] Peak VRAM. B=1 at 241 frames already needed `ff_chunk_tokens=8192`, and `cuda:0` peaked at ~15.4 GB. Try
      `ff_chunk_tokens=4096` and see whether B=2 fits at all.
- [ ] Seconds per clip at B=1 and B=2.

**Expected:** about nothing. Both cards sat at 100% at B=1, so the compute just doubles. This is worth running only
to confirm that, and only if test 2 shows a gain.

## 4. Keep shards across clips

- [ ] With test 1 in place, nothing else needs the cards between clips except the VAE decode. Keep the shards
      (`release="after_sampling"` → a mode that keeps them) and run the decode on whatever memory is left, or on
      one card. Compare the 10.7 s rebuild per clip with any decode slowdown.

## 5. H3 (`JWA_2027_AMath_BrainRot_Prompts_H3_v2.json`, 63 clips, 192/243 frames)

- [ ] Run test 1 first. Loading costs a larger share of H3 (32B text encoder, fp8 shards, 768×1344, 4 steps).
- [ ] B=2 only if the H3 attention/MLP chunking leaves room. `p100_h3_tp._attn_chunks` is also batch-1.

## Done means

For each test: seconds per clip against the baseline, peak VRAM per card, and an output check against B=1. Then a
row in [results.md](results.md) under "Two cards", either kept or moved to "Tried and dropped".
