# How the split works

Everything runs in one ComfyUI process. ComfyUI's model stays on `cuda:0`, and the nodes replace each transformer
block through the `("dit", "double_block", i)` patch hook that both models expose. Inside a replaced block, Python
issues each card's work under that card's device context. The cards exchange partial sums with
`torch.cuda.nccl.all_reduce` on a list of per-card tensors: NCCL's single-process mode, with no `torch.distributed`.

## The block split (Megatron-style)

A linear layer `y = x Wᵀ` can be split two ways:

- **Column split:** each card holds a slice of W's rows (output features) and computes its slice of y. No
  communication is needed.
- **Row split:** each card holds a slice of W's columns (input features). It sees only the matching slice of x and
  produces a full-size partial y. The partials are summed with one all-reduce.

A column-split layer followed by a row-split layer needs exactly one all-reduce. Attention heads are independent, so
splitting q/k/v by heads (column) and the output projection by the same heads (row) keeps attention entirely local.

### MiniMax H3 (50 blocks, hidden 5376, 56 heads × 128, FFN 14336, swiglu)

| Layer | Split | Per card (4 cards) |
|---|---|---|
| `qkv_proj` | column, by heads | q/k/v of 14 heads |
| attention | local | 14 heads |
| `out_proj` | row, same heads | partial [S, 5376] → **all-reduce** |
| `fc1` (gate and up) | column: gate rows *and* the matching up rows | 2 × 3584 rows, so the swiglu stays local |
| `fc2` | row | partial → **all-reduce** |
| norms, adaLN, gated residual adds | replicated, fp32 | |

That is two all-reduces per block. The residual stream lives on every card between blocks, and card 0's copy is what
the rest of the model sees.

### LTX-2.x audio-video (48 blocks; video 4096 / 32 heads, audio 2048 / 32 heads)

Each block has six attentions: video self, video→text, audio self, audio→text, audio→video and video→audio. It also
has a video FFN and an audio FFN.

| Layer | Split |
|---|---|
| `to_q`, `to_k`, `to_v`, `to_gate_logits` | column, by heads (8 of 32 per card) |
| attention, incl. rope | local; the rope table is sliced to the card's heads |
| `to_out` | row → **all-reduce** (fp16 partials, see below) |
| FFN `proj` / `net.2` | column / row → **all-reduce** |
| adaLN, norms, gates, residual adds | replicated, fp32 |

LTX normalizes q and k with an RMS norm over *all* heads, before splitting them into heads. Each card computes the
sum of squares over its own heads, and those `[tokens, 1]` sums are all-reduced before the norm is applied. That adds
one small all-reduce per attention.

Calls the split does not handle fall back to ComfyUI's own block for that call: STG, guide attention masks,
training, or a non-fp32 stream.

## Weights: quarter shards straight from the file

Neither model's weights fit on a 16 GB card in a usable format: LTX-2.5's Q8_0 GGUF is 23.6 GB and H3's fp8 DiT
~21 GB. The shards are therefore read from the checkpoint file itself, and each card gets only its slice:

- **LTX: GGUF Q8_0.**
  - A row slice is a contiguous byte range of the memory-mapped tensor.
  - A column slice takes whole 32-weight blocks: each block is 34 bytes, an fp16 scale plus 32 int8s. The split
    points must therefore fall on 32-column boundaries, and the node checks this.
  - Each card dequantizes its slice per use, exactly as ComfyUI-GGUF does: the fp16 product of the scale and the
    int8s.
  - ~4.6 GiB per card.
- **H3: fp8 e4m3 with a per-tensor scale.**
  - Slices come through `safetensors`' `get_slice`.
  - A LoRA is kept as low-rank factors sliced the same way: the up rows for column-split layers, the down columns for
    row-split layers.
  - Per use, each card computes `W = fp8·scale + Σ coef·(up @ down)` in fp32, the same math as ComfyUI's low-VRAM
    LoRA path.
  - ~5.2 GiB per card.

Shards are built at the first block of a sampling run, with one thread per card, after the other models on those
cards are unloaded. They are freed after sampling, or by the multi-GPU decode.

**`skip_blocks`.** The loader would still load its own copy of the DiT and move every block to the compute card and
back (DisTorch patches each module on the compute device), although the split never uses those blocks. With
`skip_blocks`, the node hands the sampler a `ModelPatcher` clone over a shallow copy of the model:

- The `blocks` / `transformer_blocks` are empty modules there.
- Only the modules on the path to the blocks are copied; every other parameter is the same tensor object.
- Block patches are dropped from the clone, because the TP node has already taken them from the original.

The loader then handles ~3 GiB instead of ~21. A stub block raises if anything calls it.

## Numerics on Pascal

Pascal (sm_60) has no bf16 and no flash attention. torch also only uses cuBLAS `CUBLAS_COMPUTE_16F` on compute
capability ≥ 7, so on a P100 every fp16 matmul runs `COMPUTE_32F`, at or below the fp32 rate. The nodes call
`cublasGemmStridedBatchedEx` directly, through ctypes on torch's own handle and stream, to reach the 2:1 fp16 rate.

- **Residual stream: fp32.** H3's stream reaches 7e6 by the last block, past fp16's 65504. A whole-model fp16 H3
  therefore decodes black.
- **Linears in 16F:** H3's qkv and fc1, and LTX's linears with ≥ 256 rows.
  - The output projections (`out_proj`, `fc2`) stay fp32 in H3, because their outputs reach 6e5.
  - A non-finite 16F result is recomputed in fp32, so an overflow cannot leak NaN.
- **Attention as GEMMs.**
  - QKᵀ is a 16F GEMM, with q scaled by 1/√d *before* the fp16 cast. Unscaled, late-block q·k reaches 9e4.
  - The softmax runs in fp32 inside.
  - PV is 16F over 512-key chunks, whose partials are summed in fp32. One 16F accumulation over 38k keys would
    swamp: each term is ~1/38k of the running sum, below fp16's half-ulp.
  - The work runs in passes of query rows × heads. Under TP the four cards' passes are interleaved round-robin from
    one Python thread, so all cards stay busy.
- **Row softmax.** `torch.softmax` sends fp16 rows of ≥ 24512 keys to a three-pass global-memory kernel.
  `kernels/p100_softmax_rows.cu` keeps the row on chip (registers plus 27 KB of shared memory) and repeats torch's
  arithmetic in torch's order, so the output is bit-identical.
  - It also takes rows of 16384–24511 keys (LTX stage 2 on two cards: 22000), which torch runs in its
    shared-memory kernel: 1.3× faster there, same error against an fp32 softmax, but not bit-identical to torch.
  - Same element-to-thread map, per-thread fp32 sums, warp/block reduction tree and `expf`.
  - `x/sum` is computed with a correctly rounded reciprocal plus Markstein's correction.
- **Reduce in fp16 (LTX).** The partials of 16F linears are all-reduced in fp16: one card's GEMM already accumulates
  the whole K in fp16, and this halves the traffic. H3's partials come from fp32 linears and are reduced in fp32.

The split changes summation order, so outputs match one card to rounding, not bit for bit. On LTX the TP blocks are
*closer* to an all-fp32 block than the one-card 16F path. Each card accumulates only K/4 in fp16 on the row-split
linears, so the fp16 accumulation chains are shorter.

## Multi-GPU VAE decode, bit-identical

- **Tiled VAEs (LTX).**
  - The node computes the same tiles, in the same order, as ComfyUI's `VAEDecodeTiled`.
  - Each tile is decoded on a replica of the decoder on one of the cards, and a worker per card takes the next free
    tile.
  - The results go to ComfyUI's own `tiled_scale_multidim`, in its order, which blends them.
  - LTX's decoder seeds its noise per call on the call's device, so identical cards give identical tiles.
- **MiniMax H3.**
  - H3's VAE decodes in temporal chunks (5 latents + 2 overlap) and then blends them in time.
  - The node decodes the chunks on per-card replicas; the encoder is shared, not copied.
  - It then runs the stock `decode()` with its chunk function answered from those results. Each request is checked
    with `torch.equal` against the chunk that was decoded.

A card without room is skipped. A card that runs out of memory mid-decode hands its tile back to the others.
