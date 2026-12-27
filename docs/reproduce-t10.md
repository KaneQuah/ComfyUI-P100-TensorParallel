# Reproducing the two-card LTX-2.5 timings

How to run the text-to-video graph behind the T10 numbers and compare your timings with ours, stage by stage.

- **Graph:** [examples/ltx25_t2v_2xt10_api.json](../examples/ltx25_t2v_2xt10_api.json): 5 s, 704×1280, 121 frames with audio, 8 + 3 steps.
- **Our result:** 2× Tesla T10 capped at 100 W: **72.4–76.7 s cold, 60.1–64.1 s warm**, busy SM clock ~1150–1250 MHz. The fastest pair (72.4 / 60.1 s, busy clock 1227 / 1194 MHz) came from a clean clone following this page, with cool cards (35 °C at the start) and a quiet host.
- **Where the numbers come from:** [results.md](results.md) ("Two Tesla T10s", "Second pass") and the stage table in [lever-ledger-t10.md](lever-ledger-t10.md).

## 1. Software we used

- ComfyUI `0df64eb`, [ComfyUI-GGUF](https://github.com/city96/ComfyUI-GGUF) `6ea2651`, [ComfyUI-MultiGPU](https://github.com/pollockjj/ComfyUI-MultiGPU) `37a73fe`
- torch 2.14.0+cu126 (bundled NCCL 2.29.3), Python 3.12, comfy-kitchen 0.2.37
- NVIDIA driver 580, CUDA 12.x `nvcc`, CUTLASS headers for the int8 library (a CUTLASS checkout, or the copy FlashInfer ships)

## 2. Install

```bash
cd ComfyUI/custom_nodes
git clone -b t10 https://github.com/KaneQuah/ComfyUI-P100-TensorParallel
pip install -r ComfyUI-P100-TensorParallel/requirements.txt
NVCC=/path/to/cuda-12/bin/nvcc ComfyUI-P100-TensorParallel/kernels/build.sh
CUTLASS_DIR=/path/to/cutlass ComfyUI-P100-TensorParallel/kernels/t10_int8/build.sh
```

`t10_int8/build.sh` uses `/usr/local/cuda-12.9/bin/nvcc` unless `NVCC` is set.

## 3. Models

From [Lightricks/LTX-2.5](https://huggingface.co/Lightricks/LTX-2.5) (gated: accept the licence first), into the matching `ComfyUI/models/` folders:

- `text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors`
- `vae/ltx-2.5-video-vae-bf16.safetensors`
- `vae/ltx-2.5-audio-vae-bf16.safetensors`
- `latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors`

From [Abiray/LTX-2.5-Distilled-GGUF](https://huggingface.co/Abiray/LTX-2.5-Distilled-GGUF): `LTX-2.5-Distilled-Q8_0.gguf` into `models/diffusion_models/`.

## 4. Check peer-to-peer first

Some PCIe switch and IOMMU setups corrupt peer-to-peer copies without an error, and the clip comes out black.

```bash
python ComfyUI/custom_nodes/ComfyUI-P100-TensorParallel/bench/bench_comm.py
```

## 5. Time a cold and a warm clip

Keep the machine quiet: no other GPU work and no heavy disk reads (downloads, another model server). Then:

```bash
cd ComfyUI/custom_nodes/ComfyUI-P100-TensorParallel
python bench/clip_bench.py --comfyui /path/to/ComfyUI --evict /path/to/ComfyUI/models/text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors
```

`clip_bench.py`:

1. writes a host check (load, free memory, IO pressure, GPUs, power limits, driver, versions);
2. drops the text encoder from the page cache, so the cold clip reads it from disk as after a reboot;
3. starts a fresh ComfyUI with the flags we measured with (`--bf16-unet --fp16-text-enc --fp16-vae --disable-dynamic-vram --cache-lru 100`) and timing hooks on (`P100TP_TIMERS=1`, [bench/comfy_timers.py](../bench/comfy_timers.py));
4. logs every card's clock, power and utilization every 500 ms;
5. queues the graph twice: cold, then warm in the same server, with " Take 2." appended to the prompt and seeds +100, so the encode and sampling run again;
6. stops ComfyUI and prints each clip's stages with each card's busy clock.

Everything lands in one folder (`clip-bench-<date>/`): `summary.txt`, `comfy.log`, `clocks.csv`. To redo the breakdown from those files, run `python bench/clip_breakdown.py comfy.log clocks.csv`. With your own ComfyUI already running, `--url http://127.0.0.1:8188` attaches to it instead. Start it with `P100TP_TIMERS=1` and pass its console log with `--log` to get the stage view.

**If the host runs out of memory on the cold clip:** the text encoder's load needs about 45 GB of RAM free for a moment. With the page cache full, reclaim may not keep up. Drop the page cache before starting (`sudo sh -c 'sync; echo 1 > /proc/sys/vm/drop_caches'`).

## 6. What to compare

One of our runs, stage by stage (the 75.3 s cold clip; busy SM clock ~1150–1250 MHz per card in the GPU stages):

| stage | cold | warm |
|---|---|---|
| text encoder load + page-lock (`clip`, `tes`) | 7.2 + 2.9 s | from RAM, ~1.1 s |
| two prompt encodes | ~2.5 s | ~1.5 s |
| stage 1, 8 steps (`s1`), shard read and build included | 23.6 s | 22.5 s |
| latent upscaler | 0.6 s | 0.5 s |
| stage 2, 3 steps (`s2`) | 24.2 s | 25.5 s |
| audio decode | 0.6 s | 0.5 s |
| video decode, 8 tiles over 2 cards (`dec`) | 11.1 s | 12.0 s |
| mp4 save | 1.2 s | 1.1 s |
| **whole clip** | **72.4–76.7 s** | **60.1–64.1 s** |

Both sampling stages and the decode run at the 100 W cap, so their time follows the card's clock: a card with a higher limit or better cooling should be faster there. Loads and the save depend on the disk and the CPU.

## 7. Send back

Open an issue with the "Timing report" template, or post:

- your GPUs, how many, and their power limit;
- `summary.txt` from the run folder;
- anything odd: errors, black or garbled frames, an out-of-memory.
