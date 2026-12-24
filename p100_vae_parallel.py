"""VAE decode spread over several GPUs at once, with the same output as the one-card decode.

VAEDecodeTiledMultiGPU (LTX-2.x and other tiled video VAEs): the same tiles in the same order as the stock
VAEDecodeTiled (VAE.decode_tiled -> decode_tiled_3d), each decoded by a copy of the VAE's model on one of `devices`
(one worker thread per card, taking the next tile as it frees up), and blended by ComfyUI's own
comfy.utils.tiled_scale_multidim, fed the decoded tiles in its order.  LTX-2.x's diffusion decoder seeds its noise
per call (torch.Generator seed 0 on the call's device), so on identical cards each tile, and so the blend, matches
the one-card decode bit for bit (tests/gpu_test_vae_tiled.py checks that).
Before decoding, LTXAVTensorParallel's shards are freed (p100_ltx_tp.release_all) and every model loaded on the
extra cards (the DiT, the text encoder) is unloaded so a tile fits; ComfyUI loads them again when the next clip
needs them.  A card that still lacks room is skipped, and a card that runs out of memory mid-decode hands its tile
back to the others.  Non-video latents and VAEs that tile themselves (handles_tiling) fall back to the stock path,
except MiniMax H3's (below).

VAEDecodeMultiGPU (MiniMax H3, MiniMaxH3VideoVAE, handles_tiling): its decode() walks the latent in temporal chunks
(5 latents + 2 overlap) and hands each to _adaptive_decode (spatial 256 px tiles, 4 per decoder call), then blends
the chunks in time.  The chunks are independent until that blend, so decode_h3_parallel decodes them on per-card
replicas of the decoder (the encoder is shared, not copied) and runs the stock decode() with _adaptive_decode
answered from those results, checking that each chunk it asks for is exactly the one decoded (torch.equal).
VAEDecodeTiledMultiGPU routes an H3 VAE here too.  A 124-frame 768x1344 clip is 37 latents = 7 chunks, so four
cards take two rounds: 2/7 of the one-card time is this split's floor.
tests/test_vae_h3_parallel_cpu.py checks the identity on a small random VAE at T = 2..37 and the OOM hand-back;
tests/gpu_test_vae_h3.py checks it on the real VAE.  Measured numbers: docs/results.md.

na_tile_budget (opt-in, 0 = leave it): LTX-2.5's decoder is a neighborhood-attention transformer, and below sm_80
comfy_kitchen runs na3d through its eager path, which tiles the queries and runs masked SDPA over each tile's whole
key region.  Its tile budget (NA_SCORE_BUDGET, 2^25 elements) makes the full-resolution 11x11x11 calls compute
9.8x the window's keys per query; 2^22 cuts that to 3.7x and a 384 px / 128-frame fp32 tile from 34.7 to 20.2 s on
a P100 (same output to fp32 rounding, 142 dB; same peak memory).  Smaller budgets get slower (Python per tile).

fused_blocks (opt-in, with p100_na3d): on Turing with an fp16 VAE, LTX-2.5's decoder blocks run through t10_vae.py:
norms, AdaLN modulate, q/k RMSNorm + RoPE and SiLU x up as fused kernels, q/k/v in one buffer the tensor-core na3d
reads and writes over.  A 384 px / 121-frame tile on a T10: 3.75 -> 2.6-2.9 s, same accuracy as the stock fp16 blocks
(77.6 dB from the fp32 decode, stock 77.2).  Each tile is still computed the same way on every card, so the
multi-GPU decode equals the one-card decode with the same option (tests/gpu_test_vae_tiled.py --fp16-fused).
int8_gemms (with fused_blocks): the blocks' qkv, gate+up and down linears on int8 tensor cores (t10_int8), their
inputs quantized per token by the fused kernels as they write them; ~0.3 s less per tile, 61.6 dB from the fp32
decode instead of 82 on a real tile (~0.2 of an 8-bit level RMS, below what the H.264 encode keeps).
"""
import collections
import contextlib
import copy
import importlib.util
import itertools
import logging
import os
import sys
import threading
import time
from concurrent.futures import Future, InvalidStateError

import torch

import comfy.model_management as mm
import comfy.utils

log = logging.getLogger("p100_vae_parallel")
STATS = {}   # last decode: devices used, tiles per device, seconds (read by the tests)


def _devices(spec):
    out = []
    for d in str(spec).split(","):
        d = d.strip()
        if d:
            dev = torch.device(d)
            if dev not in out:
                out.append(dev)
    return out


def _tile_inputs(samples, tile, overlap):
    """The tile slices tiled_scale_multidim will hand its function, in its order (its own position arithmetic)."""
    dims = len(tile)
    out = []
    for b in range(samples.shape[0]):
        s = samples[b:b + 1]
        if all(s.shape[d + 2] <= tile[d] for d in range(dims)):
            out.append(s)
            continue
        positions = [range(0, s.shape[d + 2] - overlap[d], tile[d] - overlap[d]) if s.shape[d + 2] > tile[d] else [0]
                     for d in range(dims)]
        for it in itertools.product(*positions):
            s_in = s
            for d in range(dims):
                pos = max(0, min(s.shape[d + 2] - overlap[d], it[d]))
                s_in = s_in.narrow(d + 2, pos, min(tile[d], s.shape[d + 2] - pos))
            out.append(s_in)
    return out


def _replica(model, dev, share=()):
    """A copy of `model` whose parameters and buffers live on `dev` (no intermediate copy on the source card).
    Submodules named in `share` are not copied: the replica points at the original's tensors (unused on `dev`)."""
    memo = {}
    for name in share:
        sub = getattr(model, name, None)
        if sub is not None:
            for t in list(sub.parameters()) + list(sub.buffers()):
                memo[id(t)] = t
    for p in model.parameters():
        if id(p) not in memo:
            memo[id(p)] = torch.nn.Parameter(p.detach().to(dev, copy=True), requires_grad=False)
    for b in model.buffers():
        if id(b) not in memo:
            memo[id(b)] = b.detach().to(dev, copy=True)
    return copy.deepcopy(model, memo)


def _copied_bytes(model, share=()):
    skip = set()
    for name in share:
        sub = getattr(model, name, None)
        if sub is not None:
            skip |= {id(t) for t in list(sub.parameters()) + list(sub.buffers())}
    return sum(t.numel() * t.element_size() for t in list(model.parameters()) + list(model.buffers())
               if id(t) not in skip)


def _extra_devices(vae, devices, need, model_bytes):
    """Free the extra cards for a replica each; returns the ones with room (the VAE's own card is not included)."""
    out = []
    for dev in devices:
        if dev == vae.device or dev.type != "cuda":
            continue
        mm.free_memory(1e30, dev, keep_loaded=[vae.patcher])
        mm.soft_empty_cache()
        free = mm.get_free_memory(dev)
        if free < need + model_bytes:
            log.warning("p100_vae_parallel: skipping %s, %.1f GiB free < %.1f GiB needed", dev, free / 2**30,
                        (need + model_bytes) / 2**30)
            continue
        out.append(dev)
    return out


class _Pool:
    """Worker per device; tile k's decoded output lands in futs[k]."""

    def __init__(self, tiles, fns):
        self.tiles, self.fns = tiles, fns
        self.todo = collections.deque(range(len(tiles)))
        self.futs = [Future() for _ in tiles]
        self.cv = threading.Condition()
        self.alive = len(fns)     # workers that have not dropped out on OOM
        self.inflight = 0         # tiles taken and not yet finished (one may still come back on OOM)
        self.done_by = collections.Counter()
        self.busy = collections.Counter()   # seconds each device spent on tiles (decode + copy to the output device)
        self.t0 = time.time()
        self.last = 0.0                     # when the last tile finished, from t0
        self.stop = False
        # grad / inference mode are thread-local: workers must run in the caller's (ComfyUI: inference_mode)
        self.modes = (torch.is_inference_mode_enabled(), torch.is_grad_enabled())
        self.threads = [threading.Thread(target=self._work, args=(dev, fn), daemon=True) for dev, fn in fns.items()]
        for t in self.threads:
            t.start()

    def _work(self, dev, fn):
        try:
            self._loop(dev, fn)
        except BaseException as e:  # noqa: BLE001 - a worker that dies must not leave the main thread waiting
            self._fail(e)

    def _take(self):
        """Next tile, or None when all are done.  An idle worker waits while others still hold tiles, so a tile
        handed back on OOM always finds a taker."""
        with self.cv:
            while not self.stop and not self.todo and self.inflight:
                self.cv.wait()
            if self.stop or not self.todo:
                return None
            self.inflight += 1
            return self.todo.popleft()

    def _loop(self, dev, fn):
        on_card = torch.cuda.device(dev) if dev.type == "cuda" else contextlib.nullcontext()
        with on_card, torch.inference_mode(self.modes[0]), torch.set_grad_enabled(self.modes[1]):
            while (k := self._take()) is not None:
                try:
                    t = time.time()
                    r = fn(self.tiles[k])
                    if dev.type == "cuda":
                        torch.cuda.synchronize(dev)
                    now = time.time()
                    self.busy[str(dev)] += now - t
                    self.last = max(self.last, now - self.t0)
                    self.futs[k].set_result(r)
                    self.done_by[str(dev)] += 1
                except torch.cuda.OutOfMemoryError as e:
                    log.warning("p100_vae_parallel: %s ran out of memory on tile %d; handing it to the other cards", dev, k)
                    with self.cv:
                        self.inflight -= 1
                        self.alive -= 1
                        self.todo.appendleft(k)
                        last = self.alive == 0
                        self.cv.notify_all()
                    if last:
                        self._fail(e)
                    return
                except BaseException as e:  # noqa: BLE001 - surfaced through the future in the main thread
                    self._fail(e)
                    return
                with self.cv:
                    self.inflight -= 1
                    self.cv.notify_all()

    def _fail(self, e):
        with self.cv:
            self.stop = True
            for f in self.futs:
                try:
                    f.set_exception(e)
                except InvalidStateError:   # already has its result
                    pass
            self.cv.notify_all()

    def close(self):
        with self.cv:
            self.stop = True
            self.cv.notify_all()
        for t in self.threads:
            t.join()


def decode_tiled_parallel(vae, samples, devices, tile_x, tile_y, overlap, tile_t, overlap_t):
    """VAE.decode_tiled for a 3-D (video) latent, tiles spread over `devices`.  Returns [B, T, H, W, C] like it."""
    vae.throw_exception_if_invalid()
    memory_used = vae.memory_used_decode(vae._tile_bounded_shape(samples.shape, tile_x, tile_y, tile_t), vae.vae_dtype)
    mm.load_models_gpu([vae.patcher], memory_required=memory_used, force_full_load=vae.disable_offload)
    model = vae.first_stage_model
    main = vae.device
    model_bytes = sum(t.numel() * t.element_size() for t in list(model.parameters()) + list(model.buffers()))

    fns, replicas = {}, []

    def make_fn(m, dev):
        return lambda a: m.decode(a.to(vae.vae_dtype).to(dev)).to(dtype=vae.vae_output_dtype()).to(vae.output_device)

    fns[main] = make_fn(model, main)
    for dev in _extra_devices(vae, devices, memory_used, model_bytes):
        m = _replica(model, dev)
        replicas.append(m)
        fns[dev] = make_fn(m, dev)

    tile = (max(2, tile_t), tile_x, tile_y)
    ov = (max(1, overlap_t), overlap, overlap)
    tiles = _tile_inputs(samples, tile, ov)
    t0 = time.time()
    used = [str(d) for d in fns]
    pool = _Pool(tiles, fns)
    calls = iter(range(len(tiles)))

    def fetch(s_in):
        k = next(calls)
        exp = tiles[k]
        if s_in.shape != exp.shape or s_in.storage_offset() != exp.storage_offset():
            raise RuntimeError("p100_vae_parallel: ComfyUI's tiler changed its tile order; use the stock VAEDecodeTiled")
        return pool.futs[k].result()

    try:
        with mm.cuda_device_context(main):
            out = comfy.utils.tiled_scale_multidim(samples, fetch, tile=tile, overlap=ov, upscale_amount=vae.upscale_ratio,
                                                   out_channels=vae.output_channels,
                                                   index_formulas=vae.upscale_index_formula,
                                                   output_device=vae.output_device)
    finally:
        pool.close()
        del replicas[:]
        fns.clear()
        mm.soft_empty_cache()
    STATS.clear()
    STATS.update(devices=used, tiles=len(tiles), per_device=dict(pool.done_by),
                 seconds=round(time.time() - t0, 1), busy={d: round(b, 1) for d, b in pool.busy.items()},
                 last_tile=round(pool.last, 1))
    log.info("p100_vae_parallel: %d tiles on %s in %.1f s (%s; cards busy %s s, last tile done at %.1f s)",
             len(tiles), ",".join(STATS["devices"]), STATS["seconds"], STATS["per_device"],
             "/".join(str(b) for b in STATS["busy"].values()), STATS["last_tile"])
    return vae.process_output(out).movedim(1, -1)


H3_SHARED = ("encoder", "quant_conv")   # encode-only parts of MiniMaxH3VideoVAE: replicas point at the originals


def _h3_like(model):
    return all(hasattr(model, a) for a in ("decode_temporal", "_adaptive_decode", "_decode_temporal_chunks",
                                           "decode_output_shape", "tokens_chunk_size", "token_overlap",
                                           "latents_mean", "latents_std"))


def _h3_chunk_inputs(model, z):
    """The clip_z tensors MiniMaxH3VideoVAE.decode(z) will hand _adaptive_decode, in its order (its own arithmetic:
    decode()'s denormalisation, decode_temporal()'s padding and chunk slices)."""
    z = z * model.latents_std.view(1, -1, 1, 1, 1).to(z) + model.latents_mean.view(1, -1, 1, 1, 1).to(z)
    pad_tokens, num_chunks = model._decode_temporal_chunks(z.shape[2])
    if pad_tokens > 0:
        z = torch.cat([z, z[:, :, -1:, :, :].repeat(1, 1, pad_tokens, 1, 1)], dim=2)
    cs, ov = model.tokens_chunk_size, model.token_overlap
    return [z[:, :, i * cs:i * cs + cs + ov, :, :] for i in range(num_chunks)]


def decode_h3_parallel(vae, samples, devices):
    """VAE.decode for a MiniMax H3 video latent [B, 24, T>1, H, W], its temporal chunks spread over `devices`.
    Returns [B, T, H, W, C] like VAE.decode."""
    vae.throw_exception_if_invalid()
    model = vae.first_stage_model
    main = vae.device
    memory_used = vae.memory_used_decode(samples.shape, vae.vae_dtype)   # the estimate is per temporal chunk
    mm.load_models_gpu([vae.patcher], memory_required=memory_used, force_full_load=vae.disable_offload)
    model_bytes = _copied_bytes(model, H3_SHARED)
    stock = type(model)._adaptive_decode

    fns, replicas = {main: lambda c: stock(model, c)}, []

    def make_fn(m, dev):
        return lambda c: stock(m, c.to(dev)).to(main)

    for dev in _extra_devices(vae, devices, memory_used, model_bytes):
        m = _replica(model, dev, H3_SHARED)   # before the hook below goes on the instance
        replicas.append(m)
        fns[dev] = make_fn(m, dev)

    out = torch.empty(model.decode_output_shape(samples.shape), device=vae.output_device, dtype=vae.vae_output_dtype())
    t0 = time.time()
    used = [str(d) for d in fns]
    pool = None
    try:
        with mm.cuda_device_context(main):
            for x in range(samples.shape[0]):   # one video at a time, as VAE.decode's batch loop does for H3
                z = samples[x:x + 1].to(device=main, dtype=vae.vae_dtype)
                chunks = _h3_chunk_inputs(model, z)
                pool = _Pool(chunks, fns)
                calls = iter(range(len(chunks)))

                def fetch(clip_z, frames=slice(None), chunks=chunks, pool=pool, calls=calls):
                    k = next(calls)
                    if frames != slice(None) or clip_z.shape != chunks[k].shape or not torch.equal(clip_z, chunks[k]):
                        raise RuntimeError("p100_vae_parallel: MiniMax H3's decode asked for a chunk other than the "
                                           "one decoded; use the stock VAEDecode")
                    return pool.futs[k].result()

                model._adaptive_decode = fetch
                try:
                    model.decode(z, output_buffer=out[x:x + 1])
                finally:
                    del model._adaptive_decode
                    pool.close()
                if next(calls, None) is not None:
                    raise RuntimeError("p100_vae_parallel: MiniMax H3's decode used fewer chunks than planned")
    finally:
        if "_adaptive_decode" in vars(model):
            del model._adaptive_decode
        if pool is not None:
            pool.close()
        del replicas[:]
        fns.clear()
        mm.soft_empty_cache()
    STATS.clear()
    STATS.update(devices=used, tiles=len(chunks), per_device=dict(pool.done_by), seconds=round(time.time() - t0, 1))
    log.info("p100_vae_parallel: MiniMax H3, %d temporal chunks on %s in %.1f s (%s)", len(chunks),
             ",".join(used), STATS["seconds"], STATS["per_device"])
    vae.process_output(out)
    return out.to(vae.output_device).movedim(1, -1)


def _h3_parallel_ok(vae, latent, devs):
    return _h3_like(vae.first_stage_model) and latent.ndim == 5 and latent.shape[2] > 1 and len(devs) >= 2


class VAEDecodeMultiGPU:
    """VAEDecode with a MiniMax H3 video decoded on several GPUs at once; anything else decodes as the stock node."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"samples": ("LATENT",), "vae": ("VAE",),
                             "devices": ("STRING", {"default": "cuda:0,cuda:1,cuda:2,cuda:3"})}}

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "decode"
    CATEGORY = "latent"
    DESCRIPTION = "VAEDecode; a MiniMax H3 video's temporal chunks are decoded on several GPUs (same chunks, same blend)."

    def decode(self, vae, samples, devices):
        tp = sys.modules.get("p100_ltx_tp")
        if tp is not None:
            tp.release_all()
        latent = samples["samples"]
        if latent.is_nested:
            latent = latent.unbind()[0]
        devs = _devices(devices)
        images = decode_h3_parallel(vae, latent, devs) if _h3_parallel_ok(vae, latent, devs) else vae.decode(latent)
        if len(images.shape) == 5:   # the stock node's reshape (nodes.py VAEDecode.decode)
            images = images.reshape(-1, images.shape[-3], images.shape[-2], images.shape[-1])
        return (images,)


@contextlib.contextmanager
def _na_budget(log2):
    """Set comfy_kitchen's eager na3d tile budget to 2**log2 for the call (0: leave it)."""
    try:
        from comfy_kitchen.backends.eager import na
    except ImportError:
        na = None
    if not log2 or na is None:
        yield
        return
    old, na.NA_SCORE_BUDGET = na.NA_SCORE_BUDGET, 2 ** log2
    try:
        yield
    finally:
        na.NA_SCORE_BUDGET = old


def t10_fused(enable, int8=False):
    """t10_vae.fused(int8=int8) (loaded on first use), or a no-op."""
    if not enable:
        return contextlib.nullcontext()
    mod = sys.modules.get("t10_vae")
    if mod is None:
        spec = importlib.util.spec_from_file_location("t10_vae", os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                                              "t10_vae.py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        sys.modules["t10_vae"] = mod
    return mod.fused(int8=int8)


class VAEDecodeTiledMultiGPU:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "samples": ("LATENT",), "vae": ("VAE",),
            "tile_size": ("INT", {"default": 384, "min": 64, "max": 4096, "step": 32}),
            "overlap": ("INT", {"default": 64, "min": 0, "max": 4096, "step": 32}),
            "temporal_size": ("INT", {"default": 128, "min": 8, "max": 4096, "step": 4}),
            "temporal_overlap": ("INT", {"default": 16, "min": 4, "max": 4096, "step": 4}),
            "devices": ("STRING", {"default": "cuda:0,cuda:1,cuda:2,cuda:3"}),
        }, "optional": {
            "na_tile_budget": ("INT", {"default": 0, "min": 0, "max": 30, "tooltip":
                "log2 of comfy_kitchen's eager na3d tile budget (0 = leave it; 22 = 1.7x faster LTX-2.5 decode on Pascal)"}),
            "p100_na3d": ("BOOLEAN", {"default": False, "tooltip":
                "LTX-2.5: run the decoder's fp32 neighborhood attention through kernels/p100_na3d.cubin on sm < 80"}),
            "tile_size_w": ("INT", {"default": 0, "min": 0, "max": 4096, "step": 32, "tooltip":
                "tile width in pixels (0: tile_size); tile_size is then the height.  Lets one tile per card cover the "
                "frame evenly (704x1280 on 2 cards with fused_blocks: tile_size 672, tile_size_w 704)"}),
            "fused_blocks": ("BOOLEAN", {"default": False, "tooltip":
                "LTX-2.5, fp16 VAE on Turing, with p100_na3d: the decoder blocks' norms, RoPE and SiLU as fused "
                "kernels (kernels/t10_vae.so), ~1.4x faster tiles, same accuracy as stock fp16"}),
            "int8_gemms": ("BOOLEAN", {"default": False, "tooltip":
                "with fused_blocks: the decoder blocks' qkv / gate+up / down linears on int8 tensor cores "
                "(kernels/t10_int8), ~10% faster tiles; 61.6 dB from the fp32 decode instead of 82"}),
        }}

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "decode"
    CATEGORY = "latent"
    DESCRIPTION = "VAEDecodeTiled with the tiles decoded on several GPUs at once (same tiles, same blend)."

    def decode(self, vae, samples, tile_size, overlap, temporal_size, temporal_overlap, devices, na_tile_budget=0,
               p100_na3d=False, fused_blocks=False, tile_size_w=0, int8_gemms=False):
        _na = sys.modules.get("p100_na3d")
        with _na_budget(na_tile_budget), (_na.use_p100_na3d(p100_na3d) if _na is not None else contextlib.nullcontext()), \
                t10_fused(fused_blocks and p100_na3d, int8_gemms):
            return self._decode(vae, samples, tile_size, overlap, temporal_size, temporal_overlap, devices,
                                tile_size_w or tile_size)

    def _decode(self, vae, samples, tile_size, overlap, temporal_size, temporal_overlap, devices, tile_w):
        tp = sys.modules.get("p100_ltx_tp")   # LTXAVTensorParallel(release="at_decode") leaves its shards for us to free
        if tp is not None:
            tp.release_all()
        # the stock node's argument handling, verbatim (nodes.py VAEDecodeTiled.decode)
        if min(tile_size, tile_w) < overlap * 4:
            overlap = min(tile_size, tile_w) // 4
        if temporal_size < temporal_overlap * 2:
            temporal_overlap = temporal_overlap // 2
        tc = vae.temporal_compression_decode()
        latent = samples["samples"]
        if latent.is_nested:
            latent = latent.unbind()[0]
        c = vae.spacial_compression_decode()
        devs = _devices(devices)
        if _h3_parallel_ok(vae, latent, devs):   # tiles itself (tile sizes are ignored, as by its decode_tiled)
            images = decode_h3_parallel(vae, latent, devs)
        elif tc is None or vae.handles_tiling or latent.ndim != 5 or len(devs) < 2:
            ts = max(2, temporal_size // tc) if tc is not None else None
            to = max(1, min(ts // 2, temporal_overlap // tc)) if tc is not None else None
            images = vae.decode_tiled(latent, tile_x=tile_size // c, tile_y=tile_w // c, overlap=overlap // c,
                                      tile_t=ts, overlap_t=to)
        else:
            ts = max(2, temporal_size // tc)
            to = max(1, min(ts // 2, temporal_overlap // tc))
            images = decode_tiled_parallel(vae, latent, devs, tile_size // c, tile_w // c, overlap // c, ts, to)
        if len(images.shape) == 5:
            images = images.reshape(-1, images.shape[-3], images.shape[-2], images.shape[-1])
        return (images,)


NODE_CLASS_MAPPINGS = {"VAEDecodeTiledMultiGPU": VAEDecodeTiledMultiGPU, "VAEDecodeMultiGPU": VAEDecodeMultiGPU}
NODE_DISPLAY_NAME_MAPPINGS = {"VAEDecodeTiledMultiGPU": "VAE Decode (Tiled, multi-GPU)",
                              "VAEDecodeMultiGPU": "VAE Decode (multi-GPU)"}
