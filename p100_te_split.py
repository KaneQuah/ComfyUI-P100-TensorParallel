"""Text encoder layer split: each transformer layer of a text encoder runs on the card that holds its weights.

DisTorch2 (ComfyUI-MultiGPU) stores a large text encoder across cards but runs all of it on one compute card:
ComfyUI casts a layer's weights to the device of its input, so every encode copies the layers stored on the other
card (and in RAM) over PCIe, ~13 GB per prompt for LTX-2.5's Gemma 4 12B on two T10s.  With ComfyUI's fp32
activations those copies hide behind the compute; with compute="fp16" (below) they would set the encode time.  This
node moves the activations instead.  Before each layer, its inputs go to the card holding most of that layer's
weight bytes.  Its outputs come back to the card they came from, because the layer
loops keep every layer's output and concatenate them.  At 1024 tokens that is ~15 MB per layer.  Layers kept in RAM
still stream to the input's card, as before.  The hooks look the placement up on every call, so they follow the
weights when ComfyUI moves the model.

compute="fp16": ComfyUI runs every text encoder with fp32 activations (sd1_clip passes dtype=float32), so its linears
cast their 16-bit weights up and run fp32 GEMMs, without tensor cores.  With this option the encoder's linears (the
layers', and LTX's projection of all 49 Gemma layer outputs, 2.4 TFLOP per prompt) take their input in fp16 and
return fp32 (fp32 accumulation, torch.mm's out_dtype).  A row whose values exceed what fp16
holds is scaled into range first, and the output is scaled back.  The rest of the layer (norms, attention,
residuals) stays fp32.  On a T10, Gemma's MLP GEMMs run 5-7x faster this way, with 2e-4 relative error per GEMM.

keep_ram_copy: ComfyUI loads a text encoder into RAM, moves it to the cards to encode, and moves it back to RAM
(a fresh copy) as soon as the sampler needs the cards: ~7 s for Gemma's 24 GB, with the cards idle.  This keeps the
RAM tensors the encoder was loaded with, and a move back to RAM points each weight at its RAM tensor again instead of
copying it.  Peak RAM is the same: the encoder sits in RAM during sampling either way; it now also stays there
while it encodes.  The kept tensors are page-locked (within ComfyUI's pinned-memory budget), and a move to the cards
copies each module straight to the card DisTorch2 assigned it, asynchronously: DisTorch2 itself loads every module
onto the compute card and then moves half of them on to the other card, from pageable memory (3.4 s for Gemma on two
T10s, every clip; ~1 s this way).

trim_padding (LTX-2 / LTX-2.5 only): ComfyUI's LTX tokenizer left-pads every prompt to 1024 tokens.  Gemma masks the
padding out of attention, its RoPE depends only on relative positions, and the LTX encoder keeps only the prompt's own
tokens of the output; so encoding without the padding gives the same conditioning (to rounding), at the cost of the
prompt's tokens instead of 1024.
"""
import functools
import gc
import os
import logging
import weakref

import torch

import comfy.ops

log = logging.getLogger(__name__)


def _move(v, dev):
    if isinstance(v, torch.Tensor):
        return v if v.device == dev else v.to(dev)
    if isinstance(v, (tuple, list)):
        return type(v)(_move(x, dev) for x in v)
    if isinstance(v, dict):
        return {k: _move(x, dev) for k, x in v.items()}
    return v


def _first_device(args, kwargs):
    for v in (*args, *kwargs.values()):
        if isinstance(v, torch.Tensor):
            return v.device
    return None


def _weight_device(layer):
    """the CUDA device holding most of the layer's parameter bytes, or None (all in RAM)"""
    by = {}
    for p in layer.parameters():
        if p.device.type == "cuda":
            by[p.device] = by.get(p.device, 0) + p.numel() * p.element_size()
    return max(by, key=by.get) if by else None


def _pre(mod, args, kwargs):
    home, dev = _first_device(args, kwargs), _weight_device(mod)
    if home is None or dev is None or dev == home:
        mod._te_split_home = None
        return None
    mod._te_split_home = home
    return _move(args, dev), _move(kwargs, dev)


def _post(mod, args, kwargs, out):
    home = mod._te_split_home
    if home is None:
        return None
    mod._te_split_home = None
    return _move(out, home)


_FP16_MAX_ROW = 32768.0   # rows with larger values are scaled down before the fp16 cast


def _linear16(mod, orig, x, *args, **kwargs):
    """mod's forward with fp16 inputs and fp32 output for an fp32 activation (else orig).  An input in RAM goes to
    the card holding the weight and the output comes back: on cards without bf16, LTX-2.5 leaves the Gemma output in
    RAM for its projection, and ComfyUI would copy the projection's 2.3 GB of weights to RAM on every prompt to run it
    on the CPU."""
    home = x.device
    dev = mod.weight.device if home.type == "cpu" and mod.weight.device.type == "cuda" else home
    if not (mod._te_split_c16 and x.dtype == torch.float32 and dev.type == "cuda" and not args and not kwargs
            and mod.weight.dtype in (torch.float16, torch.bfloat16)):
        return orig(x, *args, **kwargs)
    x = x.to(dev)
    with comfy.ops.CastBiasWeightContext(mod, x, dtype=torch.float16, bias_dtype=torch.float32,
                                         offloadable=True) as (w, b):
        x2 = x.reshape(-1, x.shape[-1])
        s = (x2.abs().amax(-1, keepdim=True) / _FP16_MAX_ROW).clamp_(min=1.0)
        y = torch.ops.aten.mm.dtype((x2 / s).half(), w.t(), torch.float32).mul_(s)
        if b is not None:
            y += b
    return y.view(*x.shape[:-1], y.shape[-1]).to(home)


def _assigned(mod):
    """The device DisTorch2 assigned mod to in the load it is running (None if unknown, or if the module has weight
    patches, which DisTorch applies on the compute card before moving the module on)."""
    where = getattr(mod, "_te_split_where", None)
    p = where[0]() if where else None
    if p is None:
        return None
    name = where[1]
    if any(k.startswith(name + ".") for k in getattr(p, "patches", {})):
        return None
    d = (getattr(p, "_distorch_cached_assignments", None) or {}).get("block_assignments", {}).get(name)
    return torch.device(str(d)) if d is not None else None


def _apply_keep(mod, orig, fn, recurse=True):
    """mod._apply with moves served from mod's kept RAM tensors (see keep_ram_copy).  A move to RAM points each
    tensor at its RAM copy.  A move from RAM to a card copies each RAM tensor (pinned: asynchronously) straight to the
    device DisTorch2 assigned the module, which loads every module onto the compute card first and then moves those
    assigned elsewhere on: one copy instead of two, and both cards fill at once."""
    ram = mod._te_split_ram
    own = [(k, t) for k, t in (*mod._parameters.items(), *mod._buffers.items()) if t is not None]
    if ram and own:
        t0 = own[0][1]
        to = fn(torch.empty(0, dtype=t0.dtype))   # where this move sends tensors: a CPU probe tells
        if t0.device.type != "cpu" and to.device.type == "cpu":
            for k, t in own:
                c = ram.get(k)
                if c is not None and c.shape == t.shape and c.dtype == fn(torch.empty(0, dtype=t.dtype)).dtype:
                    t.data = c
        elif (t0.device.type == "cpu" and to.device.type == "cuda" and to.dtype == t0.dtype
              and all(k in ram and t.data_ptr() == ram[k].data_ptr() for k, t in own)):
            dev = _assigned(mod) or to.device
            if dev.type in ("cuda", "cpu"):
                if dev.type == "cuda":
                    pinned = getattr(mod, "_te_split_pinned", False)
                    for k, t in own:
                        t.data = ram[k].to(dev, non_blocking=pinned)
                if recurse:
                    for c in mod.children():
                        c._apply(fn)
                return orig(lambda t: t if t.device == dev else fn(t), recurse=False)
    return orig(fn, recurse)


def _pin(tensors):
    """Page-lock tensors (portable: every card can copy from them asynchronously) within ComfyUI's pinned-memory
    budget, counted in it; returns the ones pinned."""
    import comfy.model_management as mm
    budget = getattr(mm, "MAX_PINNED_MEMORY", -1) - getattr(mm, "TOTAL_PINNED_MEMORY", 0)
    done = []
    for t in tensors:
        n = t.numel() * t.element_size()
        if n == 0 or n > budget or not t.is_contiguous() or t.is_pinned():
            continue
        if torch.cuda.cudart().cudaHostRegister(t.data_ptr(), n, 1) == 0:
            done.append(t)
            budget -= n
    if done:
        mm.TOTAL_PINNED_MEMORY += sum(t.numel() * t.element_size() for t in done)
    return done


def _unpin(tensors):
    import comfy.model_management as mm
    for t in tensors:
        torch.cuda.cudart().cudaHostUnregister(t.data_ptr())
    mm.TOTAL_PINNED_MEMORY -= sum(t.numel() * t.element_size() for t in tensors)


def keep_ram(model, patcher=None, pin=True):
    """Keep each module's RAM weights of `model` (as loaded) for _apply_keep, page-locked if `pin` and CUDA allow.
    Only modules whose weights are all in RAM now are covered.  `patcher` (the ModelPatcher over `model`) lets moves
    go straight to the card DisTorch2 assigns.  Returns (bytes kept, bytes pinned)."""
    n, kept = 0, []
    pref = weakref.ref(patcher) if patcher is not None else None
    for name, m in model.named_modules():
        own = {k: t for k, t in (*m._parameters.items(), *m._buffers.items()) if t is not None}
        if not own or hasattr(m, "_te_split_ram") or any(t.device.type != "cpu" for t in own.values()):
            continue
        m._te_split_ram = {k: t.data for k, t in own.items()}
        if pref is not None:
            m._te_split_where = (pref, name)
        m._apply = functools.partial(_apply_keep, m, m._apply)
        n += sum(t.numel() * t.element_size() for t in own.values())
        kept.append(m)
    if not (pin and kept and torch.cuda.is_available()):
        return n, 0
    pinned = _pin([t for m in kept for t in m._te_split_ram.values()])
    ids = {id(t) for t in pinned}
    for m in kept:
        m._te_split_pinned = all(id(t) in ids for t in m._te_split_ram.values())
    if pinned:
        weakref.finalize(model, _unpin, pinned)
    return n, sum(t.numel() * t.element_size() for t in pinned)


def install(model, compute16=True, min_layers=8):
    """Hook every layer of each transformer layer list in `model` (an nn.ModuleList named '...layers' with at least
    min_layers entries), and route all of the model's linears through _linear16.  Idempotent; returns the number of
    layers hooked."""
    n = 0
    for name, m in model.named_modules():
        if isinstance(m, torch.nn.ModuleList) and name.split(".")[-1] == "layers" and len(m) >= min_layers:
            for layer in m:
                if not getattr(layer, "_te_split_hooked", False):
                    layer.register_forward_pre_hook(_pre, with_kwargs=True)
                    layer.register_forward_hook(_post, with_kwargs=True)
                    layer._te_split_hooked = True
                    layer._te_split_home = None
                n += 1
    for lin in model.modules():
        if isinstance(lin, torch.nn.Linear):
            if not hasattr(lin, "_te_split_c16"):
                lin.forward = functools.partial(_linear16, lin, lin.forward)
            lin._te_split_c16 = compute16
    return n


def no_padding(clip):
    """Stop the LTX tokenizer padding prompts to 1024 tokens; returns the old minimum length, or None if this
    tokenizer is not one whose padding is masked and trimmed (see the module docstring)."""
    tok = clip.tokenizer
    if not type(tok).__name__.startswith("LTXAV"):
        return None
    inner = getattr(tok, getattr(tok, "clip", ""), None)
    if inner is None or not getattr(inner, "pad_left", False) or getattr(inner, "min_length", 1) <= 1:
        return None
    old, inner.min_length = inner.min_length, 1
    return old


def release_file_views(obj, depth=0, seen=None, paths=None):
    """Copy the CPU tensors held in obj (a tokenizer: dicts, lists and comfy objects, a few levels down) and return
    how many; the files they were views of (ComfyUI's _comfy_source_path) are added to paths.  ComfyUI's Gemma tokenizer keeps its model data as a view of the checkpoint's safetensors mapping, and
    that one 0.1 GiB view keeps the whole 26 GB file mapped and resident after the weights were copied out of it.
    With the encoder's own 24 GB in RAM besides, a cold clip on a 64 GB host was killed by the OOM killer whenever the
    file was already in page cache: the kernel would not reclaim the mapped pages."""
    seen = set() if seen is None else seen
    if depth > 6 or id(obj) in seen:
        return 0
    seen.add(id(obj))
    n = 0
    if isinstance(obj, dict):
        for k, v in list(obj.items()):
            if isinstance(v, torch.Tensor) and v.device.type == "cpu":
                path = getattr(v.untyped_storage(), "_comfy_source_path", None)
                if path is not None and paths is not None:
                    paths.add(path)
                obj[k] = v.clone()
                n += 1
            else:
                n += release_file_views(v, depth + 1, seen, paths)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            n += release_file_views(v, depth + 1, seen, paths)
    elif (hasattr(obj, "__dict__") and not isinstance(obj, (type, torch.nn.Module))
          and type(obj).__module__.startswith("comfy")):
        n += release_file_views(obj.__dict__, depth + 1, seen, paths)
    return n


def drop_page_cache(paths):
    """Drop the clean page cache of these files (posix_fadvise DONTNEED; pages still mapped stay).  Page-locking a
    large RAM copy (keep_ram_copy) makes the kernel migrate pages first, which needs free memory; with the 26 GB
    checkpoint just read into page cache, that migration ran a 64 GB host out of memory.  Later loads of the encoder
    come from the kept copy, not the file."""
    for path in paths:
        try:
            fd = os.open(path, os.O_RDONLY)
            try:
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            finally:
                os.close(fd)
        except (OSError, AttributeError):
            pass


class TextEncoderLayerSplit:
    """CLIP in, the same CLIP out, with its transformer layers running where their weights are."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"clip": ("CLIP",),
                             "compute": (["fp16", "fp32"], {"default": "fp16", "tooltip":
                                         "fp16: the encoder's linears take fp16 inputs (tensor cores) and return fp32; "
                                         "fp32: ComfyUI's own fp32 activations"}),
                             "keep_ram_copy": ("BOOLEAN", {"default": True, "tooltip":
                                               "keep the encoder's RAM weights while it is on the cards, so moving it "
                                               "back to RAM for the sampler costs no copy"}),
                             "trim_padding": ("BOOLEAN", {"default": True, "tooltip":
                                              "LTX-2 / LTX-2.5: encode only the prompt's tokens instead of padding "
                                              "them to 1024 (the padding is masked and cut afterwards: same result)"})}}

    RETURN_TYPES = ("CLIP",)
    FUNCTION = "apply"
    CATEGORY = "multigpu"
    DESCRIPTION = __doc__

    def apply(self, clip, compute="fp16", keep_ram_copy=True, trim_padding=True):
        paths = set()
        if release_file_views(getattr(clip, "tokenizer", None), paths=paths):
            gc.collect()      # the checkpoint's mapping goes with its last view
        if keep_ram_copy:
            drop_page_cache(paths)
            log.info("[p100_te_split] dropped the page cache of %s", ", ".join(os.path.basename(p) for p in sorted(paths))
                     or "no file (path unknown)")
        n = install(clip.cond_stage_model, compute == "fp16")
        kept, pinned = keep_ram(clip.cond_stage_model, clip.patcher) if keep_ram_copy else (0, 0)
        if trim_padding:
            old = no_padding(clip)
            if old is not None:
                log.info("[p100_te_split] prompts are no longer padded to %d tokens", old)
        log.info("[p100_te_split] %d text encoder layers run on the card holding their weights; linears %s; "
                 "RAM copy kept: %.1f GiB (%.1f GiB page-locked)", n,
                 "fp16 in, fp32 out" if compute == "fp16" else "fp32", kept / 2**30, pinned / 2**30)
        if n == 0:
            log.warning("[p100_te_split] no transformer layer list found; the text encoder runs as before")
        return (clip,)


NODE_CLASS_MAPPINGS = {"TextEncoderLayerSplit": TextEncoderLayerSplit}
NODE_DISPLAY_NAME_MAPPINGS = {"TextEncoderLayerSplit": "Text encoder layer split (layers run where their weights are)"}
