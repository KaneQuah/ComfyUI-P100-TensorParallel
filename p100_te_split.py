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
while it encodes.
"""
import functools
import logging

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


def _apply_keep(mod, orig, fn, recurse=True):
    """mod._apply with moves to RAM served from mod's kept RAM tensors (see keep_ram_copy)."""
    ram = mod._te_split_ram
    own = [(k, t) for k, t in (*mod._parameters.items(), *mod._buffers.items()) if t is not None]
    if ram and own and own[0][1].device.type != "cpu":
        to = fn(torch.empty(0, dtype=own[0][1].dtype))   # where this move sends tensors: a CPU probe stays put
        if to.device.type == "cpu":
            for k, t in own:
                c = ram.get(k)
                if c is not None and c.shape == t.shape and c.dtype == fn(torch.empty(0, dtype=t.dtype)).dtype:
                    t.data = c
    return orig(fn, recurse)


def keep_ram(model):
    """Keep each module's RAM weights of `model` (as loaded) for _apply_keep.  Only modules whose weights are all in
    RAM now are covered; returns the bytes kept."""
    n = 0
    for m in model.modules():
        own = {k: t for k, t in (*m._parameters.items(), *m._buffers.items()) if t is not None}
        if not own or hasattr(m, "_te_split_ram") or any(t.device.type != "cpu" for t in own.values()):
            continue
        m._te_split_ram = {k: t.data for k, t in own.items()}
        m._apply = functools.partial(_apply_keep, m, m._apply)
        n += sum(t.numel() * t.element_size() for t in own.values())
    return n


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
                                               "back to RAM for the sampler costs no copy"})}}

    RETURN_TYPES = ("CLIP",)
    FUNCTION = "apply"
    CATEGORY = "multigpu"
    DESCRIPTION = __doc__

    def apply(self, clip, compute="fp16", keep_ram_copy=True):
        n = install(clip.cond_stage_model, compute == "fp16")
        kept = keep_ram(clip.cond_stage_model) if keep_ram_copy else 0
        log.info("[p100_te_split] %d text encoder layers run on the card holding their weights; linears %s; "
                 "RAM copy kept: %.1f GiB", n, "fp16 in, fp32 out" if compute == "fp16" else "fp32", kept / 2**30)
        if n == 0:
            log.warning("[p100_te_split] no transformer layer list found; the text encoder runs as before")
        return (clip,)


NODE_CLASS_MAPPINGS = {"TextEncoderLayerSplit": TextEncoderLayerSplit}
NODE_DISPLAY_NAME_MAPPINGS = {"TextEncoderLayerSplit": "Text encoder layer split (layers run where their weights are)"}
