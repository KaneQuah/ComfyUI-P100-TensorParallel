"""Timing hooks for ComfyUI, for per-stage clip timelines.  Off unless P100TP_TIMERS=1 (the package's __init__ loads
this file only then).  bench/clip_bench.py sets it; bench/clip_breakdown.py reads the log lines.

  [nodetimer] <node id> <class> start <epoch s> took <s>     every node execution
  [phase] <name> <s> s (at <s since start>)                  ComfyUI's model load / unload / cache flush / text
                                                             encode / VAE / save calls of 50 ms or more, timed with
                                                             every card synchronized on exit, nested calls indented

Model loads, cache flushes and encodes happen inside nodes and between sampler steps, where a node timer cannot see
them.  The synchronize adds a little time to each wrapped call; compare clips timed the same way.
"""
import functools
import importlib
import logging
import threading
import time

import torch

import execution

T0 = time.time()
_depth = threading.local()
TARGETS = [
    ("comfy.model_management", None, ["load_models_gpu", "free_memory", "cleanup_models_gc", "soft_empty_cache"]),
    ("comfy.model_patcher", "ModelPatcher", ["load", "partially_load", "partially_unload", "detach", "unpatch_model",
                                             "patch_model", "model_patches_to"]),
    ("comfy.sd", "CLIP", ["encode_from_tokens_scheduled", "encode_from_tokens", "tokenize", "load_model"]),
    ("comfy.text_encoders.lt", "LTXAVTEModel", ["encode_token_weights"]),
    ("comfy.sd1_clip", "SDClipModel", ["forward"]),
    ("comfy.model_base", "LTXAV", ["extra_conds"]),
    ("comfy.samplers", "CFGGuider", ["sample", "inner_sample", "outer_sample"]),
    ("comfy.samplers", None, ["process_conds", "encode_model_conds"]),
    ("comfy.samplers", "KSAMPLER", ["sample"]),
    ("comfy.sd", "VAE", ["__init__", "decode", "decode_tiled"]),
    ("comfy_api.latest._input_impl.video_types", "VideoFromComponents", ["save_to"]),
]


def _sync():
    for i in range(torch.cuda.device_count()):
        torch.cuda.synchronize(i)


def _wrap(name, f):
    @functools.wraps(f)
    def w(*a, **k):
        d = getattr(_depth, "d", 0)
        _depth.d = d + 1
        t0 = time.time()
        try:
            return f(*a, **k)
        finally:
            _sync()
            _depth.d = d
            dt = time.time() - t0
            if dt >= 0.05:
                logging.info("[phase] %s%s %.3f s (at %.1f)", "  " * d, name, dt, t0 - T0)
    w._phase = True
    return w


def install_phases():
    """Wrap the TARGETS that exist in this ComfyUI; missing ones are skipped.  Safe to call again."""
    for mod, cls, names in TARGETS:
        try:
            m = importlib.import_module(mod)
        except Exception:
            continue
        o = getattr(m, cls, None) if cls else m
        if o is None:
            continue
        for n in names:
            f = getattr(o, n, None)
            if f is None or getattr(f, "_phase", False):
                continue
            setattr(o, n, _wrap(f"{cls + '.' if cls else ''}{n}", f))


def install():
    if getattr(execution.execute, "_p100tp_timer", False):
        return
    install_phases()
    orig = execution.execute

    async def _execute(server, dynprompt, caches, current_item, *a, **k):
        install_phases()   # other custom nodes (MultiGPU) replace ModelPatcher methods at their first load
        t0 = time.time()
        r = await orig(server, dynprompt, caches, current_item, *a, **k)
        try:
            ct = dynprompt.get_node(current_item)["class_type"]
        except Exception:
            ct = "?"
        logging.info("[nodetimer] %s %s start %.3f took %.3f", current_item, ct, t0, time.time() - t0)
        return r

    _execute._p100tp_timer = True
    execution.execute = _execute
    logging.info("[p100tp] timing hooks installed (P100TP_TIMERS=1)")


install()
