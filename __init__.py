"""ComfyUI custom nodes: LTX-2.x and MiniMax H3 DiTs tensor-parallel over several GPUs, multi-GPU VAE decode, and
cuBLAS COMPUTE_16F attention/linears for Pascal (sm_60) cards.  See README.md.

The modules find each other by short names (p100_h3_precision, p100_h3_tp, p100_ltx_tp, p100_vae_parallel), so each
is loaded once under that name, in dependency order.
"""
import importlib.util
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_MODULES = ("p100_na3d", "p100_h3_precision", "p100_h3_tp", "p100_ltx_tp", "p100_vae_parallel", "p100_vae_loader",
            "p100_te_split", "p100_save_video")


def _load(name):
    mod = sys.modules.get(name)
    if mod is None:
        spec = importlib.util.spec_from_file_location(name, os.path.join(_HERE, name + ".py"))
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        try:
            spec.loader.exec_module(mod)
        except BaseException:
            del sys.modules[name]
            raise
    return mod


NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS = {}, {}
for _name in _MODULES:
    _m = _load(_name)
    NODE_CLASS_MAPPINGS.update(getattr(_m, "NODE_CLASS_MAPPINGS", {}))
    NODE_DISPLAY_NAME_MAPPINGS.update(getattr(_m, "NODE_DISPLAY_NAME_MAPPINGS", {}))

if os.environ.get("P100TP_TIMERS") == "1":   # per-node and per-phase timing for bench/clip_bench.py
    _spec = importlib.util.spec_from_file_location("p100tp_comfy_timers", os.path.join(_HERE, "bench", "comfy_timers.py"))
    _spec.loader.exec_module(importlib.util.module_from_spec(_spec))

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
