"""VAE loader with an explicit device and dtype, for Pascal GPUs (sm_60, no bf16 hardware).

bf16 has no fast kernels below sm_80 (LTX's decoder falls to the SDPA math path), and a launcher's global --bf16-vae
forces it on every VAE.  This node picks the dtype per graph instead.  Measured on one P100 (16 GB, 150 W):
  LTX-2.5 video VAE, 41 frames 704x1280, VAEDecodeTiled 256/64 px, 64/16 frames:
      bf16 165.5 s, 8.5 GiB peak | fp32 88.9 s, 4.6 GiB | fp16 93.1 s, 2.6 GiB (81.8 dB vs fp32)
  MiniMax H3 video VAE, 22 frames 768x1344, VAEDecode:
      bf16 60.4 s, 7.1 GiB | fp32 52.8 s, 10.9 GiB | fp16 50.2 s, 5.5 GiB (72.5 dB vs fp32)
Opt-in: nothing changes unless a graph uses it.

Early load: ComfyUI runs this node after the first sampler in an LTX graph, and loading the 1.4 GB VAE then takes
~2 s with the cards idle.  The node's IS_CHANGED (called for every node when a prompt starts) records the request,
and LTXAVTensorParallel starts the load in a thread once its shards are built (start_requested); the node then takes
the result.  The same load code runs either way.  Without a TP sampler the load runs here, as before.
"""
import threading
import weakref

import torch

import comfy.sd
import comfy.utils
import folder_paths

DT = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}


_REQ = {}       # (vae_name, device, dtype) -> requested by IS_CHANGED, not yet started
_PENDING = {}   # key -> [thread, result or exception]
_LAST = {}      # key -> weakref to the VAE this node last returned (ComfyUI's cache still holding it: no reload)
_LOCK = threading.Lock()


def _load(vae_name, device, dtype):
    sd, metadata = comfy.utils.load_torch_file(folder_paths.get_full_path_or_raise("vae", vae_name),
                                               return_metadata=True)
    vae = comfy.sd.VAE(sd=sd, metadata=metadata, dtype=DT[dtype],
                       device=None if device == "default" else torch.device(device))
    vae.throw_exception_if_invalid()
    return vae


def start_requested():
    """Start the VAE loads requested by this prompt's IS_CHANGED calls (LTXAVTensorParallel, once its shards are
    built: the cards then run for ~15 s and the host is mostly idle; earlier the load slows the build)."""
    with _LOCK:
        keys = list(_REQ)
        _REQ.clear()
        for key in keys:
            if key in _PENDING:
                continue
            slot = [None, None]

            def run(slot=slot, key=key):
                try:
                    slot[1] = _load(*key)
                except BaseException as e:  # noqa: BLE001 - the node falls back to its own load
                    slot[1] = e
            slot[0] = threading.Thread(target=run, daemon=True, name="vae-early-load")
            _PENDING[key] = slot
            slot[0].start()


class VAELoaderP100:
    @classmethod
    def INPUT_TYPES(cls):
        devices = ["default"] + [f"cuda:{i}" for i in range(torch.cuda.device_count())]
        return {"required": {
            "vae_name": (folder_paths.get_filename_list("vae"),),
            "device": (devices, {"default": "default"}),
            "dtype": (list(DT), {"default": "fp32"}),
        }}

    RETURN_TYPES = ("VAE",)
    FUNCTION = "load"
    CATEGORY = "loaders"
    DESCRIPTION = "Load a VAE on a chosen device in a chosen dtype (ignores --bf16-vae)."

    @classmethod
    def IS_CHANGED(cls, vae_name, device, dtype):
        key = (vae_name, device, dtype)
        ref = _LAST.get(key)
        with _LOCK:
            if (ref is None or ref() is None) and key not in _PENDING:
                _REQ[key] = True
        return ""   # constant: caching as without IS_CHANGED

    def load(self, vae_name, device, dtype):
        key = (vae_name, device, dtype)
        with _LOCK:
            _REQ.pop(key, None)
            slot = _PENDING.pop(key, None)
        vae = None
        if slot is not None:
            slot[0].join()
            if not isinstance(slot[1], BaseException):
                vae = slot[1]
        if vae is None:
            vae = _load(vae_name, device, dtype)
        _LAST[key] = weakref.ref(vae)
        return (vae,)


NODE_CLASS_MAPPINGS = {"VAELoaderP100": VAELoaderP100}
NODE_DISPLAY_NAME_MAPPINGS = {"VAELoaderP100": "Load VAE (P100 dtype)"}
