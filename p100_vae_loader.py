"""VAE loader with an explicit device and dtype, for Pascal GPUs (sm_60, no bf16 hardware).

bf16 has no fast kernels below sm_80 (LTX's decoder falls to the SDPA math path), and a launcher's global --bf16-vae
forces it on every VAE.  This node picks the dtype per graph instead.  Measured on one P100 (16 GB, 150 W):
  LTX-2.5 video VAE, 41 frames 704x1280, VAEDecodeTiled 256/64 px, 64/16 frames:
      bf16 165.5 s, 8.5 GiB peak | fp32 88.9 s, 4.6 GiB | fp16 93.1 s, 2.6 GiB (81.8 dB vs fp32)
  MiniMax H3 video VAE, 22 frames 768x1344, VAEDecode:
      bf16 60.4 s, 7.1 GiB | fp32 52.8 s, 10.9 GiB | fp16 50.2 s, 5.5 GiB (72.5 dB vs fp32)
Opt-in: nothing changes unless a graph uses it.
"""
import torch

import comfy.sd
import comfy.utils
import folder_paths

DT = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}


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

    def load(self, vae_name, device, dtype):
        sd, metadata = comfy.utils.load_torch_file(folder_paths.get_full_path_or_raise("vae", vae_name),
                                                   return_metadata=True)
        vae = comfy.sd.VAE(sd=sd, metadata=metadata, dtype=DT[dtype],
                           device=None if device == "default" else torch.device(device))
        vae.throw_exception_if_invalid()
        return (vae,)


NODE_CLASS_MAPPINGS = {"VAELoaderP100": VAELoaderP100}
NODE_DISPLAY_NAME_MAPPINGS = {"VAELoaderP100": "Load VAE (P100 dtype)"}
