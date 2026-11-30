"""Four-card MiniMax H3 VAE decode (p100_vae_parallel.VAEDecodeMultiGPU) vs the stock VAEDecode on one card.

    COMFYUI_DIR=/path/to/ComfyUI H3_VAE=/path/to/minimax_h3_video_vae_fp16.safetensors \
    python tests/gpu_test_vae_h3.py --clip any_clip.mp4 [--devices cuda:0,cuda:1,cuda:2,cuda:3] [--vae-device cuda:3]
        [--skip-stock]

Real content: the frames of any video (124 frames at 768x1344 were measured) are encoded once by the fp16 VAE on the
VAE's card, then decoded by the stock VAE.decode there and by VAEDecodeMultiGPU over all the cards.  Gate:
bit-identical (max abs diff 0).  Prints both times, the chunks per card and the peak memory per card.  The latent and
the stock decode are cached under tests/.cache/ (--skip-stock reuses the cached stock decode).
"""
import os
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COMFY = os.environ.get("COMFYUI_DIR") or sys.exit("set COMFYUI_DIR to your ComfyUI checkout")
os.chdir(COMFY)
sys.path.insert(0, COMFY)
sys.path.insert(0, REPO)
sys.argv, ARGV = [sys.argv[0], "--disable-dynamic-vram", "--disable-auto-launch"], sys.argv
import comfy.options  # noqa: E402

comfy.options.enable_args_parsing()
import av  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

import comfy.sd  # noqa: E402
import comfy.utils  # noqa: E402
import p100_vae_parallel as par  # noqa: E402

VAE = os.environ.get("H3_VAE") or sys.exit("set H3_VAE to the MiniMax H3 video VAE .safetensors")
CACHE = os.path.join(REPO, "tests", ".cache")
OUT = os.path.join(CACHE, "vae-h3-latent.pt")


def arg(name, default):
    return ARGV[ARGV.index(name) + 1] if name in ARGV else default


def frames(path):
    with av.open(path) as c:
        out = [f.to_ndarray(format="rgb24") for f in c.decode(video=0)]
    return torch.from_numpy(np.stack(out)).float() / 255.0


def peaks():
    return [round(torch.cuda.max_memory_allocated(i) / 2**30, 1) for i in range(torch.cuda.device_count())]


@torch.inference_mode()   # ComfyUI runs every node in inference mode
def main():
    devices = arg("--devices", "cuda:0,cuda:1,cuda:2,cuda:3")
    print(f"devices visible: {[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]}", flush=True)
    sd, meta = comfy.utils.load_torch_file(VAE, return_metadata=True)
    vdev = torch.device(arg("--vae-device", f"cuda:{torch.cuda.device_count() - 1}"))
    os.makedirs(CACHE, exist_ok=True)
    vae = comfy.sd.VAE(sd=sd, metadata=meta, device=vdev, dtype=torch.float16)
    vae.throw_exception_if_invalid()
    if os.path.exists(OUT):
        lat = torch.load(OUT)
        print(f"latent {tuple(lat.shape)} from {OUT}", flush=True)
    else:
        px = frames(arg("--clip", None) or sys.exit("--clip <video file> is required"))
        t0 = time.time()
        lat = vae.encode(px)
        torch.save(lat.cpu(), OUT)
        print(f"{px.shape[0]} frames {px.shape[1]}x{px.shape[2]} -> latent {tuple(lat.shape)} in {time.time() - t0:.1f}s",
              flush=True)
        del px

    if "--skip-stock" not in ARGV:
        for i in range(torch.cuda.device_count()):
            torch.cuda.reset_peak_memory_stats(i)
        t0 = time.time()
        ref = vae.decode(lat)
        t_ref = time.time() - t0
        print(f"stock VAE.decode on {vdev}: {t_ref:.1f}s  out {tuple(ref.shape)}  peak GiB {peaks()}", flush=True)
        torch.save(ref, OUT.replace("latent", "stock"))
    else:
        ref = torch.load(OUT.replace("latent", "stock"))
        t_ref = float("nan")

    for i in range(torch.cuda.device_count()):
        torch.cuda.reset_peak_memory_stats(i)
    t0 = time.time()
    img = par.VAEDecodeMultiGPU().decode(vae, {"samples": lat}, devices)[0]
    t_par = time.time() - t0
    print(f"multi-GPU decode: {t_par:.1f}s  ({t_ref / t_par:.2f}x)  stats {par.STATS}  peak GiB {peaks()}", flush=True)

    ref = ref.reshape(img.shape)   # the node flattens [B, T] like the stock node
    d = (ref.float() - img.float()).abs()
    exact = torch.equal(ref, img)
    print(f"max abs diff {d.max().item():.3g}  mean {d.mean().item():.3g}  bit-identical {exact}", flush=True)
    print("PASS" if exact else "FAIL: multi-GPU decode differs from the stock decode", flush=True)
    sys.exit(0 if exact else 1)


if __name__ == "__main__":
    main()
