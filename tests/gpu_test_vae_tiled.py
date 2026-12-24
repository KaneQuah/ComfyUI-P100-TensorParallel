"""Multi-GPU tiled VAE decode (p100_vae_parallel.py) vs the stock VAEDecodeTiled on one card.

    COMFYUI_DIR=/path/to/ComfyUI LTX_VAE=/path/to/ltx-2.5-video-vae.safetensors \
    python tests/gpu_test_vae_tiled.py [frames=121] --clip any_clip.mp4 [--devices cuda:0,cuda:1,cuda:2,cuda:3]
        [--vae-device cuda:3] [--tiles 384/64/128/16] [--fp16-fused [--int8]]

Real content: frames of any video (704x1280 was measured) are encoded once in fp32, then decoded (fp32) by the stock
node on the VAE's card and by VAEDecodeTiledMultiGPU over all the cards.  Gate: the two images are bit-identical
(max abs diff 0).  Prints both times and the tiles per card.
--fp16-fused (Turing): decode with an fp16 VAE, the tensor-core na3d and t10_vae's fused blocks on both sides (the
stock node inside the same contexts); the gate is the same.  --int8 adds the int8 decoder GEMMs (int8_gemms) to both.
"""
import contextlib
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

import comfy.model_management as mm  # noqa: E402
import comfy.sd  # noqa: E402
import comfy.utils  # noqa: E402
import nodes  # noqa: E402
import p100_na3d  # noqa: E402
import p100_vae_parallel as par  # noqa: E402

VAE = os.environ.get("LTX_VAE") or sys.exit("set LTX_VAE to the LTX-2.x video VAE .safetensors")


def arg(name, default):
    return ARGV[ARGV.index(name) + 1] if name in ARGV else default


def _stack(*cms):
    st = contextlib.ExitStack()
    for cm in cms:
        st.enter_context(cm)
    return st


def frames(path, n):
    out = []
    with av.open(path) as c:
        for f in c.decode(video=0):
            out.append(f.to_ndarray(format="rgb24"))
            if len(out) == n:
                break
    return torch.from_numpy(np.stack(out)).float() / 255.0


@torch.inference_mode()   # ComfyUI runs every node in inference mode
def main():
    n = int(ARGV[1]) if len(ARGV) > 1 and ARGV[1].isdigit() else 121
    devices = arg("--devices", "cuda:0,cuda:1,cuda:2,cuda:3")
    size, ov, t, t_ov = (int(x) for x in arg("--tiles", "384/64/128/16").split("/"))
    print(f"devices visible: {[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]}", flush=True)
    clip = arg("--clip", None) or sys.exit("--clip <video file> is required")
    vdev = torch.device(arg("--vae-device", f"cuda:{torch.cuda.device_count() - 1}"))
    px = frames(clip, n)
    sd, meta = comfy.utils.load_torch_file(VAE, return_metadata=True)
    vae = comfy.sd.VAE(sd=sd, metadata=meta, device=vdev, dtype=torch.float32)
    t0 = time.time()
    try:
        lat = vae.encode(px)
    except Exception as e:  # noqa: BLE001
        mm.raise_non_oom(e)
        mm.soft_empty_cache()
        lat = vae.encode_tiled(px, tile_x=512, tile_y=512, overlap=64, tile_t=64, overlap_t=8)
    print(f"{px.shape[0]} frames {px.shape[1]}x{px.shape[2]} -> latent {tuple(lat.shape)} in {time.time() - t0:.1f}s",
          flush=True)
    s = {"samples": lat}
    fused = "--fp16-fused" in ARGV
    int8 = fused and "--int8" in ARGV
    if fused:
        vae = comfy.sd.VAE(sd=sd, metadata=meta, device=vdev, dtype=torch.float16)
    ctx = (lambda: contextlib.ExitStack()) if not fused else lambda: _stack(p100_na3d.use_p100_na3d(True),
                                                                             par.t10_fused(True, int8))
    with ctx():
        nodes.VAEDecodeTiled().decode(vae, {"samples": lat[:, :, :2]}, size, ov, t, t_ov)   # warm-up on the VAE's card
        torch.cuda.synchronize(vdev)
        t0 = time.time()
        ref = nodes.VAEDecodeTiled().decode(vae, s, size, ov, t, t_ov)[0]
    t_ref = time.time() - t0
    print(f"stock VAEDecodeTiled on {vdev}: {t_ref:.1f}s  out {tuple(ref.shape)}", flush=True)

    for i in range(torch.cuda.device_count()):
        torch.cuda.reset_peak_memory_stats(i)
    t0 = time.time()
    img = par.VAEDecodeTiledMultiGPU().decode(vae, s, size, ov, t, t_ov, devices, p100_na3d=fused,
                                              fused_blocks=fused, int8_gemms=int8)[0]
    t_par = time.time() - t0
    peaks = [round(torch.cuda.max_memory_allocated(i) / 2**30, 1) for i in range(torch.cuda.device_count())]
    print(f"multi-GPU decode: {t_par:.1f}s  ({t_ref / t_par:.2f}x)  stats {par.STATS}  peak GiB per card {peaks}",
          flush=True)

    d = (ref.float() - img.float()).abs()
    mse = torch.mean((ref.float().clamp(0, 1) - img.float().clamp(0, 1)) ** 2).item()
    psnr = float("inf") if mse == 0 else 10 * np.log10(1.0 / mse)
    exact = torch.equal(ref, img)
    print(f"max abs diff {d.max().item():.3g}  mean {d.mean().item():.3g}  PSNR {psnr:.1f} dB  bit-identical {exact}",
          flush=True)
    print("PASS" if exact else "FAIL: multi-GPU decode differs from the stock decode", flush=True)
    sys.exit(0 if exact else 1)


if __name__ == "__main__":
    main()
