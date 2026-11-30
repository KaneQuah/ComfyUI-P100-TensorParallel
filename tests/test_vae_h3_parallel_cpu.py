"""CPU check of p100_vae_parallel.decode_h3_parallel's chunk plan against ComfyUI's own MiniMaxH3VideoVAE.decode.

    COMFYUI_DIR=/path/to/ComfyUI CUDA_VISIBLE_DEVICES= python tests/test_vae_h3_parallel_cpu.py

A small random MiniMaxH3VideoVAE (1 decoder layer, real chunk/tile arithmetic) decodes latents of several lengths
stock and through decode_h3_parallel (one CPU worker: no replicas, but the same chunk plan, hook and pool).
Gate: bit-identical for every length, including ones where decode_temporal pads.  Replicas on other cards and the
threads' CUDA handling only run in the GPU test (gpu_test_vae_h3.py).
"""
import os
import sys
from types import SimpleNamespace

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COMFY = os.environ.get("COMFYUI_DIR") or sys.exit("set COMFYUI_DIR to your ComfyUI checkout")
os.chdir(COMFY)
sys.path.insert(0, COMFY)
sys.path.insert(0, REPO)
os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.argv = [sys.argv[0], "--cpu", "--disable-auto-launch"]
import comfy.options  # noqa: E402

comfy.options.enable_args_parsing()
import torch  # noqa: E402

import comfy.model_management as mm  # noqa: E402
from comfy.ldm.minimax import vae as h3vae  # noqa: E402
import p100_vae_parallel as par  # noqa: E402

torch.manual_seed(0)


def pool_oom_handback():
    """A worker that runs out of memory after the others found the queue empty: its tile must still get decoded."""
    import time
    seen = []

    def slow(k):
        time.sleep(0.5)
        raise torch.cuda.OutOfMemoryError("fake")

    def fast(k):
        seen.append(k)
        return k * 10

    pool = par._Pool(list(range(6)), {torch.device("meta"): slow, torch.device("cpu"): fast})
    try:
        got = [f.result(timeout=10) for f in pool.futs]
    finally:
        pool.close()
    ok = got == [k * 10 for k in range(6)] and sorted(seen) == list(range(6))
    print(f"pool OOM hand-back: results {got}, {'ok' if ok else 'FAIL'}")
    return ok


@torch.inference_mode()
def main():
    if not pool_oom_handback():
        print("FAIL")
        sys.exit(1)
    model = h3vae.MiniMaxH3VideoVAE(ch=32, num_layers=1).eval()
    with torch.no_grad():
        for p in model.parameters():
            p.copy_(torch.randn_like(p) * 0.02)
    mm.load_models_gpu = lambda *a, **k: None
    cpu = torch.device("cpu")
    vae = SimpleNamespace(first_stage_model=model, device=cpu, output_device=cpu, vae_dtype=torch.float32,
                          vae_output_dtype=lambda: torch.float32, patcher=None, disable_offload=False,
                          process_output=lambda x: x, throw_exception_if_invalid=lambda: None,
                          memory_used_decode=lambda shape, dtype: 1)
    ok = True
    for t in (2, 7, 12, 17, 37):
        z = torch.randn(1, 24, t, 4, 6)   # 64 x 96 px: 1 x 1 tiles at 256 px, the chunk loop is what is tested
        ref = model.decode(z.clone()).movedim(1, -1)
        out = par.decode_h3_parallel(vae, z.clone(), [cpu])
        same = torch.equal(ref, out)
        ok &= same
        pad, n = model._decode_temporal_chunks(t)
        print(f"T_lat={t}: {n} chunks (pad {pad}), out {tuple(out.shape)}, bit-identical {same}, stats {par.STATS}")
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
