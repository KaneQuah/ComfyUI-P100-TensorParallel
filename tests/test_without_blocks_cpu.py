"""CPU check of p100_h3_tp.without_blocks, which both TP nodes use for skip_blocks.

    COMFYUI_DIR=/path/to/ComfyUI CUDA_VISIBLE_DEVICES= python tests/test_without_blocks_cpu.py

A tiny model shaped like ComfyUI's (BaseModel -> diffusion_model -> blocks) behind a real ModelPatcher with weight
patches on a block and on a non-block layer.  Gate: the clone's blocks hold no weights and raise when called, every
non-block parameter is the same tensor object as the original's, the original patcher keeps its blocks and
patches, the clone keeps only the non-block patch and still applies (and removes) it, and its size excludes the
blocks.
"""
import os
import sys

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
from torch import nn  # noqa: E402

import comfy.model_patcher  # noqa: E402
import p100_h3_tp  # noqa: E402

torch.manual_seed(0)


class DM(nn.Module):
    def __init__(self):
        super().__init__()
        self.inp = nn.Linear(8, 8)
        self.blocks = nn.ModuleList(nn.Linear(8, 8) for _ in range(3))
        self.out = nn.Linear(8, 8)


class Base(nn.Module):
    def __init__(self):
        super().__init__()
        self.diffusion_model = DM()
        self.model_sampling = nn.Module()


def main():
    cpu = torch.device("cpu")
    base = Base()
    p = comfy.model_patcher.ModelPatcher(base, cpu, cpu)
    p.add_patches({"diffusion_model.blocks.1.weight": (torch.ones(8, 8),),
                   "diffusion_model.inp.weight": (torch.full((8, 8), 0.5),)}, 1.0)
    full_size, n_params = p.model_size(), len(list(base.parameters()))
    inp_before = base.diffusion_model.inp.weight.detach().clone()
    blk_before = base.diffusion_model.blocks[1].weight.detach().clone()

    m = p100_h3_tp.without_blocks(p, "blocks")
    skel = m.model
    ok = True

    def check(name, cond):
        nonlocal ok
        ok &= bool(cond)
        print(f"{'ok  ' if cond else 'FAIL'} {name}", flush=True)

    check("clone has its own model object", skel is not base and skel.diffusion_model is not base.diffusion_model)
    check("clone's blocks hold no weights", len(skel.diffusion_model.blocks) == 3
          and not list(skel.diffusion_model.blocks.parameters()))
    check("non-block parameters are shared, not copied",
          skel.diffusion_model.inp.weight is base.diffusion_model.inp.weight
          and skel.diffusion_model.out.bias is base.diffusion_model.out.bias
          and skel.model_sampling is base.model_sampling)
    check("original keeps its blocks", len(list(base.parameters())) == n_params
          and base.diffusion_model.blocks[1].weight.shape == (8, 8))
    check("original keeps both patches", set(p.patches) == {"diffusion_model.blocks.1.weight",
                                                             "diffusion_model.inp.weight"})
    check("clone keeps only the non-block patch", set(m.patches) == {"diffusion_model.inp.weight"})
    check("clone's size excludes the blocks", m.model_size() == full_size - 3 * (8 * 8 + 8) * 4)
    try:
        skel.diffusion_model.blocks[0](torch.zeros(1, 8))
        check("calling a stub block raises", False)
    except NotImplementedError:
        check("calling a stub block raises", True)

    m.patch_model(device_to=cpu)
    check("clone applies its patch to the shared layer",
          torch.equal(base.diffusion_model.inp.weight, inp_before + 0.5))
    check("the block is not patched", torch.equal(base.diffusion_model.blocks[1].weight, blk_before))
    m.unpatch_model(device_to=cpu)
    check("unpatch restores the shared layer", torch.equal(base.diffusion_model.inp.weight, inp_before))

    print("PASS" if ok else "FAIL", flush=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
