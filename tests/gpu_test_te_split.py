"""GPU checks for p100_te_split (two CUDA devices): layers run where their weights are with the same result as on one
card, fp16 linears against fp32, an input in RAM for a weight on a card, keep_ram's pointer swap, and loads from
the page-locked RAM copy straight to the card DisTorch2 assigned.
    COMFYUI_DIR=... python tests/gpu_test_te_split.py"""
import os
import sys

COMFY = os.environ.get("COMFYUI_DIR")
if not COMFY:
    sys.exit("set COMFYUI_DIR to your ComfyUI checkout")
sys.path.insert(0, COMFY)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.argv = [sys.argv[0]]
import torch  # noqa: E402

import comfy.ops  # noqa: E402
import p100_te_split as T  # noqa: E402

ops = comfy.ops.manual_cast
fails = 0
RAN_ON = []


def check(name, ok, info=""):
    global fails
    fails += not ok
    print(f"{'ok  ' if ok else 'FAIL'} {name} {info}")


class Block(torch.nn.Module):
    def __init__(self, d):
        super().__init__()
        self.up = ops.Linear(d, 4 * d, bias=False, dtype=torch.float16)
        self.down = ops.Linear(4 * d, d, bias=True, dtype=torch.float16)
        self.register_buffer("scale", torch.ones(1, dtype=torch.float16))

    def forward(self, x, mask=None):
        RAN_ON.append(x.device)
        h = self.down(torch.nn.functional.gelu(self.up(x)))
        if mask is not None:
            h = h + mask
        return x + h * comfy.ops.cast_to_input(self.scale, x), None


class Enc(torch.nn.Module):
    def __init__(self, d=256, n=8):
        super().__init__()
        self.layers = torch.nn.ModuleList(Block(d) for _ in range(n))
        self.proj = ops.Linear(d, 64, bias=True, dtype=torch.float16)

    def forward(self, x):
        outs = []
        for layer in self.layers:
            x, _ = layer(x, mask=torch.zeros_like(x))
            outs.append(x)
        return self.proj(torch.stack(outs).sum(0).cpu())   # the projection's input in RAM, as LTX-2.5 leaves it


torch.manual_seed(0)
enc = Enc()
for m in enc.modules():
    if isinstance(m, torch.nn.Linear):   # comfy ops skip reset_parameters: weights and biases start uninitialized
        torch.nn.init.normal_(m.weight, std=0.05)
        if m.bias is not None:
            torch.nn.init.normal_(m.bias, std=0.05)
        m.comfy_cast_weights = True
x = torch.randn(1, 300, 256) * 3
x[0, 5] *= 3e4                                     # a row beyond fp16's range

ref = enc.double()(x.double()).float()
enc.half()

class FakePatcher:                                 # what _assigned reads from a DisTorch2 ModelPatcher
    patches = {}


patcher = FakePatcher()
kept, pinned = T.keep_ram(enc, patcher)
check("keep_ram covers every weight", kept == sum(t.numel() * t.element_size() for t in
                                                  (*enc.parameters(), *enc.buffers())), f"{kept} bytes")
check("the RAM copy is page-locked", pinned == kept and enc.layers[0].up._te_split_pinned
      and enc.layers[0].up._te_split_ram["weight"].is_pinned(), f"{pinned} bytes")
ram_ptrs = {n: p.data_ptr() for n, p in enc.named_parameters()}

enc.to("cuda:0")
one = enc(x.cuda(0)).float()                       # ComfyUI's path, everything on one card, fp32 activations
T.install(enc, compute16=False)
for layer in enc.layers[4:]:
    layer.to("cuda:1")                             # half the layers on the second card
RAN_ON.clear()
two = enc(x.cuda(0)).float()
check("each layer ran on its weights' card", [str(d) for d in RAN_ON] == ["cuda:0"] * 4 + ["cuda:1"] * 4,
      str([str(d) for d in RAN_ON]))
check("layer split, fp32: same as one card", torch.allclose(one, two, rtol=1e-5, atol=1e-5),
      f"max diff {(one - two).abs().max().item():.1e}")
check("activations come back home", two.device.type == "cpu")
rel32 = ((two - ref).norm() / ref.norm()).item()

T.install(enc, compute16=True)
sixteen = enc(x.cuda(0)).float()
rel16 = ((sixteen - ref).norm() / ref.norm()).item()
check("fp16 linears: finite, close to fp64", torch.isfinite(sixteen).all().item() and rel16 < 2e-3,
      f"rel err fp16 {rel16:.1e}, fp32 {rel32:.1e}")
mm, seen = torch.ops.aten.mm.dtype, []
torch.ops.aten.mm.dtype = lambda a, b, dt: (seen.append(a.device), mm(a, b, dt))[1]
try:
    T._linear16(enc.proj, enc.proj.forward, torch.randn(1, 3, 256))
finally:
    torch.ops.aten.mm.dtype = mm
check("an input in RAM runs on the weight's card and comes back", [str(d) for d in seen] == ["cuda:0"]
      and sixteen.device.type == "cpu", str(seen))

enc.to("cpu")
same = all(p.data_ptr() == ram_ptrs[n] for n, p in enc.named_parameters())
check("move to RAM points at the kept tensors (no copy)", same)
enc.layers[0].to("cuda:0")
enc.layers[0].to("cpu")                            # ComfyUI's partially_unload moves module by module
check("module-by-module move back is a swap too",
      all(p.data_ptr() == ram_ptrs["layers.0." + n] for n, p in enc.layers[0].named_parameters()))
enc.to("cuda:0")
again = enc(x.cuda(0)).float()
check("reloaded encoder gives the same result", torch.equal(again, sixteen) or torch.allclose(again, sixteen),
      f"max diff {(again - sixteen).abs().max().item():.1e}")

enc.to("cpu")
assign = {f"layers.{i}.{n}": "cuda:0" if i < 4 else "cuda:1" for i in range(8) for n in ("up", "down")}
assign["proj"] = "cuda:0"
patcher._distorch_cached_assignments = {"block_assignments": assign}
first = {}
for name, m in enc.named_modules():               # DisTorch2's load loop: every module to the compute card, then on
    if name in assign:
        m.to("cuda:0")
        first[name] = str(m.weight.device)
        if assign[name] != "cuda:0":
            m.to(assign[name])
check("a load goes straight to the assigned card", first == assign,
      str(sorted(n for n in assign if first[n] != assign[n])))
check("the cards hold the RAM weights",
      all(torch.equal(m.weight.cpu(), m._te_split_ram["weight"]) for n, m in enc.named_modules() if n in assign))
loaded = enc(x.cuda(0)).float()
check("same result after that load", torch.equal(loaded, sixteen),
      f"max diff {(loaded - sixteen).abs().max().item():.1e}")
enc.to("cpu")
patcher.patches = {"layers.5.up.weight": []}       # weight patches are applied on the compute card first
enc.layers[5].up.to("cuda:0")
check("a module with weight patches loads where it is asked to", str(enc.layers[5].up.weight.device) == "cuda:0")

print("PASS" if not fails else f"{fails} FAILED")
sys.exit(1 if fails else 0)
