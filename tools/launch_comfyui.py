"""Start ComfyUI with tools/ltx_fp16_hook.py installed first.  Everything after the ComfyUI folder goes to its main.py.

    python tools/launch_comfyui.py /path/to/ComfyUI --listen 127.0.0.1 --port 8188 --disable-dynamic-vram

Only needed for the single-card LTX fast path, or to run the non-block linears of a tensor-parallel LTX graph in 16F
as well (the tensor-parallel blocks do their own 16F GEMMs either way).
"""
import os
import runpy
import sys

if len(sys.argv) < 2 or not os.path.isfile(os.path.join(sys.argv[1], "main.py")):
    sys.exit("usage: launch_comfyui.py /path/to/ComfyUI [ComfyUI arguments...]")
comfy = os.path.abspath(sys.argv[1])
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ltx_fp16_hook  # noqa: E402

ltx_fp16_hook.install_when_torch_ready()
os.chdir(comfy)
sys.path.insert(0, comfy)
sys.argv = ["main.py"] + sys.argv[2:]
runpy.run_path(os.path.join(comfy, "main.py"), run_name="__main__")
