"""CPU check of p100_ltx_tp's split math against ComfyUI's own BasicAVTransformerBlock (no GPU touched).

    COMFYUI_DIR=/path/to/ComfyUI CUDA_VISIBLE_DEVICES= python tests/test_ltx_tp_cpu.py

A small random LTX AV block (same structure as LTX-2.5: gated attention, cross-attention adaLN, per-head split rope,
CompressedTimestep, no video ff bias / audio ff bias) is run stock and split over 4 simulated cards (CpuComm, fp32,
stock attention).  Gate: rel err < 1e-5 for video and audio, with and without a text attention mask, and with the
a2v/v2a cross attention switched off.  Exercises sharding, the all-reduced q/k norms, rope slicing, gates, adaLN
slices and bias placement; the 16F GEMMs, gemm16 attention and NCCL only run on GPUs (check_blocks).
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

import comfy.ops  # noqa: E402
from comfy.ldm.lightricks import av_model as ltxav  # noqa: E402
from comfy.ldm.lightricks import model as ltxm  # noqa: E402
import p100_ltx_tp as tpm  # noqa: E402

torch.manual_seed(0)
VD, AD, VH, AH, VDH, ADH = 256, 128, 8, 8, 32, 16
FR, PPF, SA, TT = 4, 16, 20, 12
S = FR * PPF


def make_block():
    blk = ltxav.BasicAVTransformerBlock(VD, AD, VH, AH, VDH, ADH, v_context_dim=VD, a_context_dim=AD,
                                        apply_gated_attention=True, cross_attention_adaln=True, ff_bias=False,
                                        audio_ff_bias=True, dtype=torch.float32, device="cpu",
                                        operations=comfy.ops.disable_weight_init)
    with torch.no_grad():
        for name, p in blk.named_parameters():
            if name.endswith("norm.weight"):
                p.copy_(1 + 0.1 * torch.randn_like(p))
            elif "scale_shift_table" in name:
                p.copy_(0.1 * torch.randn_like(p))
            else:
                p.copy_(torch.randn_like(p) / p.shape[-1] ** 0.5)
    return blk.requires_grad_(False)


def pe(tokens, inner, heads):
    return ltxm.freqs_cis_matrix(3 * torch.randn(1, tokens, inner // 2), 0, True, heads, torch.float32)


def inputs(mask):
    per_frame = 0.1 * torch.randn(1, FR, 9 * VD)
    vts = ltxav.CompressedTimestep(per_frame.repeat_interleave(PPF, dim=1), PPF)
    assert vts.patches_per_frame == PPF
    m = None
    if mask:
        m = torch.zeros(1, 1, 1, TT)
        m[..., -3:] = -1e4
    return {
        "img": (torch.randn(1, S, VD), torch.randn(1, SA, AD)),
        "v_context": torch.randn(1, TT, VD), "a_context": torch.randn(1, TT, AD), "attention_mask": m,
        "v_timestep": vts, "a_timestep": 0.1 * torch.randn(1, SA, 9 * AD),
        "v_pe": pe(S, VH * VDH, VH), "a_pe": pe(SA, AH * ADH, AH),
        "v_cross_pe": pe(S, AH * ADH, AH), "a_cross_pe": pe(SA, AH * ADH, AH),
        "v_cross_scale_shift_timestep": 0.1 * torch.randn(1, S, 4 * VD),
        "a_cross_scale_shift_timestep": 0.1 * torch.randn(1, SA, 4 * AD),
        "v_cross_gate_timestep": 0.1 * torch.randn(1, S, VD), "a_cross_gate_timestep": 0.1 * torch.randn(1, SA, AD),
        "transformer_options": {}, "self_attention_mask": None,
        "v_prompt_timestep": 0.1 * torch.randn(1, 1, 2 * VD), "a_prompt_timestep": 0.1 * torch.randn(1, 1, 2 * AD),
    }


def stock(blk, a):
    keys = [k for k in a if k not in ("img",)]
    return blk((a["img"][0].clone(), a["img"][1].clone()), **{k: a[k] for k in keys})


def rel(a, b):
    return ((a - b).abs().max() / b.abs().max()).item()


def main():
    blk = make_block()
    dm = type("DM", (), {"transformer_blocks": [blk]})()
    spec = tpm.spec_from_model(dm)
    print("spec", spec)
    ok = True
    cases = ((False, {}, 0, False), (True, {}, 0, False),
             (False, {"a2v_cross_attn": False, "v2a_cross_attn": False}, 0, False),
             (False, {}, 7, False),   # ff_chunk_tokens=7: uneven row chunks of the video FFN
             (False, {}, 7, True))    # overlap_comm: the FFN's chunked all-reduce into one buffer (synchronous on CPU)
    for mask, opts, ffc, ov in cases:
        a = inputs(mask)
        a["transformer_options"] = dict(opts)
        ref = stock(blk, a)
        tp = tpm.LTXTensorParallel(tpm.StateDictSource({0: blk.state_dict()}), ["cpu"] * 4, spec, attention="sdpa",
                                   linear16="off", reduce16=False, blocks=[0], comm=tpm.CpuComm(), ff_chunk_tokens=ffc,
                                   overlap_comm=ov)
        b = {**a, "img": (a["img"][0].clone(), a["img"][1].clone())}
        out = tp.block(0, b, {"original_block": None}, blk)["img"]
        rv, ra = rel(out[0], ref[0]), rel(out[1], ref[1])
        moved = rel(ref[0], a["img"][0])
        good = rv < 1e-5 and ra < 1e-5
        ok &= good
        print(f"mask={mask} opts={opts} ff_chunk_tokens={ffc} overlap_comm={ov}: video rel err {rv:.2e}  audio {ra:.2e}  (block changed video by {moved:.2f})"
              f"  {'ok' if good else 'FAIL'}")
        tp.release()
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
