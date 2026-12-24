"""Where one stage-2 LTX TP block's time goes: block 0's real Q8_0 shards from the GGUF, synthetic activations.

    COMFYUI_DIR=~/ai-stack/comfyui python bench/bench_ltx_block.py GGUF [frames=193] [devices=cuda:0,cuda:1]
        [--ffc 8192] [--iters 3]

Stage-2 shapes for 704x1280: 880 video tokens per latent frame, (frames-1)/8+1 latent frames (193 -> 22000 tokens,
241 -> 27280), audio round(frames/24*25) tokens, text context 1024 tokens (the connector pads to 1024).  Runs
LTXTensorParallel.block exactly as the sampler does (16F linears, or int8 with --int8; gemm16 attention, or sdpa16
with --attention sdpa16; fp16 all-reduces), then:

  wall     mean wall time per block, nothing added (cards free-running, one sync at the end)
  profile  CUDA event pairs on each card's stream around every _lin (dequant / casts / GEMM), every all-reduce,
           every sub-layer and the parts of _attn_chunks (QK^T GEMM, softmax, PV GEMMs, partial sums; sdpa16: one
           range per query chunk).  A range's time includes any wait inside it (an all-reduce waits for the slower
           card); torch.profiler is no use here, it misses the cuBLAS (ctypes) and NCCL kernels
  comm     the same all-reduces alone (sizes recorded during the block), for the link time without waiting

The labelled _lin and _attn_chunks are copies of the real ones with ranges added; the math is unchanged.
"""
import argparse
import collections
import os
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COMFY = os.path.expanduser(os.environ.get("COMFYUI_DIR") or sys.exit("set COMFYUI_DIR to your ComfyUI checkout"))
ap = argparse.ArgumentParser()
ap.add_argument("gguf")
ap.add_argument("frames", nargs="?", type=int, default=193)
ap.add_argument("devices", nargs="?", default="cuda:0,cuda:1")
ap.add_argument("--ffc", type=int, default=8192)
ap.add_argument("--iters", type=int, default=3)
ap.add_argument("--stage1", action="store_true", help="stage-1 shapes (352x640: 220 video tokens per latent frame)")
ap.add_argument("--no-profile", action="store_true")
ap.add_argument("--int8", action="store_true", help="int8=on (Turing: int8 tensor cores for the video-side linears)")
ap.add_argument("--int8-skip", default=None, help="int8_skip (default: the node's, attn2.to_q)")
ap.add_argument("--timestep", default="frame", choices=["frame", "clip"],
                help="frame: one timestep per latent frame, as in image-to-video (the first frame differs); clip: one "
                     "timestep for every token, as in text-to-video")
ap.add_argument("--attention", default="gemm16", choices=["gemm16", "sdpa", "sdpa16", "int8"], help="the node's attention mode")
ap.add_argument("--overlap", action="store_true", help="overlap_comm=True (wall time and --dump only, no profile)")
ap.add_argument("--sm-min", type=int, default=0, help="override p100_h3_precision._SM_MIN (24512 = the old gate)")
ap.add_argument("--dump", default="", help="save one block's (video, audio) output from fresh inputs to this file")
A = ap.parse_args()
os.chdir(COMFY)
sys.path.insert(0, COMFY)
sys.path.insert(0, REPO)
sys.argv = [sys.argv[0], "--disable-auto-launch"]
import comfy.options  # noqa: E402

comfy.options.enable_args_parsing()
import torch  # noqa: E402

from comfy.ldm.lightricks import av_model as ltxav  # noqa: E402
from comfy.ldm.lightricks import model as ltxm  # noqa: E402
import p100_ltx_tp as tpm  # noqa: E402

VD, AD, VH, AH, VDH, ADH, TT = 4096, 2048, 32, 32, 128, 64, 1024
PPF = 11 * 20 if A.stage1 else 22 * 40
FR = (A.frames - 1) // 8 + 1
S, SA = FR * PPF, round(A.frames / 24 * 25)
DEVS = A.devices.split(",")
torch.manual_seed(0)


def pe(tokens, inner, heads, dev):
    return ltxm.freqs_cis_matrix(3 * torch.randn(1, tokens, inner // 2, device=dev), 0, True, heads, torch.float32)


def ts(n, d, dev):
    """a video timestep tensor as the model hands it to the blocks: per frame (CompressedTimestep over PPF tokens per
    frame) or, with --timestep clip, one row for the whole clip"""
    if A.timestep == "clip":
        return ltxav.CompressedTimestep(0.1 * torch.randn(1, 1, n * d, device=dev), PPF)
    return ltxav.CompressedTimestep((0.1 * torch.randn(1, FR, n * d, device=dev)).repeat_interleave(PPF, dim=1), PPF)


def inputs(dev):
    vts = ts(9, VD, dev)
    r = lambda *s: torch.randn(*s, device=dev)   # noqa: E731
    return {
        "img": (r(1, S, VD), r(1, SA, AD)),
        "v_context": r(1, TT, VD), "a_context": r(1, TT, AD), "attention_mask": None,
        "v_timestep": vts, "a_timestep": 0.1 * r(1, SA, 9 * AD),
        "v_pe": pe(S, VH * VDH, VH, dev), "a_pe": pe(SA, AH * ADH, AH, dev),
        "v_cross_pe": pe(S, AH * ADH, AH, dev), "a_cross_pe": pe(SA, AH * ADH, AH, dev),
        "v_cross_scale_shift_timestep": ts(4, VD, dev),
        "a_cross_scale_shift_timestep": 0.1 * r(1, SA, 4 * AD),
        "v_cross_gate_timestep": ts(1, VD, dev),
        "a_cross_gate_timestep": 0.1 * r(1, SA, AD),
        "transformer_options": {}, "self_attention_mask": None,
        "v_prompt_timestep": 0.1 * r(1, 1, 2 * VD), "a_prompt_timestep": 0.1 * r(1, 1, 2 * AD),
    }


SPEC = {"attn": {"attn1": (VH, VDH, 1e-6), "attn2": (VH, VDH, 1e-6), "audio_attn1": (AH, ADH, 1e-6),
                 "audio_attn2": (AH, ADH, 1e-6), "audio_to_video_attn": (AH, ADH, 1e-6),
                 "video_to_audio_attn": (AH, ADH, 1e-6)},
        "ff": {"ff": 16384, "audio_ff": 8192}, "nblocks": 48, "cross_attention_adaln": True}


class _Mod:   # only the masked / fallback attention path reads these; the bench never takes it
    attn_precision = None
    comfy_attention = None


MODULE = type("M", (), {n: _Mod() for n in tpm.ATTNS})()


def main():
    print(f"frames {A.frames}: {S} video tokens, {SA} audio, {TT} text; devices {DEVS}; ff_chunk_tokens {A.ffc}; "
          f"overlap_comm {A.overlap}; attention {A.attention}",
          flush=True)
    tp = tpm.LTXTensorParallel(tpm.GGUFSource(A.gguf), DEVS, SPEC, blocks=[0], ff_chunk_tokens=A.ffc,
                               release="after_sampling", overlap_comm=A.overlap, int8="on" if A.int8 else "off",
                               attention=A.attention,
                               **({"int8_skip": A.int8_skip} if A.int8_skip is not None else {}))
    tp.build()
    if A.sm_min:
        tp.P._SM_MIN = A.sm_min
    print(f"softmax cubin gate: rows of {tp.P._SM_MIN}..{tp.P._SM_MAX - 1} keys", flush=True)
    args = inputs(torch.device(DEVS[0]))
    if A.dump:   # same seed -> same inputs and weights in every run; one block from them, before anything else
        out = tp.block(0, {**args, "img": (args["img"][0].clone(), args["img"][1].clone())}, {"original_block": None},
                       MODULE)["img"]
        torch.save({"in": [t.cpu() for t in args["img"]], "out": [t.cpu() for t in out]}, A.dump)
        print(f"saved one block's output to {A.dump}", flush=True)
        tp._last = None
    extra = {"original_block": None}
    devs = [torch.device(d) for d in DEVS]

    def sync():
        for d in devs:
            torch.cuda.synchronize(d)

    tp.block(0, args, extra, MODULE)       # warm-up: cuBLAS handles, the softmax cubin, NCCL comms
    sync()
    peak = [torch.cuda.max_memory_allocated(d) / 2**30 for d in devs]
    t0 = time.time()
    for _ in range(A.iters):
        tp.block(0, args, extra, MODULE)
    sync()
    wall = (time.time() - t0) / A.iters
    print(f"wall: {wall * 1e3:.0f} ms per block (mean of {A.iters}); x48 blocks = {wall * 48:.1f} s per step; "
          f"peak alloc {['%.2f GiB' % p for p in peak]}", flush=True)
    if A.no_profile or A.overlap:   # the labelled copies below do not follow the comm stream
        return

    # ---- labelled run: CUDA event pairs on each card's stream (all work per card is on its default stream) ----
    sizes, recs = [], []           # recs: (label, device index, start event, end event)
    ctx = ["other"]                # which sub-layer the current call belongs to
    lin0, ar0, attn0, ff0 = tp._lin, tp.comm.all_reduce, tp._attention, tp._ff

    def rng(label, dev_list):
        class R:
            def __enter__(self):
                self.ev = []
                for d in dev_list:
                    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    e0.record(torch.cuda.current_stream(d))
                    self.ev.append((d, e0, e1))

            def __exit__(self, *x):
                for d, e0, e1 in self.ev:
                    e1.record(torch.cuda.current_stream(d))
                    recs.append((label, d.index, e0, e1))
        return R()

    def lin(x, sh, bias=None, partial=False, **kw):
        k = x.shape[-1]
        m = x.numel() // k
        if tp.lin8 and isinstance(sh, tpm._I8) and m >= tpm.MIN_M and x.is_cuda:
            with rng(ctx[0] + ".lin.int8", [x.device]):
                return lin0(x, sh, bias, partial, **kw)
        if not (tp.lin16 and m >= tpm.MIN_M and x.is_cuda) or kw.get("out") is not None:
            with rng(ctx[0] + ".lin32", [x.device]):
                return lin0(x, sh, bias, partial, **kw)
        with rng(ctx[0] + ".lin.dequant", [x.device]):
            wt = sh.w16().t().contiguous()
        n = wt.shape[1]
        with rng(ctx[0] + ".lin.cast", [x.device]):
            x2 = x.reshape(m, k).half().contiguous()
        y = torch.empty(m, n, device=x.device, dtype=torch.float16)
        with rng(ctx[0] + ".lin.gemm", [x.device]):
            tp.P._gemm(0, 0, n, m, k, 1.0, wt.data_ptr(), n, 0, x2.data_ptr(), k, 0, y.data_ptr(), n, 0, 1)
        del wt, x2
        if not (partial and tp.reduce16):
            with rng(ctx[0] + ".lin.cast", [x.device]):
                y = y.float()
                if bias is not None:
                    y += bias
        return y.view(*x.shape[:-1], y.shape[-1])

    def all_reduce(parts):
        sizes.append((tuple(parts[0].shape), parts[0].dtype))
        with rng(ctx[0] + ".allreduce", [p.device for p in parts]):
            return ar0(parts)

    def attention(i, name, *a, **kw):
        ctx[0] = "vself" if name == "attn1" else ("text" if name in ("attn2", "audio_attn2") else
                                                   ("aself" if name == "audio_attn1" else "avcross"))
        with rng(ctx[0] + ".total", devs):
            r = attn0(i, name, *a, **kw)
        ctx[0] = "other"
        return r

    def ff(i, name, xs, **kw):
        ctx[0] = "vff" if name == "ff" else "aff"
        with rng(ctx[0] + ".total", devs):
            r = ff0(i, name, xs, **kw)
        ctx[0] = "other"
        return r

    def labelled_attn_chunks(q, k, v, out):
        P = tp.P
        h, s, d = q.shape
        n = k.shape[1]
        e = 2
        sq, tq, sk, tk, sv, tv = q.stride(0), q.stride(1), k.stride(0), k.stride(1), v.stride(0), v.stride(1)
        mq, hg, kc = min(P.GEMM_MQ, s), P.GEMM_HG, P.GEMM_KC
        nc, tail = divmod(n, kc)
        sc = torch.empty(hg * mq * n, device=q.device, dtype=torch.float16)
        part = torch.empty(nc + (1 if tail else 0), mq, d, device=q.device, dtype=torch.float16)
        dl = [q.device]
        c = ctx[0]
        for q0 in range(0, s, mq):
            m = min(mq, s - q0)
            for h0 in range(0, h, hg):
                g = min(hg, h - h0)
                with rng(c + ".att.qk", dl):
                    P._gemm(1, 0, n, m, d, 1.0, k.data_ptr() + h0 * sk * e, tk, sk,
                            q.data_ptr() + (q0 * tq + h0 * sq) * e, tq, sq, sc.data_ptr(), n, m * n, g)
                with rng(c + ".att.softmax", dl):
                    p = P.softmax_(sc[:g * m * n].view(g, m, n))
                for j in range(g):
                    hd, pp = h0 + j, p.data_ptr() + j * m * n * e
                    with rng(c + ".att.pv", dl):
                        if nc:
                            P._gemm(0, 0, d, m, kc, 1.0, v.data_ptr() + hd * sv * e, tv, kc * tv,
                                    pp, n, kc, part.data_ptr(), d, mq * d, nc)
                        if tail:
                            P._gemm(0, 0, d, m, tail, 1.0, v.data_ptr() + (nc * kc * tv + hd * sv) * e, tv, 0,
                                    pp + nc * kc * e, n, 0, part[nc].data_ptr(), d, 0, 1)
                    with rng(c + ".att.pvsum", dl):
                        out[q0:q0 + m, hd] = torch.sum(part[:, :m], dim=0, dtype=torch.float32)
            yield

    sdpa0 = tpm._sdpa_chunks

    def labelled_sdpa_chunks(q, k, v, out, mq, scale):
        g, c = sdpa0(q, k, v, out, mq, scale), ctx[0]
        while True:
            with rng(c + ".att.sdpa", [q.device]):
                r = next(g, StopIteration)
            if r is StopIteration:
                return
            yield

    tp._lin, tp.comm.all_reduce, tp._attention, tp._ff = lin, all_reduce, attention, ff
    att0 = tp.T._attn_chunks
    tp.T._attn_chunks = labelled_attn_chunks
    tpm._sdpa_chunks = labelled_sdpa_chunks
    sync()
    t0 = time.time()
    with rng("block", devs):
        for _ in range(A.iters):
            tp.block(0, args, extra, MODULE)
    sync()
    wall_l = (time.time() - t0) / A.iters
    tp.T._attn_chunks = att0
    tpm._sdpa_chunks = sdpa0
    tp._lin, tp.comm.all_reduce, tp._attention, tp._ff = lin0, ar0, attn0, ff0
    n_ar = len(sizes) // A.iters
    sizes = sizes[:n_ar]
    tot = collections.defaultdict(float)     # (label, device) -> ms over all iters
    for lab, d, e0, e1 in recs:
        tot[(lab, d)] += e0.elapsed_time(e1)
    nd, it = len(devs), A.iters
    get = lambda lab, k: tot[(lab, k)] / it   # noqa: E731
    labs = sorted({lab for lab, _ in tot})
    print(f"\nlabelled run: {wall_l * 1e3:.0f} ms per block (event overhead {100 * (wall_l / wall - 1):.1f}%)")
    print("GPU-stream time per block (ms), per card; *.total includes the leaves under it:")
    for lab in labs:
        print(f"  {lab:24s} " + "  ".join(f"cuda:{k} {get(lab, k):7.1f}" for k in range(nd)))
    # roll-up like the 4-card table
    groups = collections.OrderedDict()
    for k in range(nd):
        g = groups.setdefault(k, collections.Counter())
        for lab in labs:
            v = get(lab, k)
            if lab.endswith(".total") or lab == "block":
                continue
            part = lab.split(".", 1)[1]
            if part.startswith("lin"):
                g["linears: " + part] += v
            elif part.startswith("att."):
                g[("video self-attn " if lab.startswith("vself") else "other attn ") + part] += v
            elif part == "allreduce":
                g["all-reduces"] += v
        g["rest (norms, rope, adaLN, gates, casts, Python gaps)"] = get("block", k) - sum(g.values())
    print("\nroll-up per card (ms per block):")
    keys = list(groups[0].keys())
    for key in keys:
        print(f"  {key:55s} " + "  ".join(f"{groups[k][key]:7.1f}" for k in range(nd)))
    print(f"  {'block':55s} " + "  ".join(f"{get('block', k):7.1f}" for k in range(nd)))

    # ---- all-reduces alone ----
    print(f"\n{n_ar} all-reduces per block:")
    tot = 0.0
    agg = collections.Counter()
    for shp, dt in sizes:
        agg[(shp, dt)] += 1
    for (shp, dt), cnt in agg.items():
        parts = [torch.zeros(shp, dtype=dt, device=d) for d in devs]
        for _ in range(3):
            ar0(parts)
        sync()
        t0 = time.time()
        r = 10
        for _ in range(r):
            ar0(parts)
        sync()
        t = (time.time() - t0) / r
        nb = parts[0].numel() * parts[0].element_size()
        tot += t * cnt
        print(f"  {cnt} x {list(shp)} {str(dt)[6:]} ({nb / 2**20:.1f} MiB): {t * 1e3:.1f} ms each "
              f"({nb / t / 1e9:.2f} GB/s algbw)")
    print(f"  all-reduces alone: {tot * 1e3:.0f} ms per block")
    tp.release()


if __name__ == "__main__":
    main()
