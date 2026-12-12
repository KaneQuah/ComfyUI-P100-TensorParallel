"""MiniMax H3's DiT split across several GPUs by tensor parallelism (Megatron-style, one process, NCCL all-reduce).

On one 16 GB Pascal card a 5 s 768x1344 clip spends ~470 s per sampling step even with p100_h3_precision's fast
path, while the other cards idle.  Attention alone is ~63% of a step and splits perfectly by heads, so the whole
block is split Megatron-style:

  qkv_proj  column-split by heads: card k computes q/k/v for heads [k*H/n, (k+1)*H/n)   (56 heads -> 14 per card)
  attention local to each card (gemm16 = p100_h3_precision's cuBLAS COMPUTE_16F attention, issued round-robin)
  out_proj  row-split over the same heads -> partial [S, hidden] per card -> NCCL all-reduce (sum)
  fc1       column-split: card k takes gate AND up rows [k*F/n, (k+1)*F/n)   (swiglu stays local)
  fc2       row-split -> partial -> all-reduce
  norms, adaLN modulation and the gated residual adds run replicated on every card (fp32 stream, as the
  precision node).  The residual stream lives on every card between blocks; card 0's copy is what the model sees.

Weights: each card keeps only its shard, in the checkpoint's own fp8 (~5.2 GiB per card for 4 cards), read straight
from the safetensors file (so ComfyUI's copy of the blocks is never needed on a GPU; give the loader a small GPU
allocation).  LoRA patches are kept as low-rank factors sliced the same way (column-split layers: the up rows;
row-split layers: the down columns) and merged in fp32 per use: W = fp8 * scale + sum(coef * up @ down), the same
math as ComfyUI's lowvram LoRA path.  Only plain LoRA adapters are supported; anything else raises.

Correctness (tests/gpu_test_h3_tp.py, real fp8 weights + a LoRA, blocks 0 and 49): fp32 mode within 2e-6 of H3's
own DiTBlock (only summation order differs); fast mode within 8e-5 of the single-card fast path.
Tried and dropped: all-reducing each finished row chunk on side streams while the next chunk computes saved only
~4% per block (NCCL's kernels compete with the GEMMs for SMs and memory bandwidth).
skip_blocks (default, without_blocks): the sampler gets a copy of the model without the 50 blocks (~3 GiB instead
of ~21), so the loader never moves them to a card and back.

Graph: UNET loader (small GPU allocation) -> LoRA -> this node -> guider.  Shards are built at the first block of a
sampling run (other models on the TP devices are unloaded first) and freed when sampling ends (ON_CLEANUP), so the
VAE and text encoder get their memory back.  Measured numbers: docs/results.md.
Opt-in: nothing changes unless a graph uses it.
"""
import contextlib
import copy
import importlib.util
import logging
import os
import sys
import threading
import time
import uuid

import torch
import torch.cuda.nccl as nccl
import torch.nn.functional as F

import comfy.model_management as mm
import comfy.ops
import comfy.patcher_extension
import comfy.quant_ops
import comfy.rmsnorm
from comfy.ldm.minimax import model as h3

try:
    import folder_paths
except ImportError:   # standalone tests
    folder_paths = None


def _precision():
    """p100_h3_precision provides _gemm (cuBLAS 16F) and the GEMM attention tuning constants."""
    mod = sys.modules.get("p100_h3_precision")
    if mod is None or not hasattr(mod, "_gemm"):
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "p100_h3_precision.py")
        spec = importlib.util.spec_from_file_location("p100_h3_precision", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        sys.modules["p100_h3_precision"] = mod
    return mod


P = _precision()
LINEARS = ("attn.qkv_proj", "attn.out_proj", "mlp.fc1", "mlp.fc2")
STATS = {"steps": 0, "retry32": 0, "build_s": 0.0}


def without_blocks(patcher, attr):
    """A clone of `patcher` over a copy of its model whose diffusion_model.<attr> blocks are empty modules, for a TP
    node that reads every block weight straight from the file.  The loader then moves and LoRA-patches only the rest
    of the DiT instead of copying all of it to the compute card and back to host RAM (DisTorch2 patches each module
    on the compute device first).  Only the modules on the path to the blocks are copied: everything else is shared,
    and the original patcher's model keeps its blocks.  Block patches are dropped from the clone (the TP node takes
    them from the original).  Calling a stub block raises."""
    base = patcher.model
    dm = copy.copy(base.diffusion_model)
    dm._modules = type(dm._modules)(dm._modules)
    setattr(dm, attr, torch.nn.ModuleList(torch.nn.Module() for _ in getattr(base.diffusion_model, attr)))
    skel = copy.copy(base)
    skel._modules = type(skel._modules)(skel._modules)
    skel.diffusion_model = dm
    m = patcher.clone(model_override=(skel, ({}, {}, {}, set())))
    pre = f"diffusion_model.{attr}."
    m.patches = {k: v for k, v in m.patches.items() if not k.startswith(pre)}
    m.patches_uuid = uuid.uuid4()
    m.size = mm.module_size(skel)
    return m


def _fp8_to_f32(q):
    try:
        return q.to(torch.float32)
    except (RuntimeError, TypeError):   # no fp8 conversion kernel: 256-entry lookup table
        lut = torch.arange(256, dtype=torch.uint8).view(torch.float8_e4m3fn).to(torch.float32).to(q.device)
        return lut[q.view(torch.uint8).int()]


class _Shard:
    """One linear's slice on one card: fp8 data, per-tensor scale, LoRA factors [(up, down, coef)]."""
    __slots__ = ("q", "scale", "lora")

    def __init__(self, q, scale, lora):
        self.q, self.scale, self.lora = q, scale, lora

    def weight(self):
        w = _fp8_to_f32(self.q).mul_(self.scale)
        for up, down, coef in self.lora:
            w.addmm_(up.float(), down.float(), alpha=coef)
        return w

    def nbytes(self):
        return self.q.numel() * self.q.element_size() + sum(
            u.numel() * u.element_size() + d.numel() * d.element_size() for u, d, _ in self.lora)


def _lora_factors(patches, key):
    """[(up [out, r], down [r, in], coef)] for plain LoRA patches on `key`; raises on anything else."""
    out = []
    for p in patches.get(key, []):
        strength, adapter, strength_model, offset, function = p[:5]
        w = getattr(adapter, "weights", None)
        if getattr(adapter, "name", None) != "lora" or w is None or offset is not None or function is not None \
                or strength_model != 1.0 or w[3] is not None or w[4] is not None or w[5] is not None:
            raise ValueError(f"MiniMaxH3TensorParallel supports plain LoRA only; unsupported patch on {key}")
        up, down, alpha = w[0], w[1], w[2]
        coef = float(strength) * (float(alpha) / down.shape[0] if alpha is not None else 1.0)
        out.append((up, down, coef))
    return out


def _w16t(w32):
    """fp32 [N, K] weight -> fp16 [K, N] contiguous, the layout p100_h3_precision._linear16 feeds cuBLAS."""
    return w32.half().t().contiguous()


def _lin16(x, wt, flag):
    """fp32 x [m, k] @ W^T through cuBLAS COMPUTE_16F (wt = _w16t(W)); fp32 out; flag |= any non-finite."""
    m, k = x.shape
    n = wt.shape[1]
    x2 = x.half()
    y = torch.empty(m, n, device=x.device, dtype=torch.float16)
    P._gemm(0, 0, n, m, k, 1.0, wt.data_ptr(), n, 0, x2.data_ptr(), k, 0, y.data_ptr(), n, 0, 1)
    del x2
    flag.logical_or_(~torch.isfinite(y).all())
    return y.float()


def _attn_chunks(q, k, v, out):
    """p100_h3_precision.gemm_attention's body as a generator that yields after every query chunk, so one Python
    thread can keep four cards busy (the caller wraps each next() in that card's device context).
    q (pre-scaled by 1/sqrt(D)), k, v: fp16 [H, S, D] with contiguous last dim; out: fp16 [S, H, D]."""
    h, s, d = q.shape
    n = k.shape[1]
    e = 2
    sq, tq, sk, tk, sv, tv = q.stride(0), q.stride(1), k.stride(0), k.stride(1), v.stride(0), v.stride(1)
    mq, hg, kc = min(P.GEMM_MQ, s), P.GEMM_HG, P.GEMM_KC
    nc, tail = divmod(n, kc)
    sc = torch.empty(hg * mq * n, device=q.device, dtype=torch.float16)
    part = torch.empty(nc + (1 if tail else 0), mq, d, device=q.device, dtype=torch.float16)
    for q0 in range(0, s, mq):
        m = min(mq, s - q0)
        for h0 in range(0, h, hg):
            g = min(hg, h - h0)
            P._gemm(1, 0, n, m, d, 1.0, k.data_ptr() + h0 * sk * e, tk, sk,
                    q.data_ptr() + (q0 * tq + h0 * sq) * e, tq, sq, sc.data_ptr(), n, m * n, g)
            p = P.softmax_(sc[:g * m * n].view(g, m, n))   # in place (bit-identical to torch.softmax from 24512 keys)
            for j in range(g):
                hd, pp = h0 + j, p.data_ptr() + j * m * n * e
                if nc:
                    P._gemm(0, 0, d, m, kc, 1.0, v.data_ptr() + hd * sv * e, tv, kc * tv,
                            pp, n, kc, part.data_ptr(), d, mq * d, nc)
                if tail:
                    P._gemm(0, 0, d, m, tail, 1.0, v.data_ptr() + (nc * kc * tv + hd * sv) * e, tv, 0,
                            pp + nc * kc * e, n, 0, part[nc].data_ptr(), d, 0, 1)
                out[q0:q0 + m, hd] = torch.sum(part[:, :m], dim=0, dtype=torch.float32)
        yield


class H3TensorParallel:
    def __init__(self, path, devices, patches, *, heads=56, head_dim=128, ffn=14336, hidden=5376, eps=1e-5,
                 qk_eps=1e-5, apply_silu=False, linear16=True, attention="gemm16", mlp_chunks=2, blocks=None,
                 keep_model=None):
        self.path, self.devs = path, [torch.device(d) for d in devices]
        self.n = len(self.devs)
        if heads % self.n or ffn % self.n:
            raise ValueError(f"{heads} heads / {ffn} ffn do not split over {self.n} devices")
        self.patches = patches
        self.heads, self.hd, self.ffn, self.hidden = heads, head_dim, ffn, hidden
        self.eps, self.qk_eps, self.apply_silu = eps, qk_eps, apply_silu
        self.lin16, self.attention, self.mlp_chunks = linear16, attention, max(1, mlp_chunks)
        self.block_ids = blocks
        self.keep_model = keep_model
        self.shards = None          # {block: [per-card dict]}
        self._last = None           # card 0's stream copy returned by the previous block
        self._t_step = None

    # ---------- build / release ----------
    def _make_room(self, need):
        if self.keep_model is None:
            return
        keep = [lm for lm in mm.current_loaded_models if getattr(lm.model, "model", None) is self.keep_model]
        for d in self.devs:
            mm.free_memory(need, d, keep_loaded=keep)
        mm.soft_empty_cache()

    def _card_block(self, f, i, k, dev, pinned):
        """Block i's shard for card k (f: an open safe_open of the unet file).  Returns (dict, shard bytes)."""
        n, hl, fl = self.n, self.heads // self.n, self.ffn // self.n
        inner = self.heads * self.hd

        def scale(name):
            return float(f.get_tensor(name + ".weight_scale").item())

        def up(t):   # host -> card; pinned: one staging copy, then an async copy (synchronised per block)
            return t.pin_memory().to(dev, non_blocking=True) if pinned else t.to(dev, non_blocking=True)

        pre = f"blocks.{i}."
        small = {"n1": f.get_tensor(pre + "norm1.weight"), "n2": f.get_tensor(pre + "norm2.weight"),
                 "qn": f.get_tensor(pre + "attn.q_norm.weight"), "kn": f.get_tensor(pre + "attn.k_norm.weight"),
                 "aw": f.get_tensor(pre + "adaln_proj.linear.weight"),
                 "ab": f.get_tensor(pre + "adaln_proj.linear.bias")}
        sl = {name: f.get_slice(pre + name + ".weight") for name in LINEARS}
        lo = {name: _lora_factors(self.patches, f"diffusion_model.{pre}{name}.weight") for name in LINEARS}
        hq = slice(k * hl * self.hd, (k + 1) * hl * self.hd)
        rows_qkv = [slice(p * inner + hq.start, p * inner + hq.stop) for p in range(3)]
        fk = slice(k * fl, (k + 1) * fl)
        rows_fc1 = [fk, slice(self.ffn + fk.start, self.ffn + fk.stop)]
        d, nbytes = {}, 0
        for name, rows, cols in (("attn.qkv_proj", rows_qkv, None), ("attn.out_proj", None, hq),
                                 ("mlp.fc1", rows_fc1, None), ("mlp.fc2", None, fk)):
            if rows is not None:
                q = torch.cat([sl[name][r] for r in rows])
                lora = [(up(torch.cat([u[r] for r in rows])), up(dn), c) for u, dn, c in lo[name]]
            else:
                q = sl[name][:, cols]
                lora = [(up(u), up(dn[:, cols].contiguous()), c) for u, dn, c in lo[name]]
            sh = _Shard(up(q.contiguous()), scale(pre + name), lora)
            nbytes += sh.nbytes()
            d[name] = sh
        for key, t in small.items():
            d[key] = t.to(dev, torch.float32) if key not in ("qn", "kn") else t.to(dev)
        return d, nbytes

    def build(self, nblocks=50, threads=True, pinned=False):
        """Shards for every block on every card.  threads: one builder per card (its own safe_open), so the file
        reads, slicing and host->GPU copies of the four cards overlap; False = one thread, card by card.  pinned:
        stage each slice in pinned memory and copy asynchronously.  Same bytes either way (pinned buys nothing when
        the host link is the bottleneck, so it is off by default)."""
        from safetensors import safe_open
        t0 = time.time()
        self._make_room(12 << 30)
        room_s = time.time() - t0
        n = self.n
        ids = list(self.block_ids if self.block_ids is not None else range(nblocks))
        cards, tot = [{} for _ in range(n)], [0] * n

        def card(k):
            dev = self.devs[k]
            on_card = torch.cuda.device(dev) if dev.type == "cuda" else contextlib.nullcontext()
            with on_card, safe_open(self.path, framework="pt", device="cpu") as f:
                for i in ids:
                    cards[k][i], b = self._card_block(f, i, k, dev, pinned and dev.type == "cuda")
                    tot[k] += b
                    if dev.type == "cuda":
                        torch.cuda.current_stream(dev).synchronize()

        if threads and n > 1:
            errors = []

            def run(k):
                try:
                    card(k)
                except BaseException as e:  # noqa: BLE001 - re-raised below in the caller's thread
                    errors.append(e)
            workers = [threading.Thread(target=run, args=(k,), daemon=True) for k in range(n)]
            for w in workers:
                w.start()
            for w in workers:
                w.join()
            if errors:
                raise errors[0]
        else:
            for k in range(n):
                card(k)
        self.shards = {i: [cards[k][i] for k in range(n)] for i in ids}
        STATS["build_s"] = time.time() - t0
        STATS["room_s"] = room_s
        logging.info("[p100_h3_tp] built %d blocks over %s in %.1f s (%.1f s of it freeing the cards; threads=%s "
                     "pinned=%s); shard bytes per card %s", len(ids), ",".join(map(str, self.devs)), STATS["build_s"],
                     room_s, threads, pinned,
                     [f"{b / 2**30:.2f} GiB" for b in tot])

    def release(self, *_):
        if self.shards is None:
            return
        self.shards, self._last, self._xs, self._fwd = None, None, None, None
        mm.soft_empty_cache()
        logging.info("[p100_h3_tp] released shards after %d steps (16F retries %d)", STATS["steps"], STATS["retry32"])

    # ---------- per forward ----------
    def _begin(self, x0, args):
        x0 = x0 if x0.dtype == torch.float32 and x0.is_contiguous() else x0.float().contiguous()
        xs = [x0] + [torch.empty_like(x0, device=d) for d in self.devs[1:]]
        nccl.broadcast(xs, root=0)
        t_emb, rope = args["t_emb"].float(), args["rope_freqs"]
        if rope is None:
            raise ValueError("MiniMaxH3TensorParallel needs H3's rope table")
        fwd = []
        for d in self.devs:
            segs = [(a, b, r.to(d) if torch.is_tensor(r) else r) for a, b, r in args["mod_segments"]]
            fwd.append({"t": t_emb.to(d), "rope": rope.float().to(d), "seg": segs})
        self._xs, self._fwd = xs, fwd
        now = time.time()
        if self._t_step is not None:
            logging.info("[p100_h3_tp] forward %d: %.1f s", STATS["steps"], now - self._t_step)
        self._t_step = now
        STATS["steps"] += 1

    def _mods(self, sd, fw):
        t = F.silu(fw["t"]) if self.apply_silu else fw["t"]
        x = F.linear(t, sd["aw"], sd["ab"])
        return x.view(x.shape[0] * 3, 6 * self.hidden).chunk(6, dim=-1)

    def _attn_half(self, i, mods, lin16):
        hl = self.heads // self.n
        w = hl * self.hd
        flags, outs, gens, parts = [], [], [], []
        for k, d in enumerate(self.devs):
            with torch.cuda.device(d):
                sd, fw, x = self.shards[i][k], self._fwd[k], self._xs[k]
                s_msa, c_msa = mods[k][0], mods[k][1]
                h = h3._mod_scale_shift(comfy.rmsnorm.rms_norm(x, sd["n1"], self.eps), s_msa, c_msa, fw["seg"])
                flag = torch.zeros((), dtype=torch.bool, device=d)
                wq = sd["attn.qkv_proj"].weight()
                if lin16:
                    wt = _w16t(wq)
                    del wq
                    qkv = _lin16(h, wt, flag)
                    del wt
                else:
                    qkv = F.linear(h, wq)
                    del wq
                del h
                s = qkv.shape[0]
                q, kk = qkv[:, :w].view(1, s, hl, self.hd), qkv[:, w:2 * w].view(1, s, hl, self.hd)
                comfy.quant_ops.ck.rms_rope_split_half_(q, kk, fw["rope"], sd["qn"], sd["kn"], epsilon=self.qk_eps,
                                                        rot_dim=fw["rope"].shape[-3] * 2)
                if self.attention == "sdpa":   # fp32 reference path (tests)
                    qh, kh, vh = (qkv[:, j * w:(j + 1) * w].view(s, hl, self.hd).transpose(0, 1).unsqueeze(0)
                                  for j in range(3))
                    o = F.scaled_dot_product_attention(qh, kh, vh)[0].transpose(0, 1).reshape(s, w)
                    outs.append(o)
                    gens.append(None)
                else:
                    q16 = (qkv[:, :w] * self.hd ** -0.5).half().view(s, hl, self.hd).transpose(0, 1)
                    k16 = qkv[:, w:2 * w].half().view(s, hl, self.hd).transpose(0, 1)
                    v16 = qkv[:, 2 * w:].half().view(s, hl, self.hd).transpose(0, 1)
                    o = torch.empty(s, hl, self.hd, device=d, dtype=torch.float16)
                    outs.append(o)
                    gens.append(_attn_chunks(q16, k16, v16, o))
                del qkv, q, kk
                flags.append(flag)
        live = [k for k, g in enumerate(gens) if g is not None]
        while live:                      # round-robin: one query chunk per card per turn
            for k in list(live):
                with torch.cuda.device(self.devs[k]):
                    try:
                        next(gens[k])
                    except StopIteration:
                        live.remove(k)
        gens = None
        for k, d in enumerate(self.devs):
            with torch.cuda.device(d):
                wo = self.shards[i][k]["attn.out_proj"].weight()
                o = outs[k]
                parts.append(F.linear(o.reshape(o.shape[0], w).float(), wo))
                del wo
        outs = None
        nccl.all_reduce(parts)
        return parts, flags

    def _mlp_half(self, i, mods, lin16):
        flags, w1s, w2s, hs, parts = [], [], [], [], []
        for k, d in enumerate(self.devs):
            with torch.cuda.device(d):
                sd, fw, x = self.shards[i][k], self._fwd[k], self._xs[k]
                hs.append(h3._mod_scale_shift(comfy.rmsnorm.rms_norm(x, sd["n2"], self.eps), mods[k][3], mods[k][4],
                                              fw["seg"]))
                w1 = sd["mlp.fc1"].weight()
                w1s.append(_w16t(w1) if lin16 else w1)
                del w1
                w2s.append(sd["mlp.fc2"].weight())
                parts.append(torch.empty_like(x))
                flags.append(torch.zeros((), dtype=torch.bool, device=d))
        s = hs[0].shape[0]
        step = -(-s // self.mlp_chunks)
        for a in range(0, s, step):
            b = min(s, a + step)
            for k, d in enumerate(self.devs):
                with torch.cuda.device(d):
                    hc = hs[k][a:b]
                    u = _lin16(hc, w1s[k], flags[k]) if lin16 else F.linear(hc, w1s[k])
                    u = comfy.ops._swiglu_eager(u)
                    torch.matmul(u, w2s[k].t(), out=parts[k][a:b])
                    del u
        del hs, w1s, w2s
        nccl.all_reduce(parts)
        return parts, flags

    def block(self, i, x0, args):
        if self.shards is None:
            self.build()
        if i == min(self.shards) or x0 is not self._last:
            self._begin(x0, args)
        mods = []
        for k, d in enumerate(self.devs):
            with torch.cuda.device(d):
                mods.append(self._mods(self.shards[i][k], self._fwd[k]))
        for half, gate_idx in ((self._attn_half, 2), (self._mlp_half, 5)):
            parts, flags = half(i, mods, self.lin16)
            if self.lin16 and any(bool(f) for f in flags):     # one sync per half; 16F overflow -> redo in fp32
                STATS["retry32"] += 1
                logging.warning("[p100_h3_tp] block %d %s: 16F overflow, recomputing in fp32", i, half.__name__)
                parts, flags = half(i, mods, False)
            for k, d in enumerate(self.devs):
                with torch.cuda.device(d):
                    h3._mod_gate(self._xs[k], mods[k][gate_idx], parts[k], self._fwd[k]["seg"])
            del parts
        self._last = self._xs[0]
        return self._last

    def patch(self, i):
        def run(args, extra):
            return {"img": self.block(i, args["img"], args)}
        return run


class MiniMaxH3TensorParallel:
    @classmethod
    def INPUT_TYPES(cls):
        names = folder_paths.get_filename_list("diffusion_models") if folder_paths else []
        return {"required": {
            "model": ("MODEL",),
            "unet_name": (names,),
            "devices": ("STRING", {"default": "cuda:0,cuda:1,cuda:2,cuda:3"}),
            "linear16": (["qkv_fc1", "off"], {"default": "qkv_fc1"}),
            "attention": (["gemm16", "sdpa"], {"default": "gemm16"}),
            "mlp_chunks": ("INT", {"default": 2, "min": 1, "max": 64}),
        }, "optional": {
            # True: the sampler gets a copy of the model without the 50 blocks (without_blocks), so the loader never
            # copies their ~18 GB to a card and back to RAM.  False: the stock model, blocks loaded but unused.
            "skip_blocks": ("BOOLEAN", {"default": True}),
        }}

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "apply"
    CATEGORY = "advanced/model"
    DESCRIPTION = "MiniMax H3 DiT split over several GPUs by heads/ffn (tensor parallel, NCCL all-reduce)."

    def apply(self, model, unet_name, devices, linear16, attention, mlp_chunks, skip_blocks=True):
        dm = model.get_model_object("diffusion_model")
        if not isinstance(dm, h3.MiniMaxH3Model):
            raise ValueError("MiniMaxH3TensorParallel needs a MiniMax H3 model")
        b0 = dm.blocks[0]
        m = without_blocks(model, "blocks") if skip_blocks else model.clone()
        tp = H3TensorParallel(folder_paths.get_full_path_or_raise("diffusion_models", unet_name),
                              [d.strip() for d in devices.split(",") if d.strip()], dict(model.patches),
                              heads=b0.attn.heads, head_dim=b0.attn.head_dim, ffn=b0.mlp.fc2.in_features,
                              hidden=dm.hidden_size, eps=b0.norm1.eps, qk_eps=b0.attn.q_norm.eps,
                              apply_silu=b0.adaln_proj.apply_silu, linear16=linear16 == "qkv_fc1",
                              attention=attention, mlp_chunks=mlp_chunks, keep_model=m.model)
        for i in range(len(dm.blocks)):
            m.set_model_patch_replace(tp.patch(i), "dit", "double_block", i)
        m.add_callback(comfy.patcher_extension.CallbacksMP.ON_CLEANUP, tp.release)
        logging.info("[p100_h3_tp] devices=%s linear16=%s attention=%s mlp_chunks=%d skip_blocks=%s (sampler's model "
                     "%.2f GiB)", devices, linear16, attention, mlp_chunks, skip_blocks, m.model_size() / 2**30)
        return (m,)


NODE_CLASS_MAPPINGS = {"MiniMaxH3TensorParallel": MiniMaxH3TensorParallel}
NODE_DISPLAY_NAME_MAPPINGS = {"MiniMaxH3TensorParallel": "MiniMax H3 Tensor Parallel (multi-GPU)"}
