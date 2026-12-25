"""LTX-2.x audio-video DiT split across several GPUs by tensor parallelism (Megatron-style, one process, NCCL).

Every sub-layer of LTX's BasicAVTransformerBlock is split over the cards:

  each CrossAttention (video self, video-text, audio self, audio-text, audio->video, video->audio):
      to_q/to_k/to_v/to_gate_logits column-split by heads (32 heads -> 8 per card), attention local to each card,
      to_out row-split -> partial -> NCCL all-reduce; q_norm/k_norm span ALL heads, so their sum of squares is
      all-reduced first (a [tokens, 1] tensor)
  each FeedForward (video 4096->16384->4096, audio 2048->8192->2048): proj column-split, net.2 row-split -> all-reduce
  adaLN modulation, norms, gates and residual adds run replicated on every card (fp32 stream, as stock); card 0's
  copy of (vx, ax) is what the model sees.

Numerics (the fast path on Pascal, which has no bf16 and where torch never uses cuBLAS COMPUTE_16F):
  linears   linear16 on: an fp32 linear with >= 256 rows runs as a cuBLAS COMPUTE_16F GEMM on fp16 copies, the
            result cast to fp32, then + bias; fewer rows stay fp32.  Weights are the GGUF's Q8_0 dequantized exactly
            as ComfyUI-GGUF does it (fp16 product of the block scale and the int8s).  linear16="auto" follows the
            mode file named by LTX_FP16_MODE_FILE (tools/ltx_fp16_hook.py), so the hook and this node never
            disagree; with no mode file configured, auto means on.
  attention p100_h3_precision.gemm_attention: unmasked batch-1 attention as 16F GEMMs, q pre-scaled before the fp16
            cast; masked calls go to the stock kernel with the graph's transformer_options.  attention="sdpa16":
            the same calls in the same query chunks through torch's memory-efficient SDPA on fp16 q/k/v (fp32
            softmax inside the kernel; the score matrix is never written).  On a T10 that is 23-44% faster than
            gemm16 and ~20x more accurate; on a P100 (no tensor cores) gemm16 stays the choice.
  int8      int8="on" (Turing, sm_75: T10 / T4): the video-side linears keep their weights as int8 with one scale
            per output channel (requantized once from the Q8_0 shard at build) and run on int8 tensor cores
            (t10_int8.py: CUTLASS GEMM, int32 sums, per-token activation scales applied in the epilogue, fp16 store).
            Linears named in int8_skip (default attn2.to_q, whose text-attention queries have outlier channels:
            0.16 relative error in int8 against 0.002 in 16F) and the audio-side ones keep their Q8_0 shard and the
            16F / fp32 path.  Measured error per linear on real activations: 0.009-0.04 (16F: 0.001-0.003).
Row-split partials of 16F linears are all-reduced in fp16 (reduce16): the single-card GEMM already accumulates the
whole K in fp16, and this halves the traffic.  Summation order differs from one card, so outputs match to rounding,
not bit for bit (tests/test_ltx_tp_cpu.py checks the split math in fp32 on CPU; check_blocks compares in a real run).
overlap_comm: every NCCL call goes through one comm stream per card, and the attention out projections (per query
chunk) and FFN down projection (per row chunk) are all-reduced chunk by chunk while the next chunk computes.  Same
values as without it; ~8% off a stage-2 block on two cards behind the chipset (docs/results.md).

Weights: each card keeps only its shard in the GGUF's own Q8_0 (~4.6 GiB per card for 4 cards), read straight from
the file, so the GGUF loader needs only a small GPU allocation.  LoRA/weight patches on the blocks are not supported
(raises).  Shards are built at the first block and kept for both sampling stages; release="at_decode" leaves them
until VAEDecodeTiledMultiGPU (p100_vae_parallel.py) calls release_all(), "after_sampling" frees them at ON_CLEANUP.
Unsupported block features (STG, guide masks, training) fall back to ComfyUI's own block for that call (not
possible with skip_blocks, which then raises).
skip_blocks (default, p100_h3_tp.without_blocks): the sampler gets a copy of the model without the 48 blocks, so the
loader never moves their ~18 GB to a card and back.  With check_blocks set it is ignored (the check runs ComfyUI's
own block).
Measured numbers: docs/results.md.  Opt-in: nothing changes unless a graph uses the node.
"""
import contextlib
import functools
import importlib.util
import logging
import mmap
import os
import sys
import threading
import time

import numpy as np
import torch
import torch.nn.functional as F

import comfy.ldm.common_dit
import comfy.ldm.modules.attention as cattn
import comfy.model_management as mm
import comfy.ops
import comfy.patcher_extension
import comfy.quant_ops
from comfy.ldm.lightricks import av_model as ltxav
from comfy.ldm.lightricks import model as ltxm

try:
    import torch.cuda.nccl as nccl
except ImportError:  # pragma: no cover
    nccl = None
try:
    import folder_paths
except ImportError:   # standalone tests
    folder_paths = None

ck = comfy.quant_ops.ck
log = logging.getLogger("p100_ltx_tp")
HOOK_MODE = os.environ.get("LTX_FP16_MODE_FILE")   # set by tools/ltx_fp16_hook.py; unset: auto = on
MIN_M = 256   # tools/ltx_fp16_hook.py MIN_M
PREFETCH_BLOCKS = int(os.environ.get("LTX_TP_PREFETCH", "3"))   # build(): blocks read ahead of the builders (0: off)
DIRECT_IO = os.environ.get("LTX_TP_DIRECT", "1") != "0"           # build(): read the blocks with O_DIRECT
BUF_MODE = os.environ.get("LTX_TP_BUF", "pool")
REQUANT_KERNEL = os.environ.get("LTX_TP_REQUANT", "1") != "0"   # build(): Q8_0 -> int8 in one kernel (t10_requant)                   # build(): block buffers, see GGUFSource._buffer
ATTNS = ("attn1", "attn2", "audio_attn1", "audio_attn2", "audio_to_video_attn", "video_to_audio_attn")
TABLES = ("scale_shift_table", "audio_scale_shift_table", "prompt_scale_shift_table",
          "audio_prompt_scale_shift_table", "scale_shift_table_a2v_ca_audio", "scale_shift_table_a2v_ca_video")
STATS = {"forwards": 0, "fallback": 0, "build_s": 0.0, "checks": []}
_LIVE = []    # TP instances holding shards (release_all frees them)
G = ltxav.BasicAVTransformerBlock.get_ada_values   # pure math; called with self=None


def _ada(table, bsz, ts, sl=slice(None)):
    """G without the per-token expansion: for a CompressedTimestep (one value per latent frame) the values stay per
    frame, shaped [B, F, 1, D] to broadcast over x viewed as [B, F, P, D].  The same elementwise arithmetic as G's
    expanded values, so the same bits, without writing (and then reading) a [B, T, D] copy of each.  Anything
    else (audio, plain per-token timesteps) goes through G."""
    if isinstance(ts, ltxav.CompressedTimestep) and ts.patches_per_frame > 1:
        fr = ts.data.reshape(bsz, ts.num_frames, table.shape[0], -1)[:, :, sl, :]
        tv = table[sl].unsqueeze(0).unsqueeze(0).to(device=ts.data.device, dtype=ts.data.dtype)
        return tuple(v.unsqueeze(2) for v in (tv + fr).unbind(dim=2))
    return G(None, table, bsz, ts, sl)


def _fv(x, a):
    """x [B, T, D] viewed as [B, F, P, D] when a is a per-frame value from _ada, else x."""
    return x.view(a.shape[0], a.shape[1], -1, x.shape[-1]) if a.dim() == 4 else x


def _addcmul_(x, y, g):
    """x.addcmul_(y, g) with a per-frame or per-token gate g."""
    _fv(x, g).addcmul_(_fv(y, g), g)


def _adaln(x, scale, shift):
    """ck.rms_adaln with per-frame or per-token scale / shift; the result has x's shape."""
    return ck.rms_adaln(_fv(x, scale), scale, shift).view(x.shape)


def _mod(name, fname):
    """Load a sibling custom-node module (once) for its helpers."""
    mod = sys.modules.get(name)
    if mod is None:
        spec = importlib.util.spec_from_file_location(name, os.path.join(os.path.dirname(os.path.abspath(__file__)), fname))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        sys.modules[name] = mod
    return mod


def _helpers():
    return _mod("p100_h3_precision", "p100_h3_precision.py"), _mod("p100_h3_tp", "p100_h3_tp.py")


def release_all():
    for tp in list(_LIVE):
        tp.release()


# ---------------- weight shards ----------------
class _Q8:
    """A Q8_0 slice: uint8 [N, K/32*34] (per 32 weights: fp16 scale + 32 int8), dequantized per use."""
    __slots__ = ("q", "n", "k")

    def __init__(self, q, n, k):
        self.q, self.n, self.k = q, n, k

    def w16(self):
        """fp16 [N, K], bit-identical to ComfyUI-GGUF's dequantize_blocks_Q8_0 (fp16 product)."""
        if _DEQ[0] is not None:
            w = _DEQ[0](self.q, self.n, self.k, f32=False)
            if w is not None:
                return w
        d, x = torch.split(self.q.view(-1, 34), [2, 32], dim=1)
        return (d.view(torch.float16) * x.view(torch.int8)).view(self.n, self.k)

    def w32(self):
        if _DEQ[0] is not None:   # one kernel, the same values (t10_int8.dequant_q8)
            w = _DEQ[0](self.q, self.n, self.k, f32=True)
            if w is not None:
                return w
        return self.w16().float()

    def nbytes(self):
        return self.q.numel()


# t10_int8.dequant_q8 once a TP with CUDA devices is built (LTX_TP_DEQUANT=0: the torch ops)
_DEQ = [None]


class _I8:
    """A linear's weight as int8 [N, K] with one fp32 scale per output row (t10_int8), made from a Q8_0/dense shard.
    w16/w32 (paths that are not int8, e.g. fewer than MIN_M rows) dequantize it."""
    __slots__ = ("q", "s", "n", "k")

    def __init__(self, q, s):
        self.q, self.s = q, s
        self.n, self.k = q.shape

    def w32(self):
        return self.q.float() * self.s[:, None]

    def w16(self):
        return self.w32().half()

    def nbytes(self):
        return self.q.numel() + self.s.numel() * 4


# the shard names int8="on" converts: linears whose rows are video tokens or the text context (>= 1024 rows); the
# audio-token ones (126 rows for 5 s) stay Q8_0 on the exact fp32 path
I8_LINEARS = tuple(f"{a}.{l}" for a in ("attn1", "attn2") for l in ("to_q", "to_k", "to_v", "gate", "out")) + (
    "ff.proj", "ff.down", "audio_to_video_attn.to_q", "audio_to_video_attn.gate", "audio_to_video_attn.out",
    "video_to_audio_attn.to_k", "video_to_audio_attn.to_v", "audio_attn2.to_k", "audio_attn2.to_v")
I8_SKIP_DEFAULT = "attn2.to_q"


class _Dense:
    __slots__ = ("t",)

    def __init__(self, t):
        self.t = t

    def w16(self):
        return self.t.half()

    def w32(self):
        return self.t.float()

    def nbytes(self):
        return self.t.numel() * self.t.element_size()


class GGUFSource:
    """Slices of the LTX GGUF's tensors (names as in the file: transformer_blocks.{i}....)."""

    def __init__(self, path):
        from gguf import GGUFReader
        self.path = path
        self.r = GGUFReader(path)
        self.t = {t.name: t for t in self.r.tensors}
        self._views = {}   # tensor name -> its bytes in a block buffer (read_block), instead of the memmap
        self._buf_of, self._pool = {}, []   # block buffer by its first tensor name; free buffers for reuse

    def read_block(self, i, fd, pool, chunk=16 << 20, align=4096):
        """Read block i's tensors into one host buffer with parallel preads (pool) and serve their slices from it
        until drop(names).  The builders' page faults on the memmap read ~2 GB/s off an NVMe that does ~4.6 this
        way, and the buffer cannot be evicted between the read and the use, as page cache can when the host is short
        of memory (ComfyUI has just moved the text encoder to RAM when the build starts).  fd may be O_DIRECT: the
        ranges, the buffer and the chunks are 4 KiB aligned for it.  Returns the names."""
        p = f"transformer_blocks.{i}."
        ts = sorted((int(t.data_offset), name) for name, t in self.t.items() if name.startswith(p))
        ranges = []   # merged [file offset, length, buffer offset]: a block's tensors sit in two places in the file
        for o, name in ts:
            end = -(-(o + int(self.t[name].n_bytes)) // align) * align
            o -= o % align
            if ranges and o <= ranges[-1][0] + ranges[-1][1] + (1 << 20):
                ranges[-1][1] = max(ranges[-1][1], end - ranges[-1][0])
            else:
                ranges.append([o, end - o, 0])
        for k in range(1, len(ranges)):
            ranges[k][2] = ranges[k - 1][2] + ranges[k - 1][1]
        need = ranges[-1][2] + ranges[-1][1]
        if BUF_MODE == "numpy":
            raw = np.empty(need + align, np.uint8)
            a0 = -raw.ctypes.data % align
            buf = raw[a0:a0 + need]
        else:
            buf = self._buffer(need)
            self._buf_of[ts[0][1]] = buf
        size = os.fstat(fd).st_size

        def read(job):
            off, at, ln = job
            while ln:
                got = os.preadv(fd, [memoryview(buf)[at:at + ln]], off)
                if got <= 0:
                    if off >= size:    # the last range, rounded up past the end of the file
                        return
                    raise OSError(f"{self.path}: short read at {off}")
                off, at, ln = off + got, at + got, ln - got
        list(pool.map(read, [(o + c, b + c, min(chunk, n - c)) for o, n, b in ranges for c in range(0, n, chunk)]))
        views = {}
        for o, name in ts:
            o0, _, b = next(r for r in reversed(ranges) if r[0] <= o)
            d = self.t[name].data   # the memmap view: only its dtype and shape are used
            views[name] = np.frombuffer(buf, d.dtype, d.size, b + o - o0).reshape(d.shape)
        self._views.update(views)
        return list(views)

    def _buffer(self, n):
        """A page-aligned host buffer of at least n bytes: a free one from the pool, else a new anonymous mmap.
        Not numpy's allocator: numpy advises huge pages for large arrays, and a fault in such memory compacts RAM
        first, which stalls for seconds when much of RAM is page-locked (TextEncoderLayerSplit pins Gemma's 24 GB).
        Reused buffers fault in once per build instead of once per block."""
        for k, b in enumerate(self._pool):
            if len(b) >= n:
                return self._pool.pop(k)
        return mmap.mmap(-1, -(-n // mmap.PAGESIZE) * mmap.PAGESIZE)

    def drop(self, names=None):
        """Forget block buffers (all when names is None): slices come from the memmap again."""
        if names is None:
            self._views.clear()
            self._buf_of.clear()
            self._pool.clear()
            return
        for name in names:
            self._views.pop(name, None)
        b = self._buf_of.pop(names[0], None) if names else None
        if b is not None and BUF_MODE == "pool":
            self._pool.append(b)

    def has(self, name):
        return name in self.t

    def _info(self, name):
        t = self.t[name]
        kind = t.tensor_type.name
        if kind not in ("Q8_0", "F32", "F16"):
            raise ValueError(f"p100_ltx_tp: {name} is {kind}; only Q8_0/F32/F16 are supported")
        return t, kind, self._views.get(name, t.data)

    pinned = False   # build(pinned=True): gather straight into pinned host memory, copy asynchronously

    def _to(self, view, dev):
        """A (possibly strided) memmap view -> a contiguous tensor on `dev`."""
        if self.pinned and dev.type == "cuda":
            buf = torch.empty(view.shape, dtype=torch.from_numpy(np.empty(0, view.dtype)).dtype, pin_memory=True)
            np.copyto(buf.numpy(), view)
            return buf.to(dev, non_blocking=True)
        return torch.from_numpy(np.ascontiguousarray(view)).to(dev)

    def rows(self, name, sl, dev):
        t, kind, data = self._info(name)
        v = data[sl]
        if kind == "Q8_0":
            k = int(t.shape[0])
            return _Q8(self._to(v, dev), v.shape[0], k)
        return _Dense(self._to(v, dev))

    def cols(self, name, sl, dev):
        t, kind, data = self._info(name)
        if kind == "Q8_0":
            assert sl.start % 32 == 0 and sl.stop % 32 == 0, f"{name}: column split not on a 32-block boundary"
            v = data[:, sl.start // 32 * 34: sl.stop // 32 * 34]
            return _Q8(self._to(v, dev), v.shape[0], sl.stop - sl.start)
        return _Dense(self._to(data[:, sl], dev))

    def full(self, name, dev):
        _, _, data = self._info(name)
        return self._to(data, dev).to(torch.float32)


class StateDictSource:
    """The same interface over a block's own state dict (tests): names relative to 'transformer_blocks.{i}.'."""

    def __init__(self, sds):
        self.sds = sds   # {block index: state_dict}

    def _get(self, name):
        _, i, rest = name.split(".", 2)
        return self.sds[int(i)].get(rest)

    def has(self, name):
        return self._get(name) is not None

    def rows(self, name, sl, dev):
        return _Dense(self._get(name)[sl].float().to(dev))

    def cols(self, name, sl, dev):
        return _Dense(self._get(name)[:, sl].float().contiguous().to(dev))

    def full(self, name, dev):
        return self._get(name).float().to(dev)


def _to(obj, dev):
    """Tensors and CompressedTimestep (a __slots__ object) onto dev; anything else unchanged."""
    if torch.is_tensor(obj):
        return obj.to(dev)
    if isinstance(obj, ltxav.CompressedTimestep):
        c = object.__new__(ltxav.CompressedTimestep)
        for s in ltxav.CompressedTimestep.__slots__:
            setattr(c, s, getattr(obj, s))
        c.data = obj.data.to(dev)
        return c
    return obj


def _pe(pe, dev, h0, h1, heads):
    """A (rotation_matrix [B, T, H, D/2, 2, 2], split) rope table cut to heads [h0, h1) on dev."""
    if pe is None:
        return None
    rot, split = pe
    if rot.shape[2] != heads:
        raise ValueError(f"p100_ltx_tp: rope table has {rot.shape[2]} heads, attention has {heads}")
    return rot[:, :, h0:h1].contiguous().to(dev), split


class CpuComm:
    """all_reduce / broadcast over a list of tensors on one host (tests)."""

    @staticmethod
    def all_reduce(parts, streams=None):
        s = parts[0].clone()
        for p in parts[1:]:
            s += p.to(s.device)
        for p in parts:
            p.copy_(s)

    @staticmethod
    def broadcast(parts, streams=None):
        for p in parts[1:]:
            p.copy_(parts[0])


class NcclComm:
    @staticmethod
    def all_reduce(parts, streams=None):
        nccl.all_reduce(parts, streams=streams)

    @staticmethod
    def broadcast(parts, streams=None):
        nccl.broadcast(parts, root=0, streams=streams)


_KEEP_CACHE = [False]   # keep_cuda_cache: ComfyUI's soft_empty_cache leaves torch's cached blocks alone


def _install_keep_cache():
    """Wrap comfy.model_management.soft_empty_cache once: while _KEEP_CACHE is set, calls without force return at
    once.  ComfyUI calls it after every model unload and load (31 times in a two-clip run here); each call
    synchronizes and hands torch's cached blocks back to the driver, which the next allocations then take back:
    2.1-2.5 s per clip on two T10s.  ComfyUI counts torch's cached memory as free (get_free_memory), so its load
    decisions do not change."""
    orig = mm.soft_empty_cache
    if getattr(orig, "_p100_keep_cache", False):
        return

    def soft_empty_cache(force=False):
        if _KEEP_CACHE[0] and not force:
            return
        return orig(force)
    soft_empty_cache._p100_keep_cache = True
    mm.soft_empty_cache = soft_empty_cache


OVERLAP_ROWS = 8192   # overlap_comm: FFN row chunk when ff_chunk_tokens is 0


def _nout(sh):
    """Output features of a weight shard."""
    return sh.n if isinstance(sh, (_Q8, _I8)) else sh.t.shape[0]


# ---------------- the split block ----------------
ATTENTION_MODES = ("gemm16", "sdpa", "sdpa16", "int8")


def _sdpa_chunks(q, k, v, out, mq, scale):
    """attention="sdpa16": p100_h3_tp._attn_chunks's contract (yields after every query chunk of mq rows) with each
    chunk through torch's memory-efficient SDPA, forced: the math fallback would materialise the whole score matrix.
    q, k, v: fp16 [H, S | N, D], last dim contiguous; out: fp16 [S, H, D]."""
    from torch.nn.attention import SDPBackend, sdpa_kernel
    s = q.shape[1]
    for q0 in range(0, s, mq):
        q1 = min(s, q0 + mq)
        with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
            o = F.scaled_dot_product_attention(q[None, :, q0:q1], k[None], v[None], scale=scale)
        out[q0:q1] = o[0].transpose(0, 1)
        yield


_CKI8 = {}
I8_ATTN = ("attn1", "attn2")   # attention="int8" covers the video self / text attentions (where the time is); the
#                                audio ones and the audio<->video ones (<= 126 audio tokens on a side) stay sdpa16:
#                                int8 there saved nothing and raised the audio stream's error 30x
AV_ATTN = ("audio_to_video_attn", "video_to_audio_attn")


def _int8_attention_ok(dev):
    """comfy_kitchen's int8 attention (its CUDA extension, sm_75 and newer; it runs beside a cu12x torch although
    ComfyUI turns the rest of that backend off there)."""
    if dev not in _CKI8:
        try:
            import comfy_kitchen
            _CKI8[dev] = (dev.type == "cuda" and torch.cuda.get_device_capability(dev) >= (7, 5)
                          and comfy_kitchen.int8_attention_is_available())
        except Exception as e:   # no comfy_kitchen, or no CUDA extension in it
            log.warning("[p100_ltx_tp] int8 attention unavailable (%s): using sdpa16", e)
            _CKI8[dev] = False
    return _CKI8[dev]


def _bhsd16(t, h, d):
    """[1, S, h*d] (any float) -> fp16 [1, h, S, d], contiguous: one pass."""
    s = t.shape[1]
    return torch.empty(1, h, s, d, device=t.device, dtype=torch.float16).copy_(t.view(1, s, h, d).transpose(1, 2))


def _i8_chunks(q, k, v, out, mq, scale):
    """attention="int8": _sdpa_chunks's contract through comfy_kitchen's int8 attention (Q and K int8 after a
    Hadamard rotation, P uint8, V int8; softmax in fp32).  q: [1, S, H*D] (fp32), k, v: fp16 [1, H, N, D]
    contiguous; out: fp16 [S, H, D].  Each query chunk is made contiguous on its own."""
    import comfy_kitchen
    s, h, d = out.shape
    for q0 in range(0, s, mq):
        q1 = min(s, q0 + mq)
        o = comfy_kitchen.int8_attention(_bhsd16(q[:, q0:q1], h, d), k, v, scale=scale)
        out[q0:q1] = o[0].transpose(0, 1)
        yield


def _i8_chunks_pre(qf, k, v, out, mq, scale):
    """_i8_chunks with q already normed, roped and laid out by t10_int8.norm_rope: qf is flat fp16 holding a
    contiguous [1, H, len, D] block per query chunk of mq rows."""
    import comfy_kitchen
    s, h, d = out.shape
    for q0 in range(0, s, mq):
        q1 = min(s, q0 + mq)
        o = comfy_kitchen.int8_attention(qf[q0 * h * d:q1 * h * d].view(1, h, q1 - q0, d), k, v, scale=scale)
        out[q0:q1] = o[0].transpose(0, 1)
        yield


def _rot_ok(pe, m):
    """a split-half rope table _pe made that t10_int8.norm_rope can read for m rows (or no rope)"""
    if pe is None:
        return True
    rot, split = pe
    return (bool(split) and rot.dtype == torch.float32 and rot.is_contiguous() and rot.shape[0] == 1
            and rot.shape[1] == m)


class LTXTensorParallel:
    def __init__(self, source, devices, spec, *, attention="gemm16", linear16="auto", reduce16=True, release="at_decode",
                 blocks=None, keep_model=None, check_blocks=(), comm=None, ff_chunk_tokens=0, overlap_comm=False,
                 int8="off", int8_skip=I8_SKIP_DEFAULT):
        self.src = source() if callable(source) else source
        self.devs = [torch.device(d) for d in devices]
        self.n = len(self.devs)
        self.spec = spec              # {"attn": {name: (heads, dim_head, eps)}, "ff": {name: inner}, "nblocks", flags}
        for name, (h, dh, _) in spec["attn"].items():
            if h % self.n or (h // self.n * dh) % 32:
                raise ValueError(f"{name}: {h} heads x {dh} do not split over {self.n} devices")
        for name, f in spec["ff"].items():
            if f % (32 * self.n):
                raise ValueError(f"{name}: inner {f} does not split over {self.n} devices")
        if attention not in ATTENTION_MODES:
            raise ValueError(f"p100_ltx_tp: attention must be one of {ATTENTION_MODES}, not {attention!r}")
        self.attention, self.linear16_mode, self.reduce16 = attention, linear16, reduce16
        self.release_mode = release
        self.ff_chunk_tokens = max(0, int(ff_chunk_tokens))   # 0: whole FFN at once; else rows per chunk past that
        self.overlap_comm = bool(overlap_comm)
        self._ov_now = False          # this forward overlaps: overlap_comm and its pass is longer than one chunk
        self._cs = None               # overlap_comm: one comm stream per card; every NCCL call then goes through it
        self.block_ids = list(blocks) if blocks is not None else list(range(spec["nblocks"]))
        self.keep_model = keep_model
        self.check_blocks, self._checked = set(check_blocks), set()
        self.comm = comm or NcclComm()
        self.shards = None
        self._last = None             # card 0's vx returned by the previous block
        self._st = None
        self._t_fwd = None
        self.lin16 = False
        self.blocks_dropped = False   # set by the node when the sampler's model has no block weights (skip_blocks)
        self.P, self.T = _helpers() if self.devs[0].type == "cuda" else (None, None)
        if int8 not in ("off", "on"):
            raise ValueError(f"p100_ltx_tp: int8 must be off or on, not {int8!r}")
        skip = {n.strip() for n in str(int8_skip or "").split(",") if n.strip()}
        if skip - set(I8_LINEARS):
            raise ValueError(f"p100_ltx_tp: int8_skip names {sorted(skip - set(I8_LINEARS))} are not int8 linears "
                             f"({', '.join(I8_LINEARS)})")
        self.int8_names = set(I8_LINEARS) - skip if int8 == "on" else set()
        self.I8 = None
        if self.int8_names:
            self.I8 = _mod("t10_int8", "t10_int8.py")
            bad = [str(d) for d in self.devs if not self.I8.available(d)]
            if bad:
                log.warning("[p100_ltx_tp] int8=on but t10_int8 is not available on %s (%s): 16F linears instead",
                            ", ".join(bad), self.I8._ST["err"] or "not an sm_7x CUDA card")
                self.int8_names, self.I8 = set(), None
        self.lin8 = bool(self.int8_names)
        if self.devs[0].type == "cuda" and os.environ.get("LTX_TP_DEQUANT", "1") != "0" and _DEQ[0] is None:
            try:
                _DEQ[0] = _mod("t10_int8", "t10_int8.py").dequant_q8
            except Exception:  # noqa: BLE001 - torch ops then
                pass
        self._q8c = {}                # int8: the last two quantized inputs per card (q/k/v/gate share theirs)
        self._q8seed = []             # (x2, int8, scales) made with x2 by a fused adaLN, cached at the next sub-layer
        # fused elementwise kernels (t10_int8): adaLN + quantize, bias-gelu + quantize, head gate + quantize, q/k norm
        # + rope into the attention layout, gated residual from the all-reduced fp16 partial.  With int8 only;
        # LTX_TP_FUSED=0 turns them off (A/B runs)
        self.fused = (self.lin8 and os.environ.get("LTX_TP_FUSED", "1") != "0"
                      and all(self.I8.fused_available(d) for d in self.devs))
        # the audio <-> video cross attentions' q/k norm + rope through the same kernels (LTX_TP_AV_FUSED=0: torch ops)
        self.av_fused = os.environ.get("LTX_TP_AV_FUSED", "1") != "0"

    # ---------- build / release ----------
    def _make_room(self):
        if self.keep_model is None:
            return
        keep = [lm for lm in mm.current_loaded_models if getattr(lm.model, "model", None) is self.keep_model]
        for d in self.devs:
            mm.free_memory(1e30, d, keep_loaded=keep)
        mm.soft_empty_cache()

    def _card_shard(self, i, k, dev):
        """Block i's shard for card k: the attention q/k/v/gate rows and to_out columns of its heads, the ff rows and
        columns of its slice of the inner dim, and the full biases, norms and adaLN tables it needs."""
        n, src = self.n, self.src
        p = f"transformer_blocks.{i}."
        d = {}
        for name, (heads, dh, _) in self.spec["attn"].items():
            a = p + name + "."
            w, hl = heads * dh // n, heads // n
            r, g = slice(k * w, (k + 1) * w), slice(k * hl, (k + 1) * hl)
            for lin in ("to_q", "to_k", "to_v"):
                d[f"{name}.{lin}"] = src.rows(a + lin + ".weight", r, dev)
                d[f"{name}.{lin}.b"] = src.full(a + lin + ".bias", dev)[r].contiguous()
            d[f"{name}.qn"] = src.full(a + "q_norm.weight", dev)[r].contiguous()
            d[f"{name}.kn"] = src.full(a + "k_norm.weight", dev)[r].contiguous()
            if src.has(a + "to_gate_logits.weight"):
                d[f"{name}.gate"] = src.rows(a + "to_gate_logits.weight", g, dev)
                d[f"{name}.gate.b"] = src.full(a + "to_gate_logits.bias", dev)[g].contiguous()
            d[f"{name}.out"] = src.cols(a + "to_out.0.weight", r, dev)
            d[f"{name}.out.b"] = src.full(a + "to_out.0.bias", dev) if src.has(a + "to_out.0.bias") else None
        for name, inner in self.spec["ff"].items():
            a = p + name + ".net."
            f = inner // n
            r = slice(k * f, (k + 1) * f)
            d[f"{name}.proj"] = src.rows(a + "0.proj.weight", r, dev)
            d[f"{name}.proj.b"] = (src.full(a + "0.proj.bias", dev)[r].contiguous()
                                   if src.has(a + "0.proj.bias") else None)
            d[f"{name}.down"] = src.cols(a + "2.weight", r, dev)
            d[f"{name}.down.b"] = src.full(a + "2.bias", dev) if src.has(a + "2.bias") else None
        for tab in TABLES:
            if src.has(p + tab):
                d[tab] = src.full(p + tab, dev)
        return d

    def _to_int8(self, d):
        """Replace the int8 linears' Q8_0/dense shards in one card's block dict by _I8 (per-row requantization)."""
        for name in self.int8_names:
            v = d.get(name)
            if isinstance(v, (_Q8, _Dense)):
                r = self.I8.requant_q8(v.q, v.n, v.k) if isinstance(v, _Q8) and REQUANT_KERNEL else None
                d[name] = _I8(*(r if r is not None else self.I8.quantize_weight(v.w16())))

    def build(self, threads=True, pinned=False):
        """Shards for every block on every card.  threads: one builder per card, so file reads, slicing and the
        host->GPU copies of the four cards overlap (False = one thread, block by block, card by card).  pinned:
        slices are gathered straight into pinned host memory and copied asynchronously, synchronising once per
        block (bounds the pinned memory in flight).  The shards are the same bytes either way
        """
        release_all()
        t0 = time.time()
        self._make_room()
        room_s = time.time() - t0
        n = self.n
        self.src.pinned = pinned
        cards = [{} for _ in range(n)]

        progress = [0] * n     # blocks done per card; the loader stays PREFETCH_BLOCKS ahead of the slowest
        stop = threading.Event()
        load = threads and n > 1 and PREFETCH_BLOCKS > 0 and hasattr(self.src, "read_block")
        ready = {i: threading.Event() for i in self.block_ids}

        def card(k):
            dev = self.devs[k]
            with torch.cuda.device(dev) if dev.type == "cuda" else contextlib.nullcontext():
                for idx, i in enumerate(self.block_ids):
                    if load:
                        ready[i].wait()
                    cards[k][i] = self._card_shard(i, k, dev)
                    if self.int8_names:
                        self._to_int8(cards[k][i])
                    if dev.type == "cuda":
                        torch.cuda.current_stream(dev).synchronize()
                    progress[k] = idx + 1

        try:
            if threads and n > 1:
                errors = []

                def run(k):
                    try:
                        card(k)
                    except BaseException as e:  # noqa: BLE001 - re-raised below in the caller's thread
                        errors.append(e)
                workers = [threading.Thread(target=run, args=(k,), daemon=True) for k in range(n)]
                if load:
                    workers.append(threading.Thread(target=self._load, args=(progress, stop, ready), daemon=True))
                for w in workers:
                    w.start()
                for w in workers[:n]:
                    w.join()
                stop.set()
                for w in workers[n:]:
                    w.join()
                if errors:
                    raise errors[0]
            else:
                for k in range(n):
                    card(k)
        finally:
            self.src.pinned = False
            if load:
                self.src.drop()
        shards = {i: [cards[k][i] for k in range(n)] for i in self.block_ids}
        tot = [sum(v.nbytes() for d in cards[k].values() for v in d.values() if isinstance(v, (_Q8, _Dense, _I8)))
               for k in range(n)]
        self.shards = shards
        _LIVE.append(self)
        vl = sys.modules.get("p100_vae_loader")
        if vl is not None:   # VAE loads this prompt asked for (VAELoaderP100): the host is free from here
            vl.start_requested()
        STATS["build_s"] = time.time() - t0
        STATS["room_s"] = room_s
        pf = STATS.pop("load", None)
        if pf:
            log.info("[p100_ltx_tp] read %d blocks, %.1f GiB in %.1f s (%.1f s of it waiting for the builders)",
                     pf[0], pf[1] / 2**30, pf[2], pf[3])
        log.info("[p100_ltx_tp] built %d blocks over %s in %.1f s (%.1f s of it freeing the cards; threads=%s "
                 "pinned=%s); shard bytes per card %s; int8 linears %s", len(shards), ",".join(map(str, self.devs)),
                 STATS["build_s"], room_s, threads, pinned, [f"{b / 2**30:.2f} GiB" for b in tot],
                 ",".join(sorted(self.int8_names)) or "none")

    def _load(self, progress, stop, ready, workers=4):
        """build()'s reader: block buffers (GGUFSource.read_block) up to PREFETCH_BLOCKS ahead of the slowest card
        builder, each dropped once every card has its shard.  On an error the builders read the memmap instead."""
        from concurrent.futures import ThreadPoolExecutor
        t0, nb, waited, held = time.time(), 0, 0.0, []
        try:   # O_DIRECT: no page cache to reclaim for (or evict others' files from) on a host short of memory
            fd = os.open(self.src.path, os.O_RDONLY | (os.O_DIRECT if DIRECT_IO else 0))
        except OSError:
            fd = os.open(self.src.path, os.O_RDONLY)
        try:
            with ThreadPoolExecutor(workers) as pool:
                for idx, i in enumerate(self.block_ids):
                    tw = time.time()
                    while min(progress) < idx - PREFETCH_BLOCKS and not stop.is_set():
                        stop.wait(0.002)
                    waited += time.time() - tw
                    while held and min(progress) > held[0][0]:
                        self.src.drop(held.pop(0)[1])
                    if stop.is_set():
                        return
                    names = self.src.read_block(i, fd, pool)
                    held.append((idx, names))
                    nb += sum(int(self.src.t[m].n_bytes) for m in names)
                    ready[i].set()
                    STATS["load"] = (idx + 1, nb, time.time() - t0, waited)
        except (OSError, ValueError, MemoryError) as e:
            log.warning("[p100_ltx_tp] block reader stopped (%s); reading the memmap instead", e)
        finally:
            os.close(fd)
            for e in ready.values():
                e.set()

    def release(self, *_):
        if self in _LIVE:
            _LIVE.remove(self)
        if self.shards is None:
            return
        self.shards, self._last, self._st = None, None, None
        mm.soft_empty_cache()
        cc = getattr(self, "cond_cache", None)
        log.info("[p100_ltx_tp] released shards after %d forwards (%d fallback blocks%s)", STATS["forwards"],
                 STATS["fallback"], f"; text connector results reused {cc.hits}x" if cc is not None else "")

    def on_cleanup(self, *_):
        self._last, self._st = None, None
        if self.release_mode == "after_sampling":
            self.release()

    # ---------- per forward ----------
    def _hook_mode(self):
        if self.linear16_mode == "on":
            return True
        if self.linear16_mode == "off" or self.devs[0].type != "cuda":
            return False
        if not HOOK_MODE:
            return True
        try:
            m = open(HOOK_MODE).read().strip() or "cublas16f"
        except OSError:
            m = "cublas16f"   # the hook's default when its mode file is missing
        if m not in ("cublas16f", "fp32"):
            raise ValueError(f"p100_ltx_tp: fp16 hook mode {m!r} is not supported (cublas16f or fp32)")
        return m == "cublas16f"

    def _begin(self, args):
        vx0, ax0 = args["img"]
        if vx0.device != self.devs[0]:
            raise ValueError(f"p100_ltx_tp: the model runs on {vx0.device}, the first TP device must match")
        # overlap only pays when a pass splits into several chunks: in one-chunk passes (stage 1) the comm-stream
        # hops alone made a block 3% slower.  Every NCCL call of the previous forward is joined, so switching is safe
        c_ff = self.ff_chunk_tokens or OVERLAP_ROWS
        c_att = self.P.GEMM_MQ if self.P is not None else c_ff
        self._ov_now = self.overlap_comm and vx0.shape[1] > min(c_ff, c_att)
        vxs = [vx0.contiguous()] + [torch.empty_like(vx0, device=d) for d in self.devs[1:]]
        axs = [ax0.contiguous()] + [torch.empty_like(ax0, device=d) for d in self.devs[1:]]
        self._sync_comm(self.comm.broadcast, vxs)
        if ax0.numel():
            self._sync_comm(self.comm.broadcast, axs)
        sa = self.spec["attn"]
        per = []
        for k, d in enumerate(self.devs):
            c = {key: _to(args.get(key), d) for key in (
                "v_context", "a_context", "attention_mask", "v_timestep", "a_timestep", "v_cross_scale_shift_timestep",
                "a_cross_scale_shift_timestep", "v_cross_gate_timestep", "a_cross_gate_timestep", "v_prompt_timestep",
                "a_prompt_timestep")}
            vh, ah = sa["attn1"][0], sa["audio_attn1"][0]
            ch = sa["audio_to_video_attn"][0]
            c["v_pe"] = _pe(args.get("v_pe"), d, k * vh // self.n, (k + 1) * vh // self.n, vh)
            c["a_pe"] = _pe(args.get("a_pe"), d, k * ah // self.n, (k + 1) * ah // self.n, ah)
            c["v_cross_pe"] = _pe(args.get("v_cross_pe"), d, k * ch // self.n, (k + 1) * ch // self.n, ch)
            c["a_cross_pe"] = _pe(args.get("a_cross_pe"), d, k * ch // self.n, (k + 1) * ch // self.n, ch)
            c["vx"], c["ax"] = vxs[k], axs[k]
            per.append(c)
        self._st = per
        self.lin16 = self._hook_mode()
        now = time.time()
        if self._t_fwd is not None:
            log.info("[p100_ltx_tp] forward %d: %.3f s (%d video tokens)", STATS["forwards"], now - self._t_fwd,
                     vx0.shape[1])
        self._t_fwd = now
        STATS["forwards"] += 1

    def _dev(self, k):
        d = self.devs[k]
        return torch.cuda.device(d) if d.type == "cuda" else _Null()

    # ---------- linear / attention primitives ----------
    def _lin(self, x, sh, bias=None, partial=False, out=None, m_gate=None, f16=False):
        """x [..., K] -> [..., N] like the fp16 hook (16F iff lin16 and M >= 256).  partial=True: no bias, and the 16F
        result stays fp16 when reduce16 (the caller all-reduces it).  Row chunks of one layer (overlap_comm) pass
        the layer's whole M as m_gate, so every chunk takes the path the whole layer would, and out= a contiguous
        slice of the layer's output buffer (the GEMM writes straight into it when the dtypes agree).  f16: an int8
        linear returns fp16 with the bias added in the GEMM's fp32 epilogue (the other paths ignore it)."""
        k = x.shape[-1]
        m = x.numel() // k
        if self.lin8 and isinstance(sh, _I8) and (m_gate or m) >= MIN_M and x.is_cuda:
            return self._lin8(x, sh, bias, partial, out, m, k, f16)
        if self.lin16 and (m_gate or m) >= MIN_M and x.is_cuda:
            w = sh.w16()   # [N, K] rows: cuBLAS reads it transposed (no transposed copy; the same result)
            n = w.shape[0]
            if not w.is_contiguous():
                w = w.contiguous()
            x2 = x.reshape(m, k).half().contiguous()
            direct = out is not None and partial and self.reduce16 and out.dtype == torch.float16
            y = out.view(m, n) if direct else torch.empty(m, n, device=x.device, dtype=torch.float16)
            self.P._gemm(1, 0, n, m, k, 1.0, w.data_ptr(), k, 0, x2.data_ptr(), k, 0, y.data_ptr(), n, 0, 1)
            del w, x2
            if not (partial and self.reduce16):
                y = y.float()
                if bias is not None:
                    y += bias
        else:   # ATen's linear, not F.linear: the fp16 hook wraps F.linear and would take M >= 256 calls to 16F
            y = torch._C._nn.linear(x.reshape(m, k), sh.w32(), bias)
        y = y.view(*x.shape[:-1], y.shape[-1])
        if out is not None and y.data_ptr() != out.data_ptr():
            out.copy_(y)
            y = out
        return y

    def _lin8(self, x, sh, bias, partial, out, m, k, f16=False):
        """_lin on int8 tensor cores: per-token int8 x, int32 sums, scales in the epilogue, fp16 store.  Returns what
        the 16F path would: fp16 for a reduce16 partial (written straight into out= when it is fp16), else fp32
        with the bias added in fp32 (f16: fp16, bias in the epilogue)."""
        x2 = x.reshape(m, k)
        if x2.stride(1) != 1 or x2.dtype not in (torch.float32, torch.float16):
            x2 = x2.float().contiguous()
        xq, xs = self._q8(x2)
        y = self._gemm8(xq, xs, sh, bias, partial, out, f16)
        return out if out is not None else y.view(*x.shape[:-1], sh.n)

    def _q8(self, x2):
        """x2 [M, K] -> (int8 [M, K], fp32 [M]).  q, k, v and the gate quantize the same input, and overlap_comm's row
        chunks are row ranges of a sub-layer's input: a cached entry serves x2 itself or any row range of it.  The
        cache holds x2, so its memory cannot be handed to another tensor while cached; it is reset at the start of
        every attention / FFN sub-layer (_q8_reset), whose inputs are not changed in place (inference tensors have
        no version counter to check)."""
        cache = self._q8c.setdefault(x2.device, [])
        es = x2.element_size()
        for src, xq, xs in cache:
            if src.dtype != x2.dtype or src.shape[1] != x2.shape[1] or src.stride() != x2.stride():
                continue
            off, rb = x2.data_ptr() - src.data_ptr(), src.stride(0) * es
            if off < 0 or off % rb:
                continue
            r0 = off // rb
            if r0 + x2.shape[0] <= src.shape[0]:
                return (xq, xs) if r0 == 0 and x2.shape[0] == src.shape[0] else \
                    (xq[r0:r0 + x2.shape[0]], xs[r0:r0 + x2.shape[0]])
        xq, xs = self.I8.quant_rows(x2)
        cache.insert(0, (x2, xq, xs))
        del cache[2:]
        return xq, xs

    def _q8_reset(self):
        """a new sub-layer: drop the cache, take in what fused adaLN quantized for it"""
        self._q8c.clear()
        for x2, xq, xs in self._q8seed:
            self._q8c.setdefault(x2.device, []).insert(0, (x2, xq, xs))
        self._q8seed = []

    def _gemm8(self, xq, xs, sh, bias, partial, out, f16=False):
        """the int8 GEMM of _lin8 on quantized rows; out= a [.., rows, N] buffer slice.  Returns [rows, N]."""
        m = xq.shape[0]
        if partial and self.reduce16:
            direct = out is not None and out.dtype == torch.float16
            y = self.I8.gemm(xq, xs, sh.q, sh.s, None, torch.float16, out=out.view(m, sh.n) if direct else None)
        else:
            y = self.I8.gemm(xq, xs, sh.q, sh.s, bias, torch.float16 if f16 and not partial else torch.float32)
        if out is not None and y.data_ptr() != out.data_ptr():
            out.view(m, sh.n).copy_(y)
            y = out.view(m, sh.n)
        return y

    def _adaln_v(self, x, scale, shift):
        """_adaln for the video stream.  Fused: one pass that also quantizes the result for the int8 linears that
        read it (seeded into the cache of the next sub-layer)."""
        if self.fused and x.is_cuda and x.dim() == 3 and x.shape[0] == 1 and x.dtype == torch.float32:
            r = self.I8.adaln_q8(x.view(-1, x.shape[-1]), scale, shift)
            if r is not None:
                self._q8seed.append(r)
                return r[0].view(x.shape)
        return _adaln(x, scale, shift)

    def _attn_proj(self, sdk, name, x, o16, out=None, m_gate=None):
        """o16 [1, r, hl*dh] fp16 attention rows -> the out projection's partial.  Gated per head by 2*sigmoid(gate(x))
        when the block has the gate; fused (gate and quantization in one pass) when the out projection is int8."""
        r, w = o16.shape[1], o16.shape[2]
        osh, gate = sdk[f"{name}.out"], f"{name}.gate" in sdk
        gl = self._lin(x, sdk[f"{name}.gate"], sdk[f"{name}.gate.b"], m_gate=m_gate) if gate else None
        if self.fused and isinstance(osh, _I8) and (m_gate or r) >= MIN_M and o16.is_cuda:
            hq, hs = (self.I8.headgate_q8(o16.view(r, w), gl.reshape(r, -1).float()) if gate
                      else self.I8.quant_rows(o16.view(r, w)))
            return self._gemm8(hq, hs, osh, None, True, out).view(1, r, -1)
        o = o16.float()
        if gate:
            hl = gl.shape[-1]
            o = (o.view(1, r, hl, w // hl) * (2.0 * torch.sigmoid(gl)).unsqueeze(-1)).view(1, r, w)
        return self._lin(o, osh, partial=True, out=out, m_gate=m_gate)

    def _ff_hidden8(self, x, sdk, name, m_gate=None):
        """the FFN's up projection and gelu on int8, quantized for the down projection: (int8, scales), or None when
        the fused path does not apply"""
        proj, down = sdk[f"{name}.proj"], sdk[f"{name}.down"]
        k = x.shape[-1]
        m = x.numel() // k
        if not (self.fused and isinstance(proj, _I8) and isinstance(down, _I8) and (m_gate or m) >= MIN_M
                and x.is_cuda):
            return None
        x2 = x.reshape(m, k)
        if x2.stride(1) != 1 or x2.dtype not in (torch.float32, torch.float16):
            x2 = x2.float().contiguous()
        xq, xs = self._q8(x2)
        h = self.I8.gemm(xq, xs, proj.q, proj.s, sdk[f"{name}.proj.b"], torch.float16)
        return self.I8.gelu_q8(h)

    def _part_dtype(self, m, x, sh=None):
        """dtype of a row-split linear's partial output for a layer of m rows (what _lin(partial=True) returns)."""
        fast = self.lin16 or (self.lin8 and isinstance(sh, _I8))
        return torch.float16 if fast and m >= MIN_M and x.is_cuda and self.reduce16 else torch.float32

    # ---------- communication ----------
    def _comm_streams(self):
        if not self._ov_now or self.devs[0].type != "cuda":
            return None
        if self._cs is None:
            self._cs = [torch.cuda.Stream(d) for d in self.devs]
        return self._cs

    def _start_comm(self, fn, parts):
        """Queue fn(parts) (all_reduce / broadcast).  With overlap_comm it runs on the comm streams once the work
        already queued on each card's current stream is done, and the caller's next kernels do not wait for it.
        Every NCCL call goes through these streams, so the calls reach NCCL in the same order on every card."""
        cs = self._comm_streams()
        if cs is None:
            fn(parts)
            return
        for k, d in enumerate(self.devs):
            cs[k].wait_stream(torch.cuda.current_stream(d))
        fn(parts, streams=cs)

    def _join_comm(self):
        """Make each card's current stream wait for everything queued on its comm stream."""
        if self._cs is not None and self._ov_now:
            for k, d in enumerate(self.devs):
                torch.cuda.current_stream(d).wait_stream(self._cs[k])

    def _sync_comm(self, fn, parts):
        self._start_comm(fn, parts)
        self._join_comm()

    def _reduce_out(self, parts, bias, res=None):
        self._sync_comm(self.comm.all_reduce, parts)
        return self._post(parts, bias, res)

    def _post(self, parts, bias, res=None):
        """per card: the all-reduced partial + bias (fp32).  res: per card (x, gate) to apply it to instead, in place:
        x += gate * (partial + bias) (gate None: x += ...), in one pass where the fused kernel takes the layout;
        returns None then."""
        out = []
        for k in range(self.n):
            with self._dev(k):
                if res is not None:
                    x, g = res[k]
                    if self.fused and x.is_cuda and self.I8.resid_(x.view(-1, x.shape[-1]),
                                                                    parts[k].view(-1, parts[k].shape[-1]), bias[k], g):
                        continue
                y = parts[k].float() if parts[k].dtype != torch.float32 else parts[k]
                if bias[k] is not None:
                    y = y + bias[k]
                if res is None:
                    out.append(y)
                elif g is None:
                    x.add_(y)
                else:
                    _addcmul_(x, y, g)
        return None if res is not None else out

    def _attention(self, i, name, xs, ctxs, masks, q_pes, k_pes, to, module, res=None):
        """One CrossAttention split by heads.  xs: per-card query input [B, S, Dq]; ctxs: per-card kv input (None =
        self-attention); masks/q_pes/k_pes per card.  Returns per-card full outputs (fp32, out bias added), or with
        res (per card (x, gate)) applies them to x as _post does and returns None."""
        heads, dh, eps = self.spec["attn"][name]
        hl, w = heads // self.n, heads * dh // self.n
        sd = self.shards[i]
        nk0 = (xs[0] if ctxs is None else ctxs[0]).shape[1]
        if (self.attention == "int8" and self.fused and name in I8_ATTN and xs[0].shape[0] == 1 and xs[0].is_cuda
                and all(m is None for m in masks) and _int8_attention_ok(xs[0].device)
                and all(_rot_ok(p, xs[0].shape[1]) for p in q_pes)
                and all(_rot_ok(p if p is not None else q, nk0) for p, q in zip(k_pes, q_pes))):
            return self._attention_i8(i, name, xs, ctxs, q_pes, k_pes, res)
        if (self.fused and self.av_fused and self.attention in ("int8", "sdpa16") and name in AV_ATTN
                and ctxs is not None and xs[0].shape[0] == 1 and xs[0].is_cuda and all(m is None for m in masks)
                and all(p is not None and _rot_ok(p, xs[0].shape[1]) for p in q_pes)
                and all(p is not None and _rot_ok(p, nk0) for p in k_pes)):
            return self._attention_av(i, name, xs, ctxs, q_pes, k_pes, res)
        self._q8_reset()
        qs, ks, vs, ss = [], [], [], []
        for k in range(self.n):
            with self._dev(k):
                x, c = xs[k], (xs[k] if ctxs is None else ctxs[k])
                q = self._lin(x, sd[k][f"{name}.to_q"], sd[k][f"{name}.to_q.b"])
                kk = self._lin(c, sd[k][f"{name}.to_k"], sd[k][f"{name}.to_k.b"])
                v = self._lin(c, sd[k][f"{name}.to_v"], sd[k][f"{name}.to_v.b"])
                ss.append(torch.cat([q.square().sum(-1).flatten(), kk.square().sum(-1).flatten()]))
                qs.append(q)
                ks.append(kk)
                vs.append(v)
        self._sync_comm(self.comm.all_reduce, ss)       # q_norm / k_norm span all heads
        inner = heads * dh
        outs, gens = [], []
        for k in range(self.n):
            with self._dev(k):
                q, kk, v = qs[k], ks[k], vs[k]
                nq = q.shape[0] * q.shape[1]
                rq = torch.rsqrt(ss[k][:nq].view(q.shape[:-1] + (1,)) / inner + eps)
                rk = torch.rsqrt(ss[k][nq:].view(kk.shape[:-1] + (1,)) / inner + eps)
                q = q * rq * sd[k][f"{name}.qn"]
                kk = kk * rk * sd[k][f"{name}.kn"]
                pe, kpe = q_pes[k], k_pes[k]
                if pe is not None:
                    if kpe is None and q.shape == kk.shape:
                        q, kk = ltxm.apply_rotary_emb_qk(q, kk, pe)
                    else:
                        q = ltxm.apply_rotary_emb(q, pe)
                        kk = ltxm.apply_rotary_emb(kk, pe if kpe is None else kpe)
                mask = masks[k]
                fast = (self.attention in ("gemm16", "sdpa16", "int8") and mask is None and q.shape[0] == 1
                        and q.is_cuda)
                if fast and self.attention == "int8" and name in I8_ATTN and _int8_attention_ok(q.device):
                    s = q.shape[1]
                    o = torch.empty(s, hl, dh, device=q.device, dtype=torch.float16)
                    outs.append(o)
                    gens.append(_i8_chunks(q, _bhsd16(kk, hl, dh), _bhsd16(v, hl, dh), o, min(self.P.GEMM_MQ, s),
                                           dh ** -0.5))
                elif fast:
                    s, nk = q.shape[1], kk.shape[1]
                    sdpa = self.attention != "gemm16"   # scales in fp32 inside the kernel: no pre-scaled q needed
                    qh = (q[0].reshape(s, hl, dh).transpose(0, 1) * (1.0 if sdpa else dh ** -0.5)).half()
                    kh = kk[0].reshape(nk, hl, dh).transpose(0, 1).half()
                    vh = v[0].reshape(nk, hl, dh).transpose(0, 1).half()
                    o = torch.empty(s, hl, dh, device=q.device, dtype=torch.float16)
                    outs.append(o)
                    gens.append(_sdpa_chunks(qh, kh, vh, o, min(self.P.GEMM_MQ, s), dh ** -0.5) if sdpa
                                else self.T._attn_chunks(qh, kh, vh, o))
                else:
                    o = cattn.optimized_attention(
                        cattn.AttentionTensorContainer(q), cattn.AttentionTensorContainer(kk),
                        cattn.AttentionTensorContainer(v), hl, mask=mask, attn_precision=module.attn_precision,
                        transformer_options=to, preferred_attention=module.comfy_attention)
                    outs.append(o)
                    gens.append(None)
        qs = ks = vs = ss = None
        return self._attn_out(i, name, xs, outs, gens, hl, dh, res)

    def _attention_i8(self, i, name, xs, ctxs, q_pes, k_pes, res):
        """_attention for attention="int8" with the fused kernels: q / k / v leave their linears as fp16 (int8: bias
        in the epilogue), q_norm / k_norm, rope and the attention layout take one pass (t10_int8.norm_rope; q in
        the query chunks _i8_chunks_pre reads), then comfy_kitchen's int8 attention."""
        heads, dh, eps = self.spec["attn"][name]
        hl, w = heads // self.n, heads * dh // self.n
        sd = self.shards[i]
        self._q8_reset()
        qs, ks, vs, ss = [], [], [], []
        for k in range(self.n):
            with self._dev(k):
                x, c = xs[k], (xs[k] if ctxs is None else ctxs[k])
                q = self._lin(x, sd[k][f"{name}.to_q"], sd[k][f"{name}.to_q.b"], f16=True).reshape(-1, w)
                kk = self._lin(c, sd[k][f"{name}.to_k"], sd[k][f"{name}.to_k.b"], f16=True).reshape(-1, w)
                v = self._lin(c, sd[k][f"{name}.to_v"], sd[k][f"{name}.to_v.b"], f16=True)
                s2 = torch.empty(q.shape[0] + kk.shape[0], device=q.device, dtype=torch.float32)
                self.I8.sumsq(q, s2[:q.shape[0]])
                self.I8.sumsq(kk, s2[q.shape[0]:])
                qs.append(q)
                ks.append(kk)
                vs.append(v)
                ss.append(s2)
        self._sync_comm(self.comm.all_reduce, ss)       # q_norm / k_norm span all heads
        inner = heads * dh
        outs, gens = [], []
        for k in range(self.n):
            with self._dev(k):
                q, kk, v = qs[k], ks[k], vs[k]
                s, nk = q.shape[0], kk.shape[0]
                mq = min(self.P.GEMM_MQ, s)
                wq, wk = sd[k][f"{name}.qn"], sd[k][f"{name}.kn"]
                pe, kpe = q_pes[k], k_pes[k]
                if pe is not None and kpe is None and s == nk:     # self-attention: one launch, one read of the table
                    qf, kf = self.I8.norm_rope([q, kk], [ss[k][:s], ss[k][s:]], [wq, wk], pe[0], hl, dh, [mq, nk],
                                               inner, eps)
                else:      # as _attention: no rope without pe; k takes kpe, else pe
                    kp = (kpe if kpe is not None else pe) if pe is not None else None
                    qf = self.I8.norm_rope([q], [ss[k][:s]], [wq], pe[0] if pe is not None else None, hl, dh, [mq],
                                           inner, eps)[0]
                    kf = self.I8.norm_rope([kk], [ss[k][s:]], [wk], kp[0] if kp is not None else None, hl, dh, [nk],
                                           inner, eps)[0]
                o = torch.empty(s, hl, dh, device=q.device, dtype=torch.float16)
                outs.append(o)
                gens.append(_i8_chunks_pre(qf, kf.view(1, hl, nk, dh), _bhsd16(v, hl, dh), o, mq, dh ** -0.5))
        qs = ks = vs = ss = None
        return self._attn_out(i, name, xs, outs, gens, hl, dh, res)

    def _attention_av(self, i, name, xs, ctxs, q_pes, k_pes, res):
        """_attention for the audio <-> video cross attentions (SDPA in fp16 in every mode, see I8_ATTN) with the fused
        kernels: q / k / v leave their linears as fp16 where those are int8 (bias in the epilogue), q_norm / k_norm and
        the split-half rope take one pass each (t10_int8.norm_rope) straight into SDPA's [H, S, D] layout, v one copy.
        The stock path does the norm and the rope as torch ops in fp32 over the video side's 14080 rows, then casts."""
        heads, dh, eps = self.spec["attn"][name]
        hl, w = heads // self.n, heads * dh // self.n
        sd = self.shards[i]
        self._q8_reset()
        qs, ks, vs, ss = [], [], [], []
        for k in range(self.n):
            with self._dev(k):
                q = self._lin(xs[k], sd[k][f"{name}.to_q"], sd[k][f"{name}.to_q.b"], f16=True).reshape(-1, w)
                kk = self._lin(ctxs[k], sd[k][f"{name}.to_k"], sd[k][f"{name}.to_k.b"], f16=True).reshape(-1, w)
                v = self._lin(ctxs[k], sd[k][f"{name}.to_v"], sd[k][f"{name}.to_v.b"], f16=True)
                s2 = torch.empty(q.shape[0] + kk.shape[0], device=q.device, dtype=torch.float32)
                self.I8.sumsq(q, s2[:q.shape[0]])
                self.I8.sumsq(kk, s2[q.shape[0]:])
                qs.append(q)
                ks.append(kk)
                vs.append(v)
                ss.append(s2)
        self._sync_comm(self.comm.all_reduce, ss)       # q_norm / k_norm span all heads
        inner = heads * dh
        outs, gens = [], []
        for k in range(self.n):
            with self._dev(k):
                q, kk, v = qs[k], ks[k], vs[k]
                s, nk = q.shape[0], kk.shape[0]
                qf = self.I8.norm_rope([q], [ss[k][:s]], [sd[k][f"{name}.qn"]], q_pes[k][0], hl, dh, [s], inner,
                                       eps)[0].view(hl, s, dh)
                kf = self.I8.norm_rope([kk], [ss[k][s:]], [sd[k][f"{name}.kn"]], k_pes[k][0], hl, dh, [nk], inner,
                                       eps)[0].view(hl, nk, dh)
                o = torch.empty(s, hl, dh, device=q.device, dtype=torch.float16)
                outs.append(o)
                gens.append(_sdpa_chunks(qf, kf, _bhsd16(v, hl, dh)[0], o, min(self.P.GEMM_MQ, s), dh ** -0.5))
        qs = ks = vs = ss = None
        return self._attn_out(i, name, xs, outs, gens, hl, dh, res)

    def _attn_out(self, i, name, xs, outs, gens, hl, dh, res):
        """run the attention generators, then the (gated) out projection and its all-reduce"""
        sd = self.shards[i]
        if self._ov_now and all(g is not None for g in gens):
            return self._attn_out_overlapped(i, name, xs, outs, gens, hl, dh, res)
        live = [k for k, g in enumerate(gens) if g is not None]
        while live:                    # round-robin: one query chunk per card per turn keeps all cards fed
            for k in list(live):
                with self._dev(k):
                    try:
                        next(gens[k])
                    except StopIteration:
                        live.remove(k)
        parts, bias = [], []
        for k in range(self.n):
            with self._dev(k):
                o = outs[k]
                b, s = xs[k].shape[0], xs[k].shape[1]
                if gens[k] is not None:     # fp16 [S, hl, dh] from the fast paths
                    parts.append(self._attn_proj(sd[k], name, xs[k], o.view(1, s, hl * dh)))
                else:
                    if f"{name}.gate" in sd[k]:
                        gl = self._lin(xs[k], sd[k][f"{name}.gate"], sd[k][f"{name}.gate.b"])
                        o = (o.view(b, s, hl, dh) * (2.0 * torch.sigmoid(gl)).unsqueeze(-1)).view(b, s, hl * dh)
                    parts.append(self._lin(o, sd[k][f"{name}.out"], partial=True))
                bias.append(sd[k][f"{name}.out.b"])
        return self._reduce_out(parts, bias, res)

    def _attn_out_overlapped(self, i, name, xs, outs, gens, hl, dh, res=None):
        """overlap_comm with every card on the gemm16 / sdpa16 path: after each query chunk of attention (all cards),
        its rows
        go through the gate and the row-split out projection into one buffer per card, and that slice's all-reduce
        starts on the comm streams while the next chunk's attention runs.  Same values as the path below."""
        sd = self.shards[i]
        s = xs[0].shape[1]
        mq = min(self.P.GEMM_MQ, s)          # _attn_chunks / _sdpa_chunks yield once per query chunk of this many rows
        nout = _nout(sd[0][f"{name}.out"])
        bufs = []
        for k in range(self.n):
            with self._dev(k):
                bufs.append(torch.empty(1, s, nout, device=self.devs[k],
                                        dtype=self._part_dtype(s, xs[k], sd[k][f"{name}.out"])))
        for q0 in range(0, s, mq):
            q1 = min(s, q0 + mq)
            for k in range(self.n):
                with self._dev(k):
                    next(gens[k])
            for k in range(self.n):
                with self._dev(k):
                    self._attn_proj(sd[k], name, xs[k][:, q0:q1], outs[k][q0:q1].reshape(1, q1 - q0, hl * dh),
                                    out=bufs[k][:, q0:q1], m_gate=s)
            self._start_comm(self.comm.all_reduce, [b[:, q0:q1] for b in bufs])
        for g in gens:                       # every chunk was taken: run the generators to their end
            next(g, None)
        self._join_comm()
        return self._post(bufs, [sd[k][f"{name}.out.b"] for k in range(self.n)], res)

    def _ff_overlapped(self, i, name, xs, res=None):
        """overlap_comm: the FFN on row chunks (ff_chunk_tokens, else OVERLAP_ROWS), every card's down projection of
        a chunk written into one buffer per card and all-reduced on the comm streams while the next chunk runs."""
        sd = self.shards[i]
        s = xs[0].shape[-2]
        c = self.ff_chunk_tokens or OVERLAP_ROWS
        nout = _nout(sd[0][f"{name}.down"])
        bufs = []
        for k in range(self.n):
            with self._dev(k):
                bufs.append(torch.empty(1, s, nout, device=self.devs[k],
                                        dtype=self._part_dtype(s, xs[k], sd[k][f"{name}.down"])))
        for s0 in range(0, s, c):
            s1 = min(s, s0 + c)
            for k in range(self.n):
                with self._dev(k):
                    hq = self._ff_hidden8(xs[k][:, s0:s1], sd[k], name, m_gate=s)
                    if hq is not None:
                        self._gemm8(*hq, sd[k][f"{name}.down"], None, True, bufs[k][:, s0:s1])
                    else:
                        h = F.gelu(self._lin(xs[k][:, s0:s1], sd[k][f"{name}.proj"], sd[k][f"{name}.proj.b"],
                                             m_gate=s), approximate="tanh")
                        self._lin(h, sd[k][f"{name}.down"], partial=True, out=bufs[k][:, s0:s1], m_gate=s)
                    del hq
            self._start_comm(self.comm.all_reduce, [b[:, s0:s1] for b in bufs])
        self._join_comm()
        return self._post(bufs, [sd[k][f"{name}.down.b"] for k in range(self.n)], res)

    def _ff(self, i, name, xs, res=None):
        """FFN split by columns.  With ff_chunk_tokens set and more tokens than that, the up/gelu/down runs on row
        chunks of at most ff_chunk_tokens, so the [tokens, inner/n] hidden never exists whole (long stage-2 clips)."""
        self._q8_reset()
        if self._ov_now and xs[0].shape[0] == 1:
            return self._ff_overlapped(i, name, xs, res)
        sd = self.shards[i]
        parts, bias = [], []
        for k in range(self.n):
            with self._dev(k):
                x = xs[k]
                s, c = x.shape[-2], self.ff_chunk_tokens
                spans = [(0, s)] if not c or s <= c else [(s0, min(s, s0 + c)) for s0 in range(0, s, c)]
                outs = []
                for s0, s1 in spans:
                    hq = self._ff_hidden8(x[..., s0:s1, :], sd[k], name)
                    if hq is not None:
                        outs.append(self._gemm8(*hq, sd[k][f"{name}.down"], None, True, None).view(
                            *x.shape[:-2], s1 - s0, -1))
                    else:
                        h = F.gelu(self._lin(x[..., s0:s1, :], sd[k][f"{name}.proj"], sd[k][f"{name}.proj.b"]),
                                   approximate="tanh")
                        outs.append(self._lin(h, sd[k][f"{name}.down"], partial=True))
                    del hq
                parts.append(outs[0] if len(outs) == 1 else torch.cat(outs, dim=-2))
                bias.append(sd[k][f"{name}.down.b"])
                del outs
        return self._reduce_out(parts, bias, res)

    # ---------- the block (mirrors BasicAVTransformerBlock.forward) ----------
    def _unsupported(self, args):
        to = args["transformer_options"]
        sam = args.get("self_attention_mask")
        return (mm.in_training or to.get("stg_skip_self_attn", False) or args["img"][0].dtype != torch.float32
                or isinstance(sam, ltxm.GuideAttentionMask) or isinstance(args.get("attention_mask"), ltxm.GuideAttentionMask))

    def block(self, i, args, extra, module):
        if self._unsupported(args):
            if self.blocks_dropped:
                raise RuntimeError("[p100_ltx_tp] this call needs ComfyUI's own block (STG, a guide mask, training "
                                   "or a non-fp32 stream), whose weights skip_blocks left out: set it off")
            STATS["fallback"] += 1
            self._last = None
            return extra["original_block"](args)
        if self.shards is None:
            self.build()
        if args["img"][0] is not self._last or self._st is None:
            self._begin(args)
        chk = None
        if i in self.check_blocks and (i, args["img"][0].shape[1]) not in self._checked:   # once per block per stage
            self._checked.add((i, args["img"][0].shape[1]))
            chk = {**args, "img": (args["img"][0].clone(), args["img"][1].clone())}
        st, sd, n = self._st, self.shards[i], self.n
        to = args["transformer_options"]
        vx0, ax0 = st[0]["vx"], st[0]["ax"]
        bsz = vx0.shape[0]
        run_vx = to.get("run_vx", True)
        run_ax = to.get("run_ax", True) and ax0.numel() > 0
        run_a2v = run_vx and to.get("a2v_cross_attn", True) and ax0.numel() > 0
        run_v2a = run_ax and to.get("v2a_cross_attn", True)
        sam = args.get("self_attention_mask")
        xadaln = self.spec["cross_attention_adaln"]
        prep = None
        rng = range(n)
        none = [None] * n

        def each(fn):
            out = []
            for k in rng:
                with self._dev(k):
                    out.append(fn(k, st[k], sd[k]))
            return out

        def text_xattn(name, xkey, ckey, tab, ptab, tkey, pkey):
            if xadaln:
                prep = each(lambda k, s, d: (
                    _ada(d[tab], bsz, s[tkey], slice(6, 9)),
                    (d[ptab][None, None] + s[pkey].reshape(bsz, s[pkey].shape[1], 2, -1)).unbind(dim=2)))
                xin = each(lambda k, s, d: (self._adaln_v if xkey == "vx" else _adaln)(s[xkey], prep[k][0][1],
                                                                                       prep[k][0][0]))
                ctx = each(lambda k, s, d: s[ckey] * (1 + prep[k][1][1]) + prep[k][1][0])
            else:
                xin = each(lambda k, s, d: comfy.ldm.common_dit.rms_norm(s[xkey]))
                ctx = [s[ckey] for s in st]
            self._attention(i, name, xin, ctx, [s["attention_mask"] for s in st], none, none, to,
                            getattr(module, name), res=[(s[xkey], prep[k][0][2] if xadaln else None)
                                                        for k, s in enumerate(st)])

        if run_vx:
            ada = each(lambda k, s, d: _ada(d["scale_shift_table"], bsz, s["v_timestep"], slice(0, 2)))
            xin = each(lambda k, s, d: self._adaln_v(s["vx"], ada[k][1], ada[k][0]))
            self._attention(i, "attn1", xin, None, [_to(sam, d) for d in self.devs], [s["v_pe"] for s in st], none,
                            to, module.attn1, res=each(lambda k, s, d: (
                                s["vx"], _ada(d["scale_shift_table"], bsz, s["v_timestep"], slice(2, 3))[0])))
            del xin, ada
            text_xattn("attn2", "vx", "v_context", "scale_shift_table", "prompt_scale_shift_table", "v_timestep",
                       "v_prompt_timestep")

        if run_ax:
            ada = each(lambda k, s, d: G(None, d["audio_scale_shift_table"], bsz, s["a_timestep"], slice(0, 2)))
            xin = each(lambda k, s, d: comfy.ldm.common_dit.rms_norm(s["ax"]) * (1 + ada[k][1]) + ada[k][0])
            self._attention(i, "audio_attn1", xin, None, none, [s["a_pe"] for s in st], none, to, module.audio_attn1,
                            res=each(lambda k, s, d: (s["ax"], G(None, d["audio_scale_shift_table"], bsz,
                                                                 s["a_timestep"], slice(2, 3))[0])))
            del xin, ada
            text_xattn("audio_attn2", "ax", "a_context", "audio_scale_shift_table", "audio_prompt_scale_shift_table",
                       "a_timestep", "a_prompt_timestep")

        if run_a2v or run_v2a:
            axn = each(lambda k, s, d: comfy.ldm.common_dit.rms_norm(s["ax"]))
            if run_a2v:
                def prep_a2v(k, s, d):
                    sa, ha = G(None, d["scale_shift_table_a2v_ca_audio"][:4, :], bsz,
                               s["a_cross_scale_shift_timestep"])[:2]
                    sv, hv = _ada(d["scale_shift_table_a2v_ca_video"][:4, :], bsz,
                                  s["v_cross_scale_shift_timestep"])[:2]
                    return self._adaln_v(s["vx"], sv, hv), axn[k] * (1 + sa) + ha
                xs = each(prep_a2v)
                self._attention(i, "audio_to_video_attn", [x[0] for x in xs], [x[1] for x in xs], none,
                                [s["v_cross_pe"] for s in st], [s["a_cross_pe"] for s in st], to,
                                module.audio_to_video_attn, res=each(lambda k, s, d: (s["vx"], _ada(
                                    d["scale_shift_table_a2v_ca_video"][4:, :], bsz, s["v_cross_gate_timestep"])[0])))
                del xs
            if run_v2a:
                def prep_v2a(k, s, d):
                    sa, ha = G(None, d["scale_shift_table_a2v_ca_audio"][:4, :], bsz,
                               s["a_cross_scale_shift_timestep"])[2:4]
                    sv, hv = _ada(d["scale_shift_table_a2v_ca_video"][:4, :], bsz,
                                  s["v_cross_scale_shift_timestep"])[2:4]
                    return axn[k] * (1 + sa) + ha, self._adaln_v(s["vx"], sv, hv)
                xs = each(prep_v2a)
                self._attention(i, "video_to_audio_attn", [x[0] for x in xs], [x[1] for x in xs], none,
                                [s["a_cross_pe"] for s in st], [s["v_cross_pe"] for s in st], to,
                                module.video_to_audio_attn, res=each(lambda k, s, d: (s["ax"], G(
                                    None, d["scale_shift_table_a2v_ca_audio"][4:, :], bsz,
                                    s["a_cross_gate_timestep"])[0])))
                del xs
            del axn

        if run_vx:
            ada = each(lambda k, s, d: _ada(d["scale_shift_table"], bsz, s["v_timestep"], slice(3, 5)))
            xin = each(lambda k, s, d: self._adaln_v(s["vx"], ada[k][1], ada[k][0]))
            self._ff(i, "ff", xin, res=each(lambda k, s, d: (
                s["vx"], _ada(d["scale_shift_table"], bsz, s["v_timestep"], slice(5, 6))[0])))
            del xin, ada
        if run_ax:
            ada = each(lambda k, s, d: G(None, d["audio_scale_shift_table"], bsz, s["a_timestep"], slice(3, 5)))
            xin = each(lambda k, s, d: comfy.ldm.common_dit.rms_norm(s["ax"]) * (1 + ada[k][1]) + ada[k][0])
            self._ff(i, "audio_ff", xin, res=each(lambda k, s, d: (
                s["ax"], G(None, d["audio_scale_shift_table"], bsz, s["a_timestep"], slice(5, 6))[0])))
            del xin, ada

        self._last = vx0
        if chk is not None:
            self._check(i, chk, extra, vx0, ax0)
        return {"img": (vx0, ax0)}

    def _check(self, i, chk, extra, vx, ax):
        """Run ComfyUI's own block on the same inputs twice: as the single-card path runs it (the fp16 hook's 16F
        linears, the graph's attention) and all-fp32 (ATen linear, no attention override), and log how far TP and the
        single-card path each are from the fp32 block.  The 16F paths round differently (TP splits K for the
        row-split linears), so TP vs single-card alone cannot tell rounding from a bug; TP vs fp32 next to
        single-card vs fp32 can."""
        def run(fp32):
            a = {**chk, "img": (chk["img"][0].clone(), chk["img"][1].clone())}
            if not fp32:
                return extra["original_block"](a)["img"]
            to = {k: v for k, v in chk["transformer_options"].items() if k != "optimized_attention_override"}
            saved = F.linear
            F.linear = torch._C._nn.linear
            try:
                return extra["original_block"]({**a, "transformer_options": to})["img"]
            finally:
                F.linear = saved

        def rel(a, b):
            return ((a - b).abs().max() / b.abs().max().clamp_min(1e-12)).item() if a.numel() else float("nan")

        r16, r32 = run(False), run(True)
        res = {"tp_vs_prod": (rel(vx, r16[0]), rel(ax, r16[1])), "tp_vs_fp32": (rel(vx, r32[0]), rel(ax, r32[1])),
               "prod_vs_fp32": (rel(r16[0], r32[0]), rel(r16[1], r32[1]))}
        STATS["checks"].append((i, vx.shape[1], res))
        log.info("[p100_ltx_tp] check block %d (%d tokens), max|diff|/max|ref| video/audio: tp vs single-card %.3g/%.3g"
                 " | tp vs fp32 %.3g/%.3g | single-card vs fp32 %.3g/%.3g", i, vx.shape[1], *res["tp_vs_prod"],
                 *res["tp_vs_fp32"], *res["prod_vs_fp32"])

    def patch(self, i, module):
        def run(args, extra):
            return self.block(i, args, extra, module)
        return run


_FP16_MAX_ROW = 32768.0


def _linear16(mod, x):
    """mod(x) with fp16 inputs and fp32 output (fp32 accumulation): a row whose values exceed fp16's range is scaled
    into it first and the output scaled back, as in p100_te_split."""
    x2 = x.reshape(-1, x.shape[-1])
    s = (x2.abs().amax(1, keepdim=True) / _FP16_MAX_ROW).clamp_(min=1)
    xh = (x2 / s).half()
    if getattr(type(mod), "cast_bias_weight", None) is not None:      # ComfyUI-GGUF layers dequantize here
        w, b = mod.cast_bias_weight(xh, dtype=torch.float16, bias_dtype=torch.float32)
    else:
        w, b = comfy.ops.cast_bias_weight(mod, xh, dtype=torch.float16, bias_dtype=torch.float32)
    y = torch.ops.aten.mm.dtype(xh, w.t(), torch.float32).mul_(s)
    if b is not None:
        y += b
    return y.reshape(*x.shape[:-1], y.shape[-1])


class _CondCache:
    """preprocess_text_embeds that remembers its last few results.  LTX-2.5's text connectors (8 transformer blocks
    over 1024 tokens, ~4 TFLOP, run in fp32 on cards without bf16: ~0.9 s on a T10) turn each prompt into the
    cross-attention context when a sampler starts, so the second stage of a two-stage graph repeats the first
    stage's work on the same prompts.  A hit needs the same input tensor exactly; inputs and outputs are kept in RAM.
    connector16: a miss runs the connectors' linears with fp16 inputs and fp32 output.  The linears are shared with
    the model the node was given, so they are wrapped only for that call."""
    def __init__(self, dm, connector16=False, n=4):
        self.orig, self.n, self.items, self.hits = dm.preprocess_text_embeds, n, [], 0
        self.lins = []
        if connector16:
            for name in ("video_embeddings_connector", "audio_embeddings_connector", "caption_projection",
                         "audio_caption_projection"):
                sub = getattr(dm, name, None)
                if isinstance(sub, torch.nn.Module):
                    self.lins += [m for m in sub.modules() if isinstance(m, torch.nn.Linear)]

    @contextlib.contextmanager
    def _fp16(self, dev):
        if not self.lins or dev.type != "cuda":
            yield
            return
        saved = [lin.__dict__.get("forward") for lin in self.lins]

        def fwd(lin, orig, x, *a, **k):
            return _linear16(lin, x) if x.dtype == torch.float32 and x.is_cuda and not a and not k else orig(x, *a, **k)
        for lin in self.lins:
            lin.forward = functools.partial(fwd, lin, lin.forward)
        try:
            yield
        finally:
            for lin, f in zip(self.lins, saved):
                if f is None:
                    del lin.forward
                else:
                    lin.forward = f

    def __call__(self, context, unprocessed=False, **kw):
        if kw:
            return self.orig(context, unprocessed=unprocessed, **kw)
        c = context.detach().cpu()
        for ci, ui, out in self.items:
            if ui == unprocessed and ci.shape == c.shape and ci.dtype == c.dtype and torch.equal(ci, c):
                self.hits += 1
                return out.to(context.device)
        with self._fp16(context.device):
            out = self.orig(context, unprocessed=unprocessed)
        self.items = [(c, unprocessed, out.detach().cpu())] + self.items[:self.n - 1]
        return out


class _Null:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def spec_from_model(dm):
    b0 = dm.transformer_blocks[0]
    return {"attn": {name: (getattr(b0, name).heads, getattr(b0, name).dim_head, getattr(b0, name).q_norm.eps)
                     for name in ATTNS},
            "ff": {"ff": b0.ff.net[0].proj.out_features, "audio_ff": b0.audio_ff.net[0].proj.out_features},
            "nblocks": len(dm.transformer_blocks), "cross_attention_adaln": bool(b0.cross_attention_adaln)}


class LTXAVTensorParallel:
    @classmethod
    def INPUT_TYPES(cls):
        names = []
        if folder_paths:
            for key in ("unet_gguf", "diffusion_models"):
                try:
                    names += [n for n in folder_paths.get_filename_list(key) if n.endswith(".gguf") and n not in names]
                except Exception:  # noqa: BLE001 - folder key not registered
                    pass
        return {"required": {
            "model": ("MODEL",),
            "unet_name": (names,),
            "devices": ("STRING", {"default": "cuda:0,cuda:1,cuda:2,cuda:3"}),
            "attention": (list(ATTENTION_MODES), {"default": "gemm16"}),
            "linear16": (["auto", "on", "off"], {"default": "auto"}),
            "reduce16": ("BOOLEAN", {"default": True}),
            "release": (["at_decode", "after_sampling"], {"default": "after_sampling"}),
            "check_blocks": ("STRING", {"default": ""}),
        }, "optional": {
            # True: the sampler gets a copy of the model without the 48 blocks (p100_h3_tp.without_blocks), so the
            # loader never copies their ~18 GB to a card and back to RAM.  Ignored when check_blocks is set (the check
            # runs ComfyUI's own block); the stock-block fallback (STG, guide masks) then raises instead of running.
            "skip_blocks": ("BOOLEAN", {"default": True}),
            # 0 = off.  Else the FFN runs on row chunks of at most this many tokens whenever a pass has more, which
            # bounds its [tokens, inner/n] hidden (e.g. 8192 leaves stage 1 untouched and chunks a 10 s stage 2).
            "ff_chunk_tokens": ("INT", {"default": 0, "min": 0, "max": 1 << 20, "step": 256}),
            # True: the big row-split linears (attention out projections, FFN down) are all-reduced in row chunks on
            # a second CUDA stream while the next chunk computes.  Same values; pays off on slow links (two cards
            # through the chipset: docs/results.md).
            "overlap_comm": ("BOOLEAN", {"default": False}),
            # on: int8 tensor cores for the video-side linears on Turing (sm_75: T10, T4); off elsewhere or "off".
            "int8": (["off", "on"], {"default": "off"}),
            # comma-separated linears that stay 16F with int8 on (names: p100_ltx_tp.I8_LINEARS)
            "int8_skip": ("STRING", {"default": I8_SKIP_DEFAULT}),
            # True: the text connectors' linears (the prompt -> cross-attention context step at each sampler's
            # start, ~4 TFLOP per prompt) take fp16 inputs and return fp32, instead of ComfyUI's fp32 compute on
            # cards without bf16 (Turing: tensor cores, ~5x faster GEMMs).  Their results are cached either way.
            "connector16": ("BOOLEAN", {"default": False}),
            # True: ComfyUI's soft_empty_cache (after every model load / unload) keeps torch's cached GPU blocks
            # instead of returning them to the driver: ~2 s per clip on two T10s.  For the whole ComfyUI process
            # once set; memory allocated outside torch (other custom nodes' own cudaMalloc) may then find less free.
            "keep_cuda_cache": ("BOOLEAN", {"default": False}),
        }}

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "apply"
    CATEGORY = "advanced/model"
    DESCRIPTION = "LTX-2.5 AV DiT split over several GPUs by heads/ffn (tensor parallel, NCCL all-reduce)."

    def apply(self, model, unet_name, devices, attention, linear16, reduce16, release, check_blocks, skip_blocks=True,
              ff_chunk_tokens=0, overlap_comm=False, int8="off", int8_skip=I8_SKIP_DEFAULT, connector16=False,
              keep_cuda_cache=False):
        if keep_cuda_cache:
            _install_keep_cache()
        _KEEP_CACHE[0] = bool(keep_cuda_cache)
        dm = model.get_model_object("diffusion_model")
        if not isinstance(dm, ltxav.LTXAVModel):
            raise ValueError("LTXAVTensorParallel needs an LTX-2.x audio-video model")
        if any(k.startswith("diffusion_model.transformer_blocks.") for k in model.patches):
            raise ValueError("LTXAVTensorParallel does not support weight patches (LoRA) on the transformer blocks")
        path = None
        for key in ("unet_gguf", "diffusion_models"):
            try:
                path = folder_paths.get_full_path(key, unet_name)
            except Exception:  # noqa: BLE001
                path = None
            if path:
                break
        if not path:
            raise FileNotFoundError(unet_name)
        checks = [int(c) for c in check_blocks.replace(" ", "").split(",") if c]
        skip = skip_blocks and not checks
        m = _mod("p100_h3_tp", "p100_h3_tp.py").without_blocks(model, "transformer_blocks") if skip else model.clone()
        tp = LTXTensorParallel(lambda: GGUFSource(path), [d.strip() for d in devices.split(",") if d.strip()],
                               spec_from_model(dm), attention=attention, linear16=linear16, reduce16=reduce16,
                               release=release, keep_model=m.model, check_blocks=checks,
                               ff_chunk_tokens=ff_chunk_tokens, overlap_comm=overlap_comm, int8=int8,
                               int8_skip=int8_skip)
        tp.blocks_dropped = skip
        if hasattr(dm, "preprocess_text_embeds") and not any("embeddings_connector" in k or "caption_projection" in k
                                                              for k in model.patches):
            tp.cond_cache = _CondCache(m.get_model_object("diffusion_model"), connector16)
            m.add_object_patch("diffusion_model.preprocess_text_embeds", tp.cond_cache)
        for i, blk in enumerate(dm.transformer_blocks):
            m.set_model_patch_replace(tp.patch(i, blk), "dit", "double_block", i)
        m.add_callback(comfy.patcher_extension.CallbacksMP.ON_CLEANUP, tp.on_cleanup)

        log.info("[p100_ltx_tp] devices=%s attention=%s linear16=%s reduce16=%s release=%s checks=%s skip_blocks=%s "
                 "ff_chunk_tokens=%d overlap_comm=%s int8=%s (sampler's model %.2f GiB)", devices, attention, linear16,
                 reduce16, release, checks, skip, ff_chunk_tokens, overlap_comm, "on" if tp.lin8 else "off",
                 m.model_size() / 2**30)
        return (m,)


# ComfyUI registers custom-node files under their full path; p100_vae_parallel finds release_all() by this short name.
sys.modules.setdefault("p100_ltx_tp", sys.modules[__name__])

NODE_CLASS_MAPPINGS = {"LTXAVTensorParallel": LTXAVTensorParallel}
NODE_DISPLAY_NAME_MAPPINGS = {"LTXAVTensorParallel": "LTX-2 AV Tensor Parallel (multi-GPU)"}
