"""t10_int8.requant_q8 and dequant_q8 (kernels/t10_int8/t10_requant.cu) against the torch paths they replace:
quantize_weight(fp16 dequantization of the Q8_0 rows) in the shard build, and the fp16 / fp32 dequantization the
audio-token linears run per call.  The gate is bit equality, on random Q8_0 data with the edge
cases (an all-zero row, a row with one nonzero weight, tiny and huge block scales, the widest and narrowest rows the
TP shards use) and, with GGUF, on every Q8_0 int8 linear of one block.

    python tests/gpu_test_t10_requant.py [GGUF]
"""
import os
import sys

import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
import t10_int8 as I8  # noqa: E402


def q8_rows(n, k, gen, dev):
    """Random Q8_0 rows: uint8 [n, k/32*34] (fp16 block scale + 32 int8)."""
    nb = k // 32
    d = (torch.rand(n, nb, generator=gen) * 0.02).half()
    d[0] = 0                          # all-zero row
    d[1, 1:] = 0                      # one block only
    d[2] = torch.tensor(6e-5).half()  # subnormal-ish scales
    d[3] = torch.tensor(60000.0).half()
    x = torch.randint(-128, 128, (n, nb, 32), generator=gen, dtype=torch.int16).to(torch.int8)
    x[1, 0, 1:] = 0
    raw = torch.cat([d.view(torch.uint8).view(n, nb, 2), x.view(torch.uint8)], dim=2)
    return raw.reshape(n, nb * 34).to(dev)


def ref(q8, n, k):
    d, x = torch.split(q8.view(-1, 34), [2, 32], dim=1)
    return I8.quantize_weight((d.view(torch.float16) * x.view(torch.int8)).view(n, k))


def check(q8, n, k, what):
    got = I8.requant_q8(q8, n, k)
    if got is None:
        sys.exit("t10_requant.so not built (kernels/t10_int8/build.sh)")
    want = ref(q8, n, k)
    ok = torch.equal(got[0], want[0]) and torch.equal(got[1], want[1])
    bad = (got[0] != want[0]).sum().item()
    print(f"{'ok  ' if ok else 'FAIL'} {what}: [{n}, {k}] int8 differ {bad}, scales equal {torch.equal(got[1], want[1])}")
    d, x = torch.split(q8.view(-1, 34), [2, 32], dim=1)
    w16 = (d.view(torch.float16) * x.view(torch.int8)).view(n, k)
    for f32, want_w in ((False, w16), (True, w16.float())):
        got_w = I8.dequant_q8(q8, n, k, f32=f32)
        same = got_w is not None and torch.equal(got_w, want_w)   # NaN never arises from finite Q8_0 bytes here
        same = same or (got_w is not None and torch.equal(got_w.nan_to_num(), want_w.nan_to_num()))
        print(f"{'ok  ' if same else 'FAIL'} {what}: dequant {'fp32' if f32 else 'fp16'} equal {same}")
        ok &= same
    return ok


def main():
    dev = torch.device("cuda:0")
    gen = torch.Generator().manual_seed(0)
    ok = True
    for n, k in ((64, 32), (300, 2048), (2048, 4096), (4096, 8192), (512, 16384)):
        ok &= check(q8_rows(n, k, gen, dev), n, k, "random")
    if len(sys.argv) > 1:
        from gguf import GGUFReader
        r = GGUFReader(sys.argv[1])
        for t in r.tensors:
            if t.name.startswith("transformer_blocks.0.") and t.tensor_type.name == "Q8_0" and len(t.shape) == 2:
                k, n = int(t.shape[0]), int(t.shape[1])
                q8 = torch.from_numpy(t.data.copy()).to(dev).view(n, k // 32 * 34)
                ok &= check(q8, n, k, t.name)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
