"""Card-to-card cost of tensor-parallel H3 on a multi-GPU box (one process).  Run this before anything else.

    python bench/bench_comm.py [S=38400]

1. P2P correctness: every ordered pair copies 64 MiB of random data and compares.  Some PCIe-switch + IOMMU setups
   corrupt peer-to-peer copies silently; with tensor parallelism that shows up as black or garbled clips.  If a pair
   fails, fix P2P (or disable it, e.g. NCCL_P2P_DISABLE=1) before running the nodes.
2. Pairwise P2P bandwidth (one copy at a time) and a concurrent ring (all cards send at once).
3. All-reduce of the [S, 5376] block output that TP needs twice per block: torch.cuda.nccl (bundled NCCL, fp32 and
   fp16) vs a hand-rolled reduce-scatter + all-gather over P2P copies on side streams.
"""
import sys
import time

import torch
import torch.cuda.nccl as nccl

S = int(sys.argv[1]) if len(sys.argv) > 1 else 38400
HID = 5376
N = torch.cuda.device_count()
devs = [torch.device(f"cuda:{i}") for i in range(N)]
print(f"{N} devices: {[torch.cuda.get_device_name(i) for i in range(N)]}", flush=True)
print("can_access_peer:", [[int(torch.cuda.can_device_access_peer(i, j)) if i != j else 1 for j in range(N)]
                           for i in range(N)], flush=True)


def sync_all():
    for d in devs:
        torch.cuda.synchronize(d)


def timed(fn, reps=3):
    fn()
    sync_all()
    ts = []
    for _ in range(reps):
        t0 = time.time()
        fn()
        sync_all()
        ts.append(time.time() - t0)
    return min(ts)


# 1. correctness
bad = 0
for i in range(N):
    src = torch.randn(16 << 20, device=devs[i])            # 64 MiB fp32
    for j in range(N):
        if i == j:
            continue
        dst = src.to(devs[j])
        ok = torch.equal(dst.to(devs[i]), src)
        bad += not ok
        if not ok:
            print(f"CORRUPT {i}->{j}", flush=True)
print(f"P2P correctness: {N * (N - 1) - bad}/{N * (N - 1)} pairs exact", flush=True)

# 2. bandwidth
nbytes = S * HID * 4
bufs = [torch.randn(S, HID, device=d) for d in devs]
outs = [torch.empty(S, HID, device=d) for d in devs]
for i, j in [(i, j) for i, j in ((0, 1), (1, 0), (0, 3), (2, 3)) if j < N]:
    t = timed(lambda: outs[j].copy_(bufs[i], non_blocking=True))
    print(f"P2P {i}->{j} {nbytes / 2**20:.0f} MiB: {t * 1e3:.1f} ms = {nbytes / t / 1e9:.2f} GB/s", flush=True)
streams = [torch.cuda.Stream(d) for d in devs]


def ring():
    for i in range(N):
        with torch.cuda.stream(streams[i]):
            outs[(i + 1) % N].copy_(bufs[i], non_blocking=True)


t = timed(ring)
print(f"ring (all {N} send at once): {t * 1e3:.1f} ms = {nbytes / t / 1e9:.2f} GB/s per link, "
      f"{N * nbytes / t / 1e9:.2f} GB/s total", flush=True)

# 3. all-reduce
ref = sum(b.double().to(devs[0]) for b in bufs).float()
for dt in (torch.float32, torch.float16):
    xs = [(b * (0.01 if dt == torch.float16 else 1)).to(dt) for b in bufs]
    try:
        def ar():
            nccl.all_reduce(xs)
        t = timed(ar, reps=1)   # in place: re-running would compound
        err = ((xs[0].float() / (0.01 if dt == torch.float16 else 1) - ref).norm() / ref.norm()).item()
        print(f"nccl all_reduce {str(dt)[6:]}: {t * 1e3:.1f} ms (bus {2 * (N - 1) / N * S * HID * xs[0].element_size() / t / 1e9:.2f} GB/s) "
              f"rel err {err:.1e} (incl. warm-up run)", flush=True)
        xs = [(b * (0.01 if dt == torch.float16 else 1)).to(dt) for b in bufs]
        sync_all()
        t0 = time.time()
        nccl.all_reduce(xs)
        sync_all()
        t = time.time() - t0
        print(f"nccl all_reduce {str(dt)[6:]} warm: {t * 1e3:.1f} ms", flush=True)
    except Exception as e:  # noqa: BLE001
        print(f"nccl all_reduce {dt}: FAILED {type(e).__name__}: {e}", flush=True)
    del xs

# hand-rolled: reduce-scatter (card j owns rows chunk j, pulls the other three partials), then all-gather
rows = [S * j // N for j in range(N + 1)]
recv = [[torch.empty(rows[j + 1] - rows[j], HID, device=devs[j]) for _ in range(N - 1)] for j in range(N)]


def manual(xs):
    ev = [torch.cuda.Event() for _ in range(N)]
    for i in range(N):
        ev[i].record(torch.cuda.current_stream(devs[i]))
    for j in range(N):          # owner j pulls chunk j from every other card on its side stream
        with torch.cuda.device(devs[j]), torch.cuda.stream(streams[j]):
            streams[j].wait_event(ev[j])
            k = 0
            for i in range(N):
                if i == j:
                    continue
                streams[j].wait_event(ev[i])
                recv[j][k].copy_(xs[i][rows[j]:rows[j + 1]], non_blocking=True)
                k += 1
            for r in recv[j]:
                xs[j][rows[j]:rows[j + 1]].add_(r)
    done = [torch.cuda.Event() for _ in range(N)]
    for j in range(N):
        done[j].record(streams[j])
    for i in range(N):          # every card pulls the reduced chunks it does not own
        with torch.cuda.device(devs[i]), torch.cuda.stream(streams[i]):
            for j in range(N):
                if i == j:
                    continue
                streams[i].wait_event(done[j])
                xs[i][rows[j]:rows[j + 1]].copy_(xs[j][rows[j]:rows[j + 1]], non_blocking=True)
    for i in range(N):
        torch.cuda.current_stream(devs[i]).wait_stream(streams[i])


xs = [b.clone() for b in bufs]
sync_all()
t0 = time.time()
manual(xs)
sync_all()
t = time.time() - t0
err = max(((x.to(devs[0]) - ref).norm() / ref.norm()).item() for x in xs)
print(f"manual RS+AG fp32: {t * 1e3:.1f} ms, max rel err over cards {err:.1e}", flush=True)
xs = [b.clone() for b in bufs]
sync_all()
t0 = time.time()
manual(xs)
sync_all()
print(f"manual RS+AG fp32 warm: {(time.time() - t0) * 1e3:.1f} ms", flush=True)
