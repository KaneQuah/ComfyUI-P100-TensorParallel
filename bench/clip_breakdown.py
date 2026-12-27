#!/usr/bin/env python3
"""Per-stage timeline of each clip in a ComfyUI log, with each card's busy SM clock in that stage.

    python bench/clip_breakdown.py comfy.log [clocks.csv]

comfy.log: ComfyUI's console output from a run with P100TP_TIMERS=1 (bench/clip_bench.py writes both files).
clocks.csv: nvidia-smi CSV with a header (timestamp, index, clocks.sm or clocks.current.sm, utilization.gpu), e.g.
  nvidia-smi --query-gpu=timestamp,index,clocks.sm,power.draw,temperature.gpu,utilization.gpu --format=csv -lms 500

Each clip ends at ComfyUI's "Prompt executed in ... seconds" line; the first clip of a fresh server is the cold one.
Listed per clip: every node over 50 ms with its busy clock per card, ComfyUI's load / unload / cache-flush / encode
time summed by call (from the [phase] lines), the LTX sampler's per-step times, and the shard read, shard build and
multi-GPU decode lines the nodes log.  Busy = utilization over 50%.
"""
import collections
import csv
import datetime
import re
import sys

ANSI = re.compile(r"\x1b\[[0-9;]*m")
PHASES = ("soft_empty_cache", "load_models_gpu", "free_memory", "VAE.__init__", "CLIP.load_model",
          "SDClipModel.forward", "process_conds", "VideoFromComponents.save_to", "VAE.decode")


def read_clocks(path):
    """[(epoch s, card, sm MHz, util %)] from an nvidia-smi CSV with a header."""
    if not path:
        return []
    rows = list(csv.reader(open(path)))
    head = [h.strip().split(" [")[0] for h in rows[0]]
    col = {h: i for i, h in enumerate(head)}
    sm = col.get("clocks.sm", col.get("clocks.current.sm"))
    out = []
    for r in rows[1:]:
        try:
            ts = r[col["timestamp"]].strip()
            t = datetime.datetime.strptime(ts[:19], "%Y/%m/%d %H:%M:%S").timestamp() + float("0" + ts[19:].strip())
            out.append((t, int(r[col["index"]]), float(r[sm].split()[0]), float(r[col["utilization.gpu"]].split()[0])))
        except (ValueError, IndexError, KeyError):
            continue
    return out


def busy_clock(rows, t0, t1):
    cards = sorted({r[1] for r in rows})
    out = []
    for c in cards:
        v = [r[2] for r in rows if r[1] == c and t0 - 0.5 <= r[0] <= t1 + 0.5 and r[3] > 50]
        out.append(f"{sum(v) / len(v):.0f}" if v else "-")
    return "/".join(out) if out else ""


def clips(log_path):
    res, nodes, extra, seen = [], collections.OrderedDict(), collections.OrderedDict(), set()
    for line in open(log_path, errors="replace"):
        line = ANSI.sub("", line)
        m = re.search(r"\[nodetimer\] (\S+) (\S+) start ([\d.]+) took ([\d.]+)", line)
        if m:
            nodes[m.group(1)] = (m.group(2), float(m.group(3)), float(m.group(4)))
            continue
        m = re.search(r"\[phase\] +(\S+) ([\d.]+) s \(at ([\d.]+)\)", line)
        if m:
            k, d, at = m.group(1), float(m.group(2)), m.group(3)
            if k in PHASES and (k, at) not in seen:
                seen.add((k, at))
                extra[k] = extra.get(k, 0.0) + d
            continue
        m = re.search(r"forward \d+: ([\d.]+) s \((\d+) video tokens", line)
        if m:
            extra.setdefault(f"sampler steps at {m.group(2)} video tokens", []).append(float(m.group(1)))
        m = re.search(r"read (\d+) blocks, ([\d.]+) GiB in ([\d.]+) s", line)
        if m:
            extra["shard read"] = float(m.group(3))
        m = re.search(r"built (\d+) blocks .* in ([\d.]+) s", line)
        if m:
            extra["shard build"] = float(m.group(2))
        m = re.search(r"p100_vae_parallel: .* in ([\d.]+) s .*busy ([\d.]+)/([\d.]+) s, last tile done at ([\d.]+)", line)
        if m:
            extra["decode (tile pool)"] = float(m.group(1))
            extra["decode tail after the last tile"] = float(m.group(1)) - float(m.group(4))
            extra["decode cards busy"] = f"{m.group(2)} / {m.group(3)} s"
        m = re.search(r"Prompt executed in ([\d.]+) seconds", line)
        if m:
            res.append((float(m.group(1)), nodes, extra))
            nodes, extra, seen = collections.OrderedDict(), collections.OrderedDict(), set()
    return res


def report(log_path, clocks_path=None):
    rows = read_clocks(clocks_path)
    out = []
    for i, (total, nodes, extra) in enumerate(clips(log_path)):
        out.append(f"clip {i + 1} ({'cold' if i == 0 else 'warm'}): {total:.1f} s (Prompt executed)")
        if not nodes:
            out.append("  no [nodetimer] lines: start ComfyUI with P100TP_TIMERS=1 for the per-stage view")
            continue
        clk = " SM MHz per card" if rows else ""
        for k, (cls, st, took) in nodes.items():
            if took >= 0.05:
                c = busy_clock(rows, st, st + took)
                out.append(f"  {k:6s} {cls:34s} {took:7.2f} s" + (f"   {c:>11s}" if rows else ""))
        for k, v in extra.items():
            if isinstance(v, list):
                out.append(f"    · {k:38s} n={len(v)} sum {sum(v):.1f} s: " + " ".join(f"{x:.2f}" for x in v))
            elif isinstance(v, str):
                out.append(f"    · {k:38s} {v}")
            elif v >= 0.1 or k.startswith("decode"):
                out.append(f"    · {k:38s} {v:.2f} s")
        if rows:
            first = min(v[1] for v in nodes.values())
            last = max(v[1] + v[2] for v in nodes.values())
            out.append(f"  whole clip, busy{clk}: {busy_clock(rows, first, last)}")
    return "\n".join(out) if out else f"no finished clips in {log_path}"


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    print(report(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None))
