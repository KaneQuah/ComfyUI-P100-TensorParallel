#!/usr/bin/env python3
"""Time a ComfyUI graph cold and warm, with a per-stage breakdown and each card's clock.  Writes everything to --out.

    python bench/clip_bench.py --comfyui /path/to/ComfyUI \\
        --evict /path/to/ComfyUI/models/text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors

What it does:
  1. Records a host check (load, free memory, IO pressure, GPUs, power limits, driver, versions) in summary.txt.
     Other jobs' disk reads or a full page cache change the result; look at it before trusting a number.
  2. Drops the --evict files from the page cache (posix_fadvise, no root needed), so the cold clip reads them from
     disk as after a reboot.  On a 64 GB host a cached text encoder can also run the cold load out of memory.
  3. Starts a fresh ComfyUI through tools/launch_comfyui.py with P100TP_TIMERS=1 (bench/comfy_timers.py) and the
     flags the T10 numbers were measured with; logs nvidia-smi every 500 ms to clocks.csv.
  4. Queues the graph --runs times (default 2: cold, then warm).  Run 2 onwards appends " Take N." to the prompt and
     adds 100 per run to every seed, so the text encode and the sampling run again.
  5. Stops ComfyUI and prints the per-clip breakdown (bench/clip_breakdown.py) next to the wall times.

--url attaches to a ComfyUI you started yourself instead (no eviction, no restart; pass --log with its console
output, started with P100TP_TIMERS=1, for the per-stage view).  Extra ComfyUI arguments go after "--".
"""
import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import clip_breakdown  # noqa: E402

PRECISION = "--bf16-unet --fp16-text-enc --fp16-vae"   # Turing: no bf16 tensor cores
SMI_FIELDS = "timestamp,index,clocks.sm,power.draw,temperature.gpu,utilization.gpu,clocks_event_reasons.active"


def sh(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=20).stdout.strip()
    except Exception as e:
        return f"({e.__class__.__name__})"


def host_check(comfyui):
    mem = {ln.split(":")[0]: int(ln.split()[1]) // 1048576 for ln in open("/proc/meminfo") if ":" in ln}
    try:
        io = open("/proc/pressure/io").readline().strip()
    except OSError:
        io = "n/a"
    lines = [
        f"date        {time.strftime('%Y-%m-%d %H:%M:%S')}",
        f"load        {open('/proc/loadavg').read().split()[:3]}",
        f"memory GB   total {mem.get('MemTotal')}, free {mem.get('MemFree')}, available {mem.get('MemAvailable')}, "
        f"page cache {mem.get('Cached')}",
        f"io pressure {io}",
        "gpus        " + sh(["nvidia-smi", "--query-gpu=index,name,power.limit,pcie.link.gen.current,"
                             "pcie.link.width.current,temperature.gpu", "--format=csv,noheader"]).replace("\n", "\n            "),
        f"driver      {sh(['nvidia-smi', '--query-gpu=driver_version', '--format=csv,noheader']).splitlines()[:1]}",
        f"this repo   {sh(['git', '-C', REPO, 'log', '-1', '--format=%h %s'])}  {sh(['git', '-C', REPO, 'status', '--short']) and '(local changes)'}",
    ]
    if comfyui:
        lines.append(f"ComfyUI     {sh(['git', '-C', comfyui, 'log', '-1', '--format=%h %cd', '--date=short'])}")
    return "\n".join(lines)


def evict(paths):
    for p in paths:
        fd = os.open(p, os.O_RDONLY)
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)
        print(f"dropped from page cache: {p}")


def start_monitor(path):
    cmd = ["nvidia-smi", f"--query-gpu={SMI_FIELDS}", "--format=csv", "-lms", "500"]
    if subprocess.run(cmd[:3] + ["--format=csv,noheader"], capture_output=True).returncode:
        cmd[1] = cmd[1].replace("clocks_event_reasons", "clocks_throttle_reasons")   # older drivers
    return subprocess.Popen(cmd, stdout=open(path, "w"), stderr=subprocess.DEVNULL)


def call(url, path, body=None):
    req = urllib.request.Request(url + path, data=json.dumps(body).encode() if body is not None else None,
                                 headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=60).read())


def queue(url, graph, prompt_node, i):
    g = json.loads(json.dumps(graph))
    if i:
        for node in g.values():
            ins = node.get("inputs", {}) if isinstance(node, dict) else {}
            for k in ("noise_seed", "seed"):
                if isinstance(ins.get(k), int):
                    ins[k] += 100 * i
        if prompt_node in g:
            g[prompt_node]["inputs"]["text"] += f" Take {i + 1}."
    g = {k: v for k, v in g.items() if not k.startswith("_")}
    t0 = time.time()
    pid = call(url, "/prompt", {"prompt": g})["prompt_id"]
    while True:
        h = call(url, "/history/" + pid)
        if pid in h and h[pid]["status"].get("completed") is not None:
            return time.time() - t0, h[pid]["status"]
        time.sleep(0.5)


def main():
    argv = sys.argv[1:]
    extra = argv[argv.index("--") + 1:] if "--" in argv else []
    argv = argv[:argv.index("--")] if "--" in argv else argv
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--comfyui", help="ComfyUI folder: start a fresh ComfyUI from it")
    ap.add_argument("--url", help="attach to a running ComfyUI instead, e.g. http://127.0.0.1:8188")
    ap.add_argument("--log", help="with --url: that ComfyUI's console log, for the per-stage view")
    ap.add_argument("--graph", default=os.path.join(REPO, "examples", "ltx25_t2v_2xt10_api.json"))
    ap.add_argument("--runs", type=int, default=2)
    ap.add_argument("--prompt-node", default="tenc", help="graph node whose text gets ' Take N.' from run 2 on")
    ap.add_argument("--evict", nargs="*", default=[], help="files to drop from page cache before ComfyUI starts")
    ap.add_argument("--precision", default=PRECISION, help=f"ComfyUI precision flags (default: {PRECISION})")
    ap.add_argument("--port", type=int, default=8188)
    ap.add_argument("--out", default="clip-bench-" + time.strftime("%Y%m%d-%H%M%S"))
    a = ap.parse_args(argv)
    if bool(a.comfyui) == bool(a.url):
        ap.error("give --comfyui (start a fresh ComfyUI) or --url (attach to a running one)")
    os.makedirs(a.out, exist_ok=True)
    graph = json.load(open(a.graph))
    check = host_check(a.comfyui)
    print(check)
    comfy, log = None, a.log
    mon = start_monitor(os.path.join(a.out, "clocks.csv"))
    try:
        if a.comfyui:
            evict(a.evict)
            log = os.path.join(a.out, "comfy.log")
            args = ["--listen", "127.0.0.1", "--port", str(a.port), "--disable-auto-launch", *a.precision.split(),
                    "--disable-dynamic-vram", "--cache-lru", "100",
                    "--output-directory", os.path.join(a.out, "output"), *extra]
            env = dict(os.environ, P100TP_TIMERS="1")
            comfy = subprocess.Popen([sys.executable, os.path.join(REPO, "tools", "launch_comfyui.py"), a.comfyui, *args],
                                     stdout=open(log, "w"), stderr=subprocess.STDOUT, env=env)
            url = f"http://127.0.0.1:{a.port}"
            for _ in range(600):
                try:
                    call(url, "/system_stats")
                    break
                except Exception:
                    if comfy.poll() is not None:
                        sys.exit("ComfyUI exited during start-up:\n" + "".join(open(log).readlines()[-30:]))
                    time.sleep(1)
            else:
                sys.exit("ComfyUI did not answer within 10 minutes; see " + log)
        else:
            url = a.url.rstrip("/")
        walls = []
        for i in range(a.runs):
            wall, st = queue(url, graph, a.prompt_node, i)
            walls.append(wall)
            print(f"run {i + 1} ({'cold' if i == 0 and a.comfyui else 'warm' if i else 'first'}): "
                  f"{wall:.1f} s wall, {st.get('status_str')}", flush=True)
            if st.get("status_str") != "success":
                print(json.dumps(st.get("messages", [])[-2:])[:2000])
                break
    finally:
        if comfy is not None:
            comfy.terminate()
            try:
                comfy.wait(30)
            except subprocess.TimeoutExpired:
                comfy.kill()
        mon.terminate()
    text = [check, "", f"graph       {a.graph}", f"precision   {a.precision} {' '.join(extra)}".rstrip(), ""]
    text += [f"run {i + 1}: {w:.1f} s wall (POST /prompt until done)" for i, w in enumerate(walls)]
    if log and os.path.exists(log):
        text += ["", clip_breakdown.report(log, os.path.join(a.out, "clocks.csv"))]
    open(os.path.join(a.out, "summary.txt"), "w").write("\n".join(text) + "\n")
    print("\n".join(text[text.index("") + 1:]))
    print(f"\nwrote {os.path.join(a.out, 'summary.txt')}, comfy.log and clocks.csv")


if __name__ == "__main__":
    main()
