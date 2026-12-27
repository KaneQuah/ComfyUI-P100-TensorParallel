---
name: Timing report
about: Share your clip timings from bench/clip_bench.py, so results on different cards can be compared
title: "Timings: <cards> x<count>, <graph>"
labels: timings
---

**Cards:** model, how many, power limit (`nvidia-smi -q -d POWER`), cooling (passive in a case, active, ...)

**Graph:** which file from `examples/`, and anything you changed in it

**Commit of this repo:** (`git log -1 --oneline`)

**summary.txt** from the run folder (paste the whole file):

```
paste here
```

**Anything odd:** errors, black or garbled frames, out of memory, a stage much slower than ours in `docs/reproduce-t10.md`
