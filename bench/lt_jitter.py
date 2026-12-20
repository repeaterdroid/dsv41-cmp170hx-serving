#!/usr/bin/env python3
"""Step-period jitter from a VLLM_SM80_LIGHT_TIMING dump: percentiles of the
target root's forward-to-forward period and forward time per stage, and the
share of time spent above the median (stalls: other processes holding the
driver, host hiccups).   python lt_jitter.py <dir> <dump id> [rank ...]"""
import json, sys
from pathlib import Path
import numpy as np
d, n = Path(sys.argv[1]), sys.argv[2]
ranks = [int(r) for r in sys.argv[3:]] or [0, 4]
for r in ranks:
    z = np.load(d / f"rank{r}.{n}.npz", allow_pickle=False)
    meta = json.loads(str(z["meta"])); rows = z["rows"].astype(np.float64)
    ti = meta["tags"].index("target") + 1
    idx = {tuple(c): 2 + i for i, c in enumerate(meta["columns"]) if c[0] == "target"}
    g = rows[rows[:, 0] == ti]; g = g[g[:, idx[("target", "", "exit")]] > 0]
    per = np.diff(g[:, 1]) / 1e6; fwd = (g[:, idx[("target", "", "exit")]] - g[:, 1]) / 1e6
    q = lambda a: " ".join(f"{np.percentile(a, p):.2f}" for p in (50, 90, 99, 100))
    med = np.median(per); excess = np.clip(per - med, 0, None).sum() / per.sum()
    big = per[per > 1.25 * med]
    print(f"rank {r}: {len(per)} periods; period p50/p90/p99/max {q(per)} ms; forward {q(fwd)} ms; "
          f"time above the median period {100 * excess:.1f}%; {len(big)} periods over 1.25x median (mean {big.mean() if len(big) else 0:.1f} ms)")
