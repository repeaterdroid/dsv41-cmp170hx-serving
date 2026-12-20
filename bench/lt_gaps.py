#!/usr/bin/env python3
"""Cross-stage gaps of a single-user decode from VLLM_SM80_LIGHT_TIMING dumps
(the stamps are %globaltimer, wall-clock ns, comparable across cards).

  python lt_gaps.py <dir> <dump id> <first rank of stage 0> <first rank of last stage>

Per step: stage 0 forward -> [hop] -> last stage forward -> [head, sampling]
-> draft forward -> [broadcast, scheduler, input prep] -> next stage 0 forward.
"""
import json, sys
from pathlib import Path
import numpy as np

def load(d, n, rank):
    z = np.load(Path(d) / f"rank{rank}.{n}.npz", allow_pickle=False)
    meta = json.loads(str(z["meta"])); rows = z["rows"].astype(np.float64)
    out = {}
    for ti, tag in enumerate(meta["tags"]):
        idx = {tuple(c): 2 + i for i, c in enumerate(meta["columns"]) if c[0] == tag}
        g = rows[rows[:, 0] == ti + 1]
        if (tag, "", "exit") in idx and len(g):
            g = g[g[:, idx[(tag, "", "exit")]] > 0]
            out[tag] = (g[:, 1], g[:, idx[(tag, "", "exit")]])
    return out

d, n, r0, r1 = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
a, b = load(d, n, r0), load(d, n, r1)
s0e, s0x = a["target"]; s1e, s1x = b["target"]; de, dx = b["draft"]
med = lambda v: float(np.median(v)) / 1e6
def after(t, arr):  # first element of arr after each t
    i = np.searchsorted(arr, t); ok = i < len(arr)
    return arr[i[ok]] - t[ok]
hop = after(s0x, s1e); head = after(s1x, de); back = after(dx, s0e)
print(f"stage 0 forward {med(s0x - s0e):.2f} ms | hop {med(hop):.2f} | last stage forward {med(s1x - s1e):.2f} | "
      f"head+sample {med(head):.2f} | draft {med(dx - de):.2f} | back to stage 0 {med(back):.2f} | "
      f"period {med(np.diff(s0e)):.2f} ms")
