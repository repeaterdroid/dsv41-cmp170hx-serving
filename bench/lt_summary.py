#!/usr/bin/env python3
"""Summarise VLLM_SM80_LIGHT_TIMING dumps (run where numpy is: in the container).

  python lt_summary.py <dir> <dump id> [--brief] [--layers]

Per rank (``--brief``: one rank per pipeline stage) and root: the number of
CUDA-graph and eager forwards, the median GPU time of a graph forward split
into attention, FFN and the rest (mHC, Engram, hand-off epilogue), and the
median time from one forward to the next. busy = forward time / period: the
share of the step period the stage spends in this root's graph forwards.
``--layers`` adds the per-layer totals.
"""

import json
import sys
from pathlib import Path

import numpy as np


def med_ms(a) -> float:
    return float(np.median(a)) / 1e6 if len(a) else float("nan")


def summarise(path: Path, layers: bool) -> tuple[tuple, list[str]]:
    z = np.load(path, allow_pickle=False)
    meta = json.loads(str(z["meta"]))
    rows = z["rows"]
    cols = meta["columns"]
    out = []
    key = []
    for ti, tag in enumerate(meta["tags"]):
        graph = rows[rows[:, 0] == ti + 1]
        eager = rows[rows[:, 0] == -(ti + 1)]
        if len(graph) < 3:
            if len(eager):
                e = np.sort(eager[:, 1].astype(np.float64))
                out.append(f"  {tag}: {len(eager)} eager forwards only, period {med_ms(np.diff(e)):.2f} ms")
            continue
        idx = {tuple(c): 2 + i for i, c in enumerate(cols) if c[0] == tag}
        lay = sorted(
            (int(p.rsplit(".", 1)[-1]), p)
            for (_, p, e) in idx
            if e == "entry" and p and p.rsplit(".", 1)[-1].isdigit()
        )
        need = [idx[(tag, p, "entry")] for _, p in lay] + [idx[(tag, "", "exit")]]
        ok = np.all(graph[:, need] > 0, axis=1)
        g = graph[ok].astype(np.float64)
        if len(g) < 3:
            continue
        col = lambda p, e: g[:, idx[(tag, p, e)]]
        entry, exit_ = g[:, 1], col("", "exit")
        total = med_ms(exit_ - entry)
        attn = ffn = 0.0
        per_layer = []
        for n, (i, p) in enumerate(lay):
            end = col(lay[n + 1][1], "entry") if n + 1 < len(lay) else exit_
            a = med_ms(col(f"{p}.attn", "exit") - col(f"{p}.attn", "entry")) if (tag, f"{p}.attn", "entry") in idx else 0.0
            f = med_ms(col(f"{p}.ffn", "exit") - col(f"{p}.ffn", "entry")) if (tag, f"{p}.ffn", "entry") in idx else 0.0
            attn += a
            ffn += f
            per_layer.append((i, med_ms(end - col(p, "entry")), a, f))
        all_entries = np.sort(rows[np.abs(rows[:, 0]) == ti + 1][:, 1].astype(np.float64))
        period = med_ms(np.diff(all_entries))
        key.append((tag, lay[0][0], lay[-1][0]))
        out.append(
            f"  {tag} layers {lay[0][0]}-{lay[-1][0]}: {len(graph)} graph + {len(eager)} eager forwards; "
            f"forward {total:.2f} ms (attn {attn:.2f}, ffn {ffn:.2f}, rest {total - attn - ffn:.2f}); "
            f"period {period:.2f} ms; busy {100 * total / period:.0f}%"
        )
        if layers:
            out.append(
                "    per layer total/attn/ffn: "
                + "  ".join(f"{i}:{t:.2f}/{a:.2f}/{f:.2f}" for i, t, a, f in per_layer)
            )
    return (meta["rank"], tuple(key)), out


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    brief, layers = "--brief" in sys.argv, "--layers" in sys.argv
    d, n = Path(args[0]), (args[1] if len(args) > 1 else "1")
    seen = set()
    for p in sorted(d.glob(f"rank*.{n}.npz"), key=lambda p: int(p.name[4:].split(".")[0])):
        (rank, key), lines = summarise(p, layers)
        if brief and key in seen:
            continue
        seen.add(key)
        print(f"rank {rank}:")
        print("\n".join(lines))


if __name__ == "__main__":
    main()
