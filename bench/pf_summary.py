#!/usr/bin/env python3
"""Summarise the prefill timeline written with VLLM_CMP_PREFILL_PROF (pf-<pid>.jsonl, one file per
worker): per split layer call the time of each phase, per owner sum the copy rates.

  pf_summary.py DIR [ROWS]      ROWS: only layer calls of that many rows (default 2048)
"""
import glob
import json
import statistics
import sys

args = [a for a in sys.argv[1:] if not a.startswith("--")]
d = args[0]
want = int(args[1]) if len(args) > 1 else 2048
# --chunks A:B: only the calls from the A-th to before the B-th full chunk (a chunk starts at each
# call of the worker's first layer with ROWS rows), counted from 0 per worker.
window = None
for a in sys.argv[1:]:
    if a.startswith("--chunks="):
        lo, hi = a.split("=")[1].split(":")
        window = (int(lo), int(hi))


def med(v):
    return statistics.median(v) if v else float("nan")


def pct(v, p):
    v = sorted(v)
    return v[min(len(v) - 1, int(len(v) * p))] if v else float("nan")


files = sorted(glob.glob(d + "/pf-*.jsonl"))
print(f"{len(files)} worker files")
PH = [("attend", "t0", "attend"), ("wo_b A", "attend", "wo_b0"), ("wo_b B", "wo_b0", "wo_b1"),
      ("wait sum wo_b A", "wo_b1", "wsum0"), ("mHC A", "wsum0", "mhc0"), ("FFN A", "mhc0", "ffn0"),
      ("wait sum wo_b B", "ffn0", "wsum1"), ("mHC B", "wsum1", "mhc1"), ("FFN B", "mhc1", "ffn1"),
      ("wait sums FFN", "ffn1", "msum"), ("join", "msum", "end")]
allrows = []
for f in files:
    layers, sums = [], []
    for line in open(f):
        try:
            r = json.loads(line)
        except ValueError:
            continue
        (layers if r["kind"] == "layer" else sums).append(r)
    if not layers:
        print(f"-- {f.split('/')[-1]}: no split layer calls ({len(sums)} sums)")
        continue
    rank = sums[0]["rank"] if sums else -1
    ids = sorted({r["layer"] for r in layers})
    if window:
        starts = [r["t"]["t0"] for r in layers if r["layer"] == ids[0] and r["rows"] == want]
        if window[0] >= len(starts):
            print(f"-- {f.split('/')[-1]}: only {len(starts)} chunks")
            continue
        t_lo = starts[window[0]]
        t_hi = starts[window[1]] if window[1] < len(starts) else float("inf")
        layers = [r for r in layers if t_lo <= r["t"]["t0"] < t_hi]
        sums = [s for s in sums if t_lo <= s["t"]["start"] < t_hi]
    sel = [r for r in layers if r["rows"] == want]
    print(f"-- {f.split('/')[-1]}: TP rank {rank}, layers {ids[0]}-{ids[-1]}, {len(layers)} split calls, "
          f"{len(sel)} of {want} rows, {len(sums)} sums")
    if not sel:
        continue
    total = [r["t"]["end"] - r["t"]["t0"] for r in sel]
    print(f"   layer call, ms: median {med(total):.2f}  p10 {pct(total, .1):.2f}  p90 {pct(total, .9):.2f}")
    for name, a, b in PH:
        v = [r["t"][b] - r["t"][a] for r in sel]
        print(f"     {name:16s} {med(v):7.2f}   p90 {pct(v, .9):7.2f}")
    # layer period (t0 to the next layer's t0 inside a chunk) and chunk period (layer ids restart)
    per, chunk, last0 = [], [], None
    for a, b in zip(layers, layers[1:]):
        if b["layer"] == a["layer"] + 1 and a["rows"] == want:
            per.append((a["layer"], b["t"]["t0"] - a["t"]["t0"]))
    first = [r for r in layers if r["layer"] == ids[0] and r["rows"] == want]
    for a, b in zip(first, first[1:]):
        chunk.append(b["t"]["t0"] - a["t"]["t0"])
    chunk = [c for c in chunk if c < 3000]
    print(f"   layer period, ms: median {med([p for _, p in per]):.2f}; chunk period median {med(chunk):.1f} "
          f"p10 {pct(chunk, .1):.1f} p90 {pct(chunk, .9):.1f} ({len(chunk)} chunks)")
    bylayer = {}
    for lid, p in per:
        bylayer.setdefault(lid, []).append(p)
    print("   period by layer:", " ".join(f"{lid}:{med(v):.1f}" for lid, v in sorted(bylayer.items())))
    big = [s for s in sums if s["op"] == "round_once_ops" and s["bytes"] >= 4 << 20]
    if big:
        size = statistics.mode([s["bytes"] for s in big])
        big = [s for s in big if s["bytes"] == size]
        shard = size / 4
        g = lambda s, a, b: s["t"][b] - s["t"][a]
        print(f"   owner sums of {size / 1e6:.1f} MB ({big[0]['dtype']}), {len(big)}: ms median / p90")
        for name, a, b in (("wait peers ready", "start", "ready"), ("3 copies out", "ready", "out2"),
                           ("parts in (after my out)", "out2", "in3"), ("sum", "in3", "sum"),
                           ("3 results out", "sum", "gout2"), ("results in", "gout2", "done"),
                           ("whole sum", "start", "done"), ("ready to done", "ready", "done")):
            try:
                v = [g(s, a, b) for s in big]
            except KeyError:
                continue
            print(f"     {name:24s} {med(v):7.3f} {pct(v, .9):7.3f}")
        rates = []
        for s in big:
            prev = s["t"]["ready"]
            for k in ("out0", "out1", "out2"):
                dt = s["t"][k] - prev
                prev = s["t"][k]
                if dt > 0:
                    rates.append(shard / dt / 1e6)   # GB/s (bytes per ms / 1e6)
            prev = s["t"]["sum"]
            for k in ("gout0", "gout1", "gout2"):
                dt = s["t"][k] - prev
                prev = s["t"][k]
                if dt > 0:
                    rates.append(shard / dt / 1e6)
        print(f"     copy rate, GB/s: median {med(rates):.2f}  p10 {pct(rates, .1):.2f}  p90 {pct(rates, .9):.2f}; "
              f"share under 4.5 GB/s: {100 * sum(r < 4.5 for r in rates) / max(1, len(rates)):.0f}%")
        allrows.append((rank, med(rates)))
