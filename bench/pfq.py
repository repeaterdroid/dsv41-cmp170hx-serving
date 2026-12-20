#!/usr/bin/env python3
"""Prefill quality probe: per-token log-probabilities of six ~3K-token texts (prompt_logprobs), saved
to compare two servers token by token. A change to a prefill kernel shows here as the per-token
difference; the mean alone (the NLL) moves with a handful of uncertain tokens.

  bench/pfq.py --out FILE [--port 8001] [--model dsv41-flash]     measure the server that is up
  bench/pfq.py --compare A.json B.json                             B against A, per text

Texts: three of this checkout's own documents (text the model has not memorised) and three book
excerpts from bench/.cache (downloaded by bench/prefill.py)."""
import argparse
import json
import math
import os
import statistics
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def post(base, path, body, timeout=1800):
    h = {"Content-Type": "application/json"}
    key = os.environ.get("API_KEY")
    env = ROOT / ".env"
    if not key and env.exists():          # the server's key, as bench/accept.py finds it
        for line in env.read_text().splitlines():
            if line.startswith("API_KEY="):
                key = line[len("API_KEY="):].strip().strip("\"'")
    if key:
        h["Authorization"] = "Bearer " + key
    req = urllib.request.Request(base + path, json.dumps(body).encode(), h)
    return json.load(urllib.request.urlopen(req, timeout=timeout))


def texts():
    out = {}
    for name, path in (("readme", ROOT / "README.md"), ("how-to-use", ROOT / "docs" / "how-to-use.md"),
                       ("readme-8card", ROOT / "README-8card.md")):
        out[name] = path.read_text(encoding="utf-8", errors="replace")[:11000]
    for name in ("pride-and-prejudice", "moby-dick", "war-and-peace"):
        p = HERE / ".cache" / f"{name}.txt"
        if p.exists():
            words = p.read_text(encoding="utf-8", errors="replace").split()
            out[name] = " ".join(words[60000:62300])
    return out


def measure(a):
    base = f"http://127.0.0.1:{a.port}"
    result = {}
    for name, text in texts().items():
        r = post(base, "/v1/completions", {"model": a.model, "prompt": text, "max_tokens": 1,
                                           "temperature": 0, "prompt_logprobs": 0})
        plp = r["choices"][0].get("prompt_logprobs") or r.get("prompt_logprobs")
        vals = []
        for entry in (plp or [])[1:]:
            if not entry:
                vals.append(None)
                continue
            v = next(iter(entry.values()))
            lp = v["logprob"] if isinstance(v, dict) else v
            vals.append(lp if lp is not None and math.isfinite(lp) else None)
        result[name] = vals
        ok = [-v for v in vals if v is not None]
        print(f"{name:20s} {len(ok):5d} tokens  NLL {sum(ok) / max(1, len(ok)):.4f}", flush=True)
    json.dump(result, open(a.out, "w"))


def compare(pa, pb):
    A, B = json.load(open(pa)), json.load(open(pb))
    print(f"{'text':20s} {'tokens':>6s} {'NLL A':>8s} {'NLL B':>8s} {'B-A':>8s} {'rms diff':>9s} {'p99 |d|':>8s} {'max |d|':>8s} {'|d|>0.1':>8s}")
    alld = []
    for name in A:
        if name not in B:
            continue
        pairs = [(x, y) for x, y in zip(A[name], B[name]) if x is not None and y is not None]
        if len(A[name]) != len(B[name]) or not pairs:
            print(f"{name:20s} lengths differ: {len(A[name])} / {len(B[name])}")
            continue
        d = [x - y for x, y in pairs]          # NLL B - NLL A per token
        alld += d
        ad = sorted(abs(v) for v in d)
        na = -sum(x for x, _ in pairs) / len(pairs)
        nb = -sum(y for _, y in pairs) / len(pairs)
        print(f"{name:20s} {len(pairs):6d} {na:8.4f} {nb:8.4f} {nb - na:+8.4f} "
              f"{math.sqrt(sum(v * v for v in d) / len(d)):9.4f} {ad[int(len(ad) * 0.99)]:8.4f} {ad[-1]:8.4f} "
              f"{sum(v > 0.1 for v in ad):8d}")
    if alld:
        print(f"{'all':20s} {len(alld):6d} {'':8s} {'':8s} {statistics.mean(alld):+8.4f} "
              f"{math.sqrt(sum(v * v for v in alld) / len(alld)):9.4f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default=os.environ.get("PORT", "8001"))
    ap.add_argument("--model", default="dsv41-flash")
    ap.add_argument("--out")
    ap.add_argument("--compare", nargs=2)
    a = ap.parse_args()
    if a.compare:
        compare(*a.compare)
    else:
        measure(a)


if __name__ == "__main__":
    main()
