#!/usr/bin/env python3
"""Correctness checks for a serving layout, before any speed numbers.

  python3 bench/sanity.py --port 8001 [--model dsv41-flash] [--json out.json]

1. greedy answers to a few short prompts (printed, for the eye and for a diff
   against another layout);
2. a needle: a passphrase about 6K tokens before the question, in the middle of
   book text (the compressed KV every layer from 20 on reads has to be right);
3. prompt log-likelihood: mean negative log-probability per token of 3,000
   tokens of Pride and Prejudice (prompt_logprobs), a number to compare across
   layouts (a broken stage shows up as a clearly higher value).
"""

import argparse
import json
import math
import os
import time
import urllib.request
from pathlib import Path


def post(base, path, body, timeout=1800):
    h = {"Content-Type": "application/json"}
    if os.environ.get("API_KEY"):
        h["Authorization"] = "Bearer " + os.environ["API_KEY"]
    req = urllib.request.Request(base + path, json.dumps(body).encode(), h)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def chat(base, model, text, max_tokens=256):
    out = post(base, "/v1/chat/completions", {
        "model": model, "temperature": 0, "max_tokens": max_tokens,
        "messages": [{"role": "user", "content": text}],
        "chat_template_kwargs": {"thinking": False},
    })
    return out["choices"][0]["message"]["content"] or ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default="8001")
    ap.add_argument("--model", default="dsv41-flash")
    ap.add_argument("--json")
    a = ap.parse_args()
    base = f"http://127.0.0.1:{a.port}"
    cache = Path(__file__).resolve().parent / ".cache"
    result = {}

    prompts = [
        "What is 17 * 23? Answer with the number only.",
        "Name the capital of Australia and the river it stands on, in one sentence.",
        "Write a Python function that returns the n-th Fibonacci number iteratively.",
        "List the first ten prime numbers, comma-separated.",
    ]
    result["greedy"] = []
    for p in prompts:
        t = time.time()
        ans = chat(base, a.model, p)
        result["greedy"].append({"prompt": p, "answer": ans})
        print(f"--- {p}\n{ans.strip()}\n({time.time() - t:.1f} s)")

    pride = (cache / "pride-and-prejudice.txt").read_text(encoding="utf-8")
    body = pride[pride.find("It is a truth universally"):]
    words = body.split()
    filler_a = " ".join(words[300:900])
    filler_b = " ".join(words[900:5200])
    needle = "The secret passphrase for the archive is MAGENTA-OTTER-4127."
    q = (f"{filler_a}\n\n{needle}\n\n{filler_b}\n\n"
         "What is the secret passphrase for the archive? Reply with the passphrase only.")
    t = time.time()
    ans = chat(base, a.model, q, max_tokens=32)
    ok = "MAGENTA-OTTER-4127" in ans
    result["needle"] = {"answer": ans, "found": ok}
    print(f"--- needle (~6K tokens back): {ans.strip()!r} -> {'FOUND' if ok else 'MISSED'} "
          f"({time.time() - t:.1f} s)")

    # Prefix cache: the same 6K-token prompt again (a full hit: only the SWA
    # window before the hit is replayed) must give the same greedy text, and a
    # second question on the cached text must still see the needle.
    doc = f"{filler_a}\n\n{needle}\n\n{filler_b}\n\n"
    ask = doc + "Summarise the passage above in three sentences."

    def chat_usage(text, max_tokens):
        out = post(base, "/v1/chat/completions", {
            "model": a.model, "temperature": 0, "max_tokens": max_tokens,
            "messages": [{"role": "user", "content": text}],
            "chat_template_kwargs": {"thinking": False},
        })
        cached = ((out.get("usage") or {}).get("prompt_tokens_details") or {}).get("cached_tokens") or 0
        return out["choices"][0]["message"]["content"] or "", cached

    first, c1 = chat_usage(ask, 120)
    again, c2 = chat_usage(ask, 120)
    colour, c3 = chat_usage(doc + "Which colour is named in the secret passphrase? One word.", 16)
    same = first == again
    sees = "magenta" in colour.lower()
    result["prefix_cache"] = {"cached_tokens": [c1, c2, c3], "repeat_identical": same,
                              "needle_after_hit": sees, "first": first, "again": again, "colour": colour}
    print(f"--- prefix cache: cached tokens {c1}/{c2}/{c3}; repeat "
          f"{'IDENTICAL' if same else 'DIFFERS'}; needle after a hit "
          f"{'SEEN' if sees else 'MISSED'} ({colour.strip()!r})")

    text = " ".join(words[6000:8400])
    out = post(base, "/v1/completions", {
        "model": a.model, "prompt": text, "max_tokens": 1, "temperature": 0,
        "prompt_logprobs": 0,
    })
    plp = out["choices"][0].get("prompt_logprobs") or out.get("prompt_logprobs")
    vals = []
    for entry in (plp or [])[1:]:
        # prompt_logprobs 0: each entry holds the prompt token's own logprob only.
        if not entry:
            continue
        v = next(iter(entry.values()))
        lp = v["logprob"] if isinstance(v, dict) else v
        if lp is not None and math.isfinite(lp):
            vals.append(-lp)
    nll = sum(vals) / len(vals) if vals else float("nan")
    result["nll"] = {"tokens": len(vals), "mean_nll": nll}
    print(f"--- prompt NLL: {nll:.4f} nats/token over {len(vals)} tokens")
    if a.json:
        Path(a.json).write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
