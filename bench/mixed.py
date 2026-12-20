#!/usr/bin/env python3
"""mixed.py [--port 8001] [--tokens 30000] [--gen 300] [--runs 3]
A long cold prompt followed at once by generation, streamed: time to the first token (prefill rate) and the
decode rate of the tokens after it. Each run starts with a new first line, so the prefix cache cannot hit."""
import argparse
import json
import os
import random
import statistics
import time
import urllib.request
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--port", default="8001")
ap.add_argument("--model", default="dsv41-flash")
ap.add_argument("--tokens", type=int, default=30000)
ap.add_argument("--gen", type=int, default=300)
ap.add_argument("--runs", type=int, default=3)
a = ap.parse_args()
base = f"http://127.0.0.1:{a.port}"
H = {"Content-Type": "application/json"}
if os.environ.get("API_KEY"):
    H["Authorization"] = "Bearer " + os.environ["API_KEY"]


def post(path, body):
    return json.load(urllib.request.urlopen(urllib.request.Request(base + path, json.dumps(body).encode(), H), timeout=3600))


text = (Path(__file__).resolve().parent / ".cache" / "moby-dick.txt").read_text(encoding="utf-8", errors="replace")
s = text.find("*** START OF")
text = text[text.find("\n", s) + 1:] if s >= 0 else text
ids = post("/tokenize", {"model": a.model, "prompt": text})["tokens"][:a.tokens]
excerpt = post("/detokenize", {"model": a.model, "tokens": ids})["prompt"]
ttfts, rates = [], []
for _ in range(a.runs):
    nonce = f"Reference {random.getrandbits(64):016x}.\n\n"
    body = {"model": a.model, "max_tokens": a.gen, "temperature": 0, "stream": True,
            "stream_options": {"include_usage": True},
            "messages": [{"role": "user", "content": nonce + excerpt + "\n\nRetell the last scene above in detail."}],
            "chat_template_kwargs": {"enable_thinking": False, "thinking": False}}
    t0 = time.perf_counter()
    first = last = None
    usage = {}
    with urllib.request.urlopen(urllib.request.Request(base + "/v1/chat/completions", json.dumps(body).encode(), H), timeout=3600) as r:
        for line in r:
            line = line.strip()
            if not line.startswith(b"data: ") or line == b"data: [DONE]":
                continue
            d = json.loads(line[6:])
            if d.get("usage"):
                usage = d["usage"]
            if d.get("choices") and d["choices"][0].get("delta", {}).get("content"):
                last = time.perf_counter()
                first = first or last
    n_p, n_c = usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0)
    ttft = first - t0
    rate = (n_c - 1) / (last - first) if n_c > 1 and last > first else float("nan")
    ttfts.append(ttft)
    rates.append(rate)
    print(f"prompt {n_p} tokens: first token after {ttft:.2f} s ({n_p / ttft:.0f} tok/s), then {n_c} tokens at {rate:.0f} tok/s", flush=True)
print(f"MIXED median: first token {statistics.median(ttfts):.2f} s, decode {statistics.median(rates):.0f} tok/s")
