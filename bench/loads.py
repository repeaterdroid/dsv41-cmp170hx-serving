#!/usr/bin/env python3
"""Decode throughput with a different prompt per user, greedy and sampled.

  python3 bench/loads.py --port 8001 [--temps 0,1] [--reps 3] [--loads 1x700:code,...] [--json out.json]

The MiaAI protocol (bench/mia.py) sends every user the same prompt at temperature 0. Here each user
gets its own variant of a prompt (a Python module, JSON objects, an essay), the output length is
fixed (ignore_eos), and each load runs greedy and at the server's default sampling (temperature 1.0,
top_p 1.0). Sampled requests carry fixed seeds, so a run writes the same text whatever the layout or
setting (up to rounding). Prints the median aggregate tok/s (completion tokens / wall time) of
--reps runs per load and temperature.
"""

import argparse
import concurrent.futures as cf
import json
import os
import statistics
import time
import urllib.request
from pathlib import Path

PROMPTS = {
    "code": "Write a complete, well-commented Python module implementing an LRU cache, a trie with prefix search "
            "and a binary heap, each as a class with docstrings and type hints, followed by unit tests. Variant number",
    "structured": "Write a JSON array of 40 objects with fields id, name, city, age for fictional people. Batch number",
    "prose": "Write a long reflective essay about the sea, memory and growing older. Essay number",
    "count": "Count from 1 to 400, one number after the other separated by commas, no other text. Run",
}
DEFAULT_LOADS = "1x700:code,1x700:structured,1x600:prose,4x600:code,4x600:structured,16x400:code,16x400:prose"


def headers():
    """JSON headers, with the server's key: API_KEY from the environment, else from the checkout's .env."""
    key = os.environ.get("API_KEY")
    env = Path(__file__).resolve().parents[1] / ".env"
    if key is None and env.is_file():
        for line in env.read_text().splitlines():
            if line.startswith("API_KEY="):
                key = line[len("API_KEY="):].strip().strip("\"'")
    h = {"Content-Type": "application/json"}
    if key:
        h["Authorization"] = "Bearer " + key
    return h


def post(port, body, timeout=1800):
    h = headers()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(body).encode(), h)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def run(a, users, tokens, kind, temp, rep):
    def one(i):
        body = {"model": a.model, "temperature": temp, "top_p": 1.0, "max_tokens": tokens, "ignore_eos": True,
                "chat_template_kwargs": {"thinking": False},
                "messages": [{"role": "user", "content": f"{PROMPTS[kind]} {i}."}]}
        if temp:
            body["seed"] = 1000 * (rep + 1) + i
        return post(a.port, body)["usage"]["completion_tokens"]

    t = time.perf_counter()
    with cf.ThreadPoolExecutor(users) as pool:
        total = sum(pool.map(one, range(1, users + 1)))
    return total / (time.perf_counter() - t)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default="8001")
    ap.add_argument("--model", default="dsv41-flash")
    ap.add_argument("--temps", default="0,1")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--loads", default=DEFAULT_LOADS, help="USERSxTOKENS:KIND, comma-separated")
    ap.add_argument("--json")
    a = ap.parse_args()
    temps = [float(t) for t in a.temps.split(",")]
    table = {}
    for spec in a.loads.split(","):
        size, kind = spec.split(":")
        users, tokens = (int(x) for x in size.split("x"))
        cells = []
        for temp in temps:
            rates = [run(a, users, tokens, kind, temp, rep) for rep in range(a.reps)]
            med = statistics.median(rates)
            table[f"{users} {kind} T{temp:g}"] = round(med, 1)
            cells.append(f"T={temp:g} {med:7.1f} ({min(rates):.0f}-{max(rates):.0f})")
        print(f"{users:2d} x {tokens} {kind:10s} " + " | ".join(cells) + " tok/s", flush=True)
    print("LOADS", json.dumps(table))
    if a.json:
        Path(a.json).write_text(json.dumps(table, indent=1))


if __name__ == "__main__":
    main()
