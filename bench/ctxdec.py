#!/usr/bin/env python3
"""Decode speed against context depth, one user: a book excerpt of N tokens, then "continue the
story" (prose) and "write a module" (code), streamed. Rate = (completion tokens - 1) / time after the
first token, so the prefill is not in it; the first request of each depth also gives the time to the
first token on an uncached context.

  bench/ctxdec.py [--port 8001] [--model dsv41-flash] [--depths 1000,8000,32000,80000,160000,240000]
                  [--max-tokens 400] [--json FILE]

Greedy and sampled (temperature 1.0, seeded), thinking off. The excerpt is War and Peace from
bench/.cache (downloaded by bench/prefill.py)."""
import argparse
import json
import os
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
TASKS = (("prose", "Continue the story from exactly where the text above stops. Write about 400 words in the same style."),
         ("code", "Ignore the story. Write a Python module of about 80 lines that parses an INI file into nested "
                  "dictionaries, with type hints and docstrings. Code only."))


def headers():
    h = {"Content-Type": "application/json"}
    key = os.environ.get("API_KEY")
    env = ROOT / ".env"
    if not key and env.exists():
        for line in env.read_text().splitlines():
            if line.startswith("API_KEY="):
                key = line[len("API_KEY="):].strip().strip("\"'")
    if key:
        h["Authorization"] = "Bearer " + key
    return h


def post(base, path, body, timeout=3600):
    req = urllib.request.Request(base + path, json.dumps(body).encode(), headers())
    return json.load(urllib.request.urlopen(req, timeout=timeout))


def stream(base, body, timeout=3600):
    """(seconds to the first token, seconds from the first token to the end, usage)."""
    body = dict(body, stream=True, stream_options={"include_usage": True})
    req = urllib.request.Request(base + "/v1/chat/completions", json.dumps(body).encode(), headers())
    t0 = time.perf_counter()
    first = last = None
    usage = {}
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            ev = json.loads(data)
            if ev.get("usage"):
                usage = ev["usage"]
            for ch in ev.get("choices") or []:
                d = ch.get("delta") or {}
                if d.get("content") or d.get("reasoning_content") or d.get("reasoning"):
                    now = time.perf_counter()
                    first = first or now
                    last = now
    if first is None:
        return float("nan"), float("nan"), usage
    return first - t0, last - first, usage


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default=os.environ.get("PORT", "8001"))
    ap.add_argument("--model", default="dsv41-flash")
    ap.add_argument("--depths", default="1000,8000,32000,80000,160000,240000")
    ap.add_argument("--max-tokens", type=int, default=400)
    ap.add_argument("--json")
    a = ap.parse_args()
    base = f"http://127.0.0.1:{a.port}"
    text = (HERE / ".cache" / "war-and-peace.txt").read_text(encoding="utf-8", errors="replace")
    start = text.find("*** START OF")
    text = text[text.find("\n", start) + 1:] if start >= 0 else text
    depths = [int(x) for x in a.depths.split(",")]
    ids = post(base, "/tokenize", {"model": a.model, "prompt": text[: 6 * max(depths)]})["tokens"]
    rows = []
    print(f"{'context':>8s} {'first token s':>13s} | " + " | ".join(f"{k} greedy / sampled tok/s" for k, _ in TASKS))
    for n in depths:
        if n > len(ids):
            print(f"{n:8d} the book is shorter than that")
            continue
        excerpt = post(base, "/detokenize", {"model": a.model, "tokens": ids[:n]})["prompt"]
        row = {"context": n}
        cells = []
        for kind, ask in TASKS:
            rates = []
            for temp in (0.0, 1.0):
                body = {"model": a.model, "max_tokens": a.max_tokens, "temperature": temp, "seed": 7,
                        "messages": [{"role": "user", "content": excerpt + "\n\n" + ask}],
                        "chat_template_kwargs": {"enable_thinking": False, "thinking": False}}
                ttft, dur, usage = stream(base, body)
                done = usage.get("completion_tokens") or 0
                rate = (done - 1) / dur if dur and dur > 0 and done > 1 else float("nan")
                rates.append(rate)
                row.setdefault("prompt_tokens", usage.get("prompt_tokens"))
                row.setdefault("ttft", ttft)       # the first request of this depth: uncached
                row[f"{kind}_{'greedy' if temp == 0 else 'sampled'}"] = rate
                row[f"{kind}_{'greedy' if temp == 0 else 'sampled'}_tokens"] = done
            cells.append(f"{rates[0]:7.1f} / {rates[1]:7.1f}")
        rows.append(row)
        print(f"{row.get('prompt_tokens') or n:8d} {row['ttft']:13.2f} | " + " | ".join(cells), flush=True)
    if a.json:
        json.dump(rows, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
