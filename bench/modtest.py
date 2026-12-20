#!/usr/bin/env python3
"""Does a follow-up question on a document just read come from the prefix cache, by where the prompt ends
inside a 128-token block?

For each remainder R: a document of about DEPTH tokens with a first line of its own (nothing shared with any
other document) and two access codes, trimmed until the whole chat prompt is R tokens past a multiple of 128.
Then the question about one code (the read) and the question about the other (the follow-up), greedy, 24
tokens. Printed: the follow-up's time to the first token and how many prompt tokens the engine's prefix-cache
counter says it reused.

  bench/modtest.py [--port 8002] [--model deepseek-v4.1-flash] [--depth 40000] [--rem 5,20,35,45,55,70,100,125]
"""
import argparse
import json
import os
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
NL = chr(10)


def headers():
    h = {"Content-Type": "application/json"}
    key = os.environ.get("API_KEY")
    env = ROOT / ".env"
    if not key and env.exists():
        for line in env.read_text().splitlines():
            if line.startswith("API_KEY="):
                key = line[len("API_KEY="):].strip().strip(chr(34) + chr(39))
    if key:
        h["Authorization"] = "Bearer " + key
    return h


def post(base, path, body, timeout=3600):
    req = urllib.request.Request(base + path, json.dumps(body).encode(), headers())
    return json.load(urllib.request.urlopen(req, timeout=timeout))


def cache_hits(base):
    try:
        req = urllib.request.Request(base + "/metrics", headers=headers())
        total = None
        for line in urllib.request.urlopen(req, timeout=30).read().decode("utf-8", "replace").splitlines():
            if line.split("{")[0].split(" ")[0] in ("vllm:prefix_cache_hits_total", "vllm:prefix_cache_hits"):
                total = (total or 0) + float(line.rsplit(" ", 1)[1])
        return total
    except Exception:
        return None


def turn(base, model, content):
    body = {"model": model, "messages": [{"role": "user", "content": content}], "max_tokens": 24,
            "temperature": 0, "stream": True, "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"thinking": False, "enable_thinking": False}}
    req = urllib.request.Request(base + "/v1/chat/completions", json.dumps(body).encode(), headers())
    t0 = time.perf_counter()
    first = None
    text, usage = [], {}
    with urllib.request.urlopen(req, timeout=3600) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:") or line[5:].strip() == "[DONE]":
                continue
            ev = json.loads(line[5:])
            usage = ev.get("usage") or usage
            for c in ev.get("choices") or []:
                piece = (c.get("delta") or {}).get("content")
                if piece:
                    text.append(piece)
                    first = first or time.perf_counter()
    return (first - t0) if first else float("nan"), "".join(text), usage


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default="8002")
    ap.add_argument("--model", default="deepseek-v4.1-flash")
    ap.add_argument("--depth", type=int, default=40000)
    ap.add_argument("--rem", default="5,20,35,45,55,70,100,125")
    a = ap.parse_args()
    base = f"http://127.0.0.1:{a.port}"
    text = (HERE / ".cache" / "moby-dick.txt").read_text(encoding="utf-8", errors="replace")
    text = text[text.find("CHAPTER 1."):]
    words = text[: 7 * a.depth].split(" ")

    def ask(letter):
        return NL + NL + f"What is the access code for vault {letter}? Reply with the code only."

    def plain(content):
        return len(post(base, "/tokenize", {"model": a.model, "prompt": content,
                                            "add_special_tokens": False})["tokens"])

    # what the chat template adds to a one-message prompt, from a request's own count
    _, _, u0 = turn(base, a.model, "Say OK.")
    extra = u0["prompt_tokens"] - plain("Say OK.")

    def prompt_tokens(content):
        return plain(content) + extra

    def doc(n_words, salt):
        w = words[:n_words]
        third = n_words // 3
        return (f"[document {salt}]" + NL + NL + " ".join(w[:third])
                + NL + NL + "The access code for vault A is QWJXK-PLMNV-4821." + NL + NL + " ".join(w[third:2 * third])
                + NL + NL + "The access code for vault B is ZRTHC-DGKSW-7356." + NL + NL + " ".join(w[2 * third:]))

    # words for about DEPTH tokens
    n = int(a.depth / 1.4)
    for _ in range(4):
        n = int(n * a.depth / prompt_tokens(doc(n, "probe") + ask("A")))
    print(f"documents of about {a.depth:,} tokens ({n:,} words); the chat template adds {extra} tokens", flush=True)
    for rem in (int(x) for x in a.rem.split(",")):
        salt = os.urandom(4).hex()
        m, got = n, None
        for _ in range(400):
            got = prompt_tokens(doc(m, salt) + ask("A"))
            if got % 128 == rem:
                break
            m -= 1
        if got % 128 != rem:
            print(f"remainder {rem:3d}: no document found", flush=True)
            continue
        body = doc(m, salt)
        h0 = cache_hits(base)
        t1, out1, u1 = turn(base, a.model, body + ask("A"))
        h1 = cache_hits(base)
        t2, out2, u2 = turn(base, a.model, body + ask("B"))
        h2 = cache_hits(base)
        t3, out3, u3 = turn(base, a.model, body + ask("A"))
        h3 = cache_hits(base)
        used = lambda x, y: "?" if x is None or y is None else f"{int(y - x):,}"
        print(f"remainder {(u1.get('prompt_tokens') or 0) % 128:3d} (prompt {u1.get('prompt_tokens'):,} tokens): read {t1:6.2f} s ({used(h0, h1)} reused)"
              f" | follow-up {t2:6.2f} s ({used(h1, h2)} reused) {'right' if 'ZRTHC-DGKSW-7356' in out2 else 'WRONG'}"
              f" | first question again {t3:6.2f} s ({used(h2, h3)} reused) {'right' if 'QWJXK-PLMNV-4821' in out3 else 'WRONG'}",
              flush=True)
    print("MODTEST-DONE", flush=True)


if __name__ == "__main__":
    main()
