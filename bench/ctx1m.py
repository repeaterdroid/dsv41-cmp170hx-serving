#!/usr/bin/env python3
"""A long-context workflow at growing depth, up to 1M tokens, one user.

The document is the three books of bench/.cache one after the other, with eight access codes planted at known
token positions. At each depth D (the document cut at D tokens) five turns, each streamed, greedy, thinking off:

  cold      the document + "what is the access code for vault X" (the earliest code)    first token, right?
  second    the same document + the same question about the latest code               first token, right?
  count     the same document + "count from 1 to 400" (400 tokens; every draft accepted) first token, tok/s
  story     the same document + "continue the narrative" (300 tokens)                  first token, tok/s
  append    the story turn, its answer, then a question about a middle code            first token, right?
  retry     the story turn again, word for word                                        first token, tok/s

"first token" is the time to the first streamed token. Every depth's document starts with the previous depth's,
so an engine that reuses a cached prefix prefills only the new part in the cold turn. With --salt each depth's
document starts with a line of its own instead, so no depth can reuse anything another depth left in the cache
and the cold turn is a read of the whole document. Each line says how many prompt tokens the engine took from
its prefix cache, from the hit counter of /metrics (the block cache's count; an engine may still compute again
what the counter calls a hit).

  bench/ctx1m.py [--port 8001] [--model dsv41-flash] [--depths 40000,250000,500000,750000,1000000]
                 [--salt] [--retry-max-depth N] [--turns cold,second,count,story,append,retry] [--json FILE]
"""
import argparse
import json
import os
import random
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PIECE = 200_000
VAULT_AT = (20_000, 120_000, 230_000, 380_000, 480_000, 620_000, 730_000, 980_000)
COUNT = "\n\nIgnore the access codes and the text above. Count from 1 to 400, one number per line, nothing else."
STORY = ("\n\nIgnore the access codes. Continue the narrative from exactly where the text above stops, about 250 "
         "words in the same style.")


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


def post(base, path, body, timeout=7200):
    req = urllib.request.Request(base + path, json.dumps(body).encode(), headers())
    return json.load(urllib.request.urlopen(req, timeout=timeout))


def cache_hits(base):
    """the prefix-cache hit counter of /metrics, in tokens; None when the server has none"""
    try:
        req = urllib.request.Request(base + "/metrics", headers=headers())
        total = None
        for line in urllib.request.urlopen(req, timeout=30).read().decode("utf-8", "replace").splitlines():
            if line.split("{")[0].split(" ")[0] in ("vllm:prefix_cache_hits_total", "vllm:prefix_cache_hits"):
                total = (total or 0) + float(line.rsplit(" ", 1)[1])
        return total
    except Exception:
        return None


def turn(base, model, messages, max_tokens):
    """(seconds to the first token, tok/s after it, text, usage)"""
    body = {"model": model, "messages": messages, "max_tokens": max_tokens, "temperature": 0, "stream": True,
            "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"thinking": False, "enable_thinking": False}}
    req = urllib.request.Request(base + "/v1/chat/completions", json.dumps(body).encode(), headers())
    t0 = time.perf_counter()
    first = last = None
    text, usage = [], {}
    with urllib.request.urlopen(req, timeout=7200) as r:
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
                    now = time.perf_counter()
                    first = first or now
                    last = now
    done = usage.get("completion_tokens") or 0
    ttft = (first - t0) if first else float("nan")
    rate = (done - 1) / (last - first) if first and last and last > first and done > 1 else float("nan")
    return ttft, rate, "".join(text), usage


def corpus():
    parts = []
    for name in ("war-and-peace", "moby-dick", "pride-and-prejudice"):
        t = (HERE / ".cache" / f"{name}.txt").read_text(encoding="utf-8", errors="replace")
        start = t.find("*** START OF")
        parts.append(t[t.find("\n", start) + 1:] if start >= 0 else t)
    return "\n\n".join(parts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default=os.environ.get("PORT", "8001"))
    ap.add_argument("--model", default="dsv41-flash")
    ap.add_argument("--depths", default="40000,250000,500000,750000,1000000")
    ap.add_argument("--retry-max-depth", type=int, default=10**9,
                    help="skip the retry turn above this depth (an engine that prefills the whole prompt again)")
    ap.add_argument("--salt", action="store_true",
                    help="start each depth's document with a line of its own: nothing is reused between depths")
    ap.add_argument("--turns", default="cold,second,count,story,append,retry", help="cold always runs")
    ap.add_argument("--json")
    a = ap.parse_args()
    base = f"http://127.0.0.1:{a.port}"
    depths = [int(x) for x in a.depths.split(",")]
    want = set(a.turns.split(","))
    text = corpus()
    # characters -> tokens, piece by piece
    cum_c, cum_t = [0], [0]
    for i in range(0, len(text), PIECE):
        n = len(post(base, "/tokenize", {"model": a.model, "prompt": text[i:i + PIECE],
                                         "add_special_tokens": False})["tokens"])
        cum_c.append(min(i + PIECE, len(text)))
        cum_t.append(cum_t[-1] + n)
        if cum_t[-1] > max(depths) + 20_000:
            break
    print(f"corpus: {cum_c[-1]:,} characters measured as {cum_t[-1]:,} tokens", flush=True)
    if cum_t[-1] < max(depths):
        raise SystemExit("the corpus is shorter than the deepest prompt")

    def char_at(tokens):
        for i in range(1, len(cum_t)):
            if tokens <= cum_t[i]:
                f = (tokens - cum_t[i - 1]) / max(1, cum_t[i] - cum_t[i - 1])
                return int(cum_c[i - 1] + f * (cum_c[i] - cum_c[i - 1]))
        return cum_c[-1]

    rng = random.Random(20261121)
    vaults = []   # (letter, code, token position, char position in the raw text)
    for letter, pos in zip("ABCDEFGH", VAULT_AT):
        code = "-".join("".join(rng.choice("ABCDEFGHJKLMNPQRSTUVWXYZ") for _ in range(5)) for _ in range(2)) \
            + f"-{rng.randrange(1000, 9999)}"
        c = text.find("\n\n", char_at(pos))
        vaults.append((letter, code, pos, c if c >= 0 else char_at(pos)))
    doc = text
    for letter, code, _, c in sorted(vaults, key=lambda v: -v[3]):
        doc = doc[:c] + f"\n\nThe access code for vault {letter} is {code}.\n\n" + doc[c:].lstrip("\n")
    added = [(c, len(f"\n\nThe access code for vault {letter} is {code}.\n\n")) for letter, code, _, c in vaults]

    def cut(tokens):
        c = char_at(tokens)
        c += sum(n for at, n in added if at < c)
        return doc[:doc.rfind(" ", 0, c)]

    def ask(letter):
        return f"\n\nWhat is the access code for vault {letter}? Reply with the code only."

    results = []
    retry_ok = True
    seen = {"hits": cache_hits(base)}
    print("prefix-cache counter: " + ("none on this server" if seen["hits"] is None else "read from /metrics"),
          flush=True)
    for d in depths:
        body = cut(d)
        if a.salt:
            body = f"[document {d}-{os.urandom(4).hex()}]\n\n" + body
        here = [v for v in vaults if v[2] < d - 3000]
        if not here:
            print(f"depth {d}: no code planted before it", flush=True)
            continue
        early, late, mid = here[0], here[-1], here[len(here) // 2]
        row = {"depth": d}

        def show(name, ttft, rate, usage, extra=""):
            cached = ((usage.get("prompt_tokens_details") or {}).get("cached_tokens"))
            now = cache_hits(base)
            if now is not None and seen["hits"] is not None:
                cached = int(now - seen["hits"])
            seen["hits"] = now
            row[name] = {"ttft": ttft, "rate": rate, "prompt_tokens": usage.get("prompt_tokens"), "cached": cached}
            print(f"depth {d:8,d}  {name:7s} prompt {usage.get('prompt_tokens') or 0:9,d} tokens"
                  f"{'' if cached is None else f' ({cached:9,d} from cache)'}  first token {ttft:8.2f} s"
                  f"{'' if rate != rate else f'  {rate:6.1f} tok/s after it'}{extra}", flush=True)

        t, r, out, u = turn(base, a.model, [{"role": "user", "content": body + ask(early[0])}], 24)
        row["cold_ok"] = early[1] in out
        show("cold", t, float("nan"), u, f"  vault {early[0]} at {early[2]:,}: {'right' if early[1] in out else 'WRONG ' + repr(out[:40])}")
        if "second" in want:
            t, r, out, u = turn(base, a.model, [{"role": "user", "content": body + ask(late[0])}], 24)
            row["second_ok"] = late[1] in out
            show("second", t, float("nan"), u, f"  vault {late[0]} at {late[2]:,}: {'right' if late[1] in out else 'WRONG ' + repr(out[:40])}")
        if "count" in want:
            t, r, out, u = turn(base, a.model, [{"role": "user", "content": body + COUNT}], 400)
            good = 0
            for x in out.split():
                if x != str(good + 1):
                    break
                good += 1
            row["count_to"] = good
            show("count", t, r, u, f"  counted 1..{good}")
        if want & {"story", "append", "retry"}:
            story = [{"role": "user", "content": body + STORY}]
            t, r, story_out, u = turn(base, a.model, story, 300)
            show("story", t, r, u)
        if "append" in want:
            t, r, out, u = turn(base, a.model, story + [{"role": "assistant", "content": story_out},
                                                         {"role": "user", "content": ask(mid[0]).strip()}], 24)
            row["append_ok"] = mid[1] in out
            show("append", t, float("nan"), u, f"  vault {mid[0]} at {mid[2]:,}: {'right' if mid[1] in out else 'WRONG ' + repr(out[:40])}")
        if "retry" in want and d <= a.retry_max_depth and retry_ok:
            t, r, out, u = turn(base, a.model, story, 300)
            show("retry", t, r, u, "  same text" if out == story_out else "  DIFFERENT TEXT")
            row["retry_same"] = out == story_out
            retry_ok = t < 60      # an engine that prefilled the whole prompt again: not repeated deeper
        elif "retry" in want:
            print(f"depth {d:8,d}  retry   skipped", flush=True)
        results.append(row)
        if a.json:
            json.dump(results, open(a.json, "w"), indent=1)
    print("CTX1M-DONE", flush=True)


if __name__ == "__main__":
    main()
