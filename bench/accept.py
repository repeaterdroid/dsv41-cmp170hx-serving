#!/usr/bin/env python3
"""Acceptance tests for a serving layout: what a speed benchmark does not show.

  python3 bench/accept.py [--port 8001] [--model dsv41-flash] [--only NAMES | --skip NAMES] [--soak 300]
                          [--json out.json]

Each test prints PASS, FAIL or SKIP; the exit status is 1 if any failed. The server's key is read
from API_KEY or the checkout's .env.

  needles-8k / -40k / -120k   four access codes at 5 / 35 / 65 / 95 % of a book excerpt of that many
                              tokens; the first question prefills the text cold, the other three hit the
                              prefix cache. 40K is past the 16K positions the candidate blocks cover,
                              120K exercises the compressed caches and index top-k at length.
  users-16 / users-32         that many requests at once, each with its own 1.5K-token text and code:
                              every answer must be its own code (micro-batches, block tables).
  queue-48                    48 short requests at once (more than the server runs): all answered.
  count-1 / count-8           one request, then eight at once, each counting its own range of 250-300
                              numbers: every number in order (a draft accepted into the wrong request,
                              or a stale one, shows as a wrong number). -sampled: at temperature 1.0,
                              the server's default sampling (the rejection sampler instead of argmax).
  tool-call                   a tool call is parsed with its arguments.
  json-schema                 response_format json_schema returns an object of that schema.
  reasoning                   thinking on returns reasoning and an answer.
  logprobs                    token logprobs with three alternatives: each greedy token leads its own
                              alternatives, none above probability 1.
  stream                      a streamed reply arrives in chunks; time to the first one.
  abort                       a streamed request dropped mid-way leaves the server answering.
  vision                      a generated red image is called red (the vision tower under PP).
  soak (--soak SECONDS)       mixed traffic from --soak-workers threads: sums, counting (greedy and
                              sampled), texts of 0.5K-15K tokens with a code, streams dropped part-way;
                              every answer checked, and the server must still answer afterwards.
"""

import argparse
import base64
import collections
import concurrent.futures as cf
import http.client
import json
import os
import random
import re
import struct
import sys
import threading
import time
import urllib.error
import urllib.request
import zlib
from pathlib import Path

CACHE = Path(__file__).resolve().parent / ".cache"
A = None  # parsed arguments
RESULTS = {}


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


def post(path, body, timeout=1800):
    h = headers()
    req = urllib.request.Request(f"http://127.0.0.1:{A.port}{path}", json.dumps(body).encode(), h)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def chat(content, max_tokens=64, thinking=False, **extra):
    body = {"model": A.model, "temperature": 0, "max_tokens": max_tokens,
            "messages": [{"role": "user", "content": content}],
            "chat_template_kwargs": {"thinking": thinking}, **extra}
    return post("/v1/chat/completions", body)


def text_of(out):
    return out["choices"][0]["message"].get("content") or ""


def report(name, ok, detail):
    RESULTS[name] = {"ok": ok, "detail": detail}
    print(f"{'PASS' if ok else ('SKIP' if ok is None else 'FAIL')}  {name}: {detail}", flush=True)


def book_text(book):
    return (CACHE / f"{book}.txt").read_text(encoding="utf-8").replace("\r\n", "\n")


def excerpt(book, tokens, start_char=0):
    """About ``tokens`` tokens of ``book`` from ``start_char``, cut with the server's tokenizer."""
    text = book_text(book)[start_char:start_char + tokens * 6]
    ids = post("/tokenize", {"model": A.model, "prompt": text, "add_special_tokens": False})["tokens"][:tokens]
    return post("/detokenize", {"model": A.model, "tokens": ids})["prompt"]


def code(rng):
    words = ["ZEBRA", "COBALT", "MAPLE", "ORBIT", "QUARTZ", "TUNDRA", "VELVET", "WALNUT", "INDIGO", "FALCON"]
    return f"{rng.choice(words)}-{rng.randrange(1000, 9999)}"


def needles(name, tokens):
    rng = random.Random(f"{name}-{time.time()}")
    doc = excerpt("war-and-peace", tokens, start_char=20000)
    paras = doc.split("\n\n")
    vaults = {v: code(rng) for v in "ABCD"}
    for v, frac in zip("DCBA", (0.95, 0.65, 0.35, 0.05)):  # insert from the back: earlier indices stay valid
        paras.insert(int(len(paras) * frac), f"Note for the archive: the access code for vault {v} is {vaults[v]}.")
    doc = f"Reference {rng.getrandbits(64):016x}.\n\n" + "\n\n".join(paras)
    found, times, toks = [], [], 0
    for v in "CADB":
        t = time.perf_counter()
        out = chat(doc + f"\n\nWhat is the access code for vault {v}? Reply with the code only.", 24)
        times.append(time.perf_counter() - t)
        toks = out["usage"]["prompt_tokens"]
        found.append(vaults[v] in text_of(out))
    report(name, all(found), f"{sum(found)}/4 codes at {toks} prompt tokens; cold {times[0]:.1f} s "
           f"({toks / times[0]:.0f} tok/s), cached {min(times[1:]):.1f}-{max(times[1:]):.1f} s")


def users(name, n):
    rng = random.Random(f"{name}-{time.time()}")
    book = book_text("pride-and-prejudice")
    jobs = []
    for i in range(n):
        start = 5000 + i * 9000
        body = book[start:start + 6500]
        c = code(rng)
        mid = len(body) // 2
        jobs.append((c, f"Reference {rng.getrandbits(48):012x}.\n\n{body[:mid]}\n\nThe access code for this "
                        f"document is {c}.\n\n{body[mid:]}\n\nWhat is the access code for this document? "
                        "Reply with the code only, then write one sentence about the passage."))
    t = time.perf_counter()
    with cf.ThreadPoolExecutor(n) as pool:
        outs = list(pool.map(lambda j: chat(j[1], 60), jobs))
    dt = time.perf_counter() - t
    ok = [c in text_of(o) for (c, _), o in zip(jobs, outs)]
    wrong = [c2 for (c, _), o in zip(jobs, outs) for c2, _ in jobs if c2 != c and c2 in text_of(o)]
    total = sum(o["usage"]["completion_tokens"] for o in outs)
    report(name, all(ok) and not wrong, f"{sum(ok)}/{n} own codes, {len(wrong)} foreign codes; "
           f"{total} tokens in {dt:.1f} s")


def count(name, n, span, **sampling):
    """``n`` requests at once, each counting its own range: every number, in order, nothing else.
    A draft accepted into the wrong request or a stale draft shows as a wrong or missing number."""
    ranges = [(1000 * i + 7, 1000 * i + 7 + span) for i in range(n)]
    t = time.perf_counter()
    with cf.ThreadPoolExecutor(n) as pool:
        outs = list(pool.map(lambda r: chat(f"Count from {r[0]} to {r[1]}, one number per line, no other text.",
                                            span * 6 + 50, **sampling), ranges))
    dt = time.perf_counter() - t
    ok = [[int(x) for x in re.findall(r"\d+", text_of(o))] == list(range(a, b + 1)) for (a, b), o in zip(ranges, outs)]
    total = sum(o["usage"]["completion_tokens"] for o in outs)
    report(name, all(ok), f"{sum(ok)}/{n} exact sequences of {span + 1} numbers; {total} tokens in {dt:.1f} s "
           f"({total / dt:.0f} tok/s)")


def queue(name, n):
    t = time.perf_counter()
    with cf.ThreadPoolExecutor(n) as pool:
        outs = list(pool.map(lambda i: chat(f"What is {i} + {i}? Answer with the number only.", 12), range(n)))
    ok = [str(2 * i) in text_of(o) for i, o in enumerate(outs)]
    report(name, all(ok), f"{sum(ok)}/{n} right in {time.perf_counter() - t:.1f} s")


def tool_call(name):
    out = post("/v1/chat/completions", {
        "model": A.model, "temperature": 0, "max_tokens": 2048, "tool_choice": "auto",
        "messages": [{"role": "user", "content": "What is the weather in Reykjavik right now? Use the tool."}],
        "tools": [{"type": "function", "function": {
            "name": "get_weather", "description": "Get the current weather for a city.",
            "parameters": {"type": "object", "required": ["city"], "properties": {
                "city": {"type": "string"}, "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}}}}}]})
    calls = out["choices"][0]["message"].get("tool_calls") or []
    args = json.loads(calls[0]["function"]["arguments"]) if calls else {}
    ok = bool(calls) and calls[0]["function"]["name"] == "get_weather" and "reykjav" in str(args.get("city", "")).lower()
    report(name, ok, f"{calls[0]['function']['name']}({calls[0]['function']['arguments']})" if calls else "no tool call parsed")


def json_schema(name):
    schema = {"type": "object", "required": ["name", "age", "languages"], "additionalProperties": False,
              "properties": {"name": {"type": "string"}, "age": {"type": "integer"},
                             "languages": {"type": "array", "items": {"type": "string"}}}}
    out = chat("Invent a software engineer and describe them as JSON with name, age and languages.", 200,
               response_format={"type": "json_schema", "json_schema": {"name": "person", "schema": schema}})
    try:
        obj = json.loads(text_of(out))
        ok = isinstance(obj.get("name"), str) and isinstance(obj.get("age"), int) and isinstance(obj.get("languages"), list)
        report(name, ok, json.dumps(obj)[:160])
    except (ValueError, AttributeError) as e:
        report(name, False, f"not the schema's JSON ({e}): {text_of(out)[:120]!r}")


def reasoning(name):
    out = chat("A train leaves at 14:10 and arrives at 16:45. How long is the trip? Give the answer in minutes.",
               2048, thinking=True)
    msg = out["choices"][0]["message"]
    think = msg.get("reasoning") or msg.get("reasoning_content") or ""
    ok = "155" in (msg.get("content") or "") and len(think) > 0
    report(name, ok, f"reasoning {len(think)} chars, answer {(msg.get('content') or '').strip()[:80]!r}")


def logprobs(name):
    """Token logprobs with alternatives: a greedy token is its own first alternative, and no
    probability exceeds 1 (the sampler's logprob path, which reads the whole logits row)."""
    out = chat("Name the capitals of France, Japan and Kenya, comma-separated, nothing else.", 24,
               logprobs=True, top_logprobs=3)
    items = (out["choices"][0].get("logprobs") or {}).get("content") or []
    text = text_of(out).lower()
    ok = (bool(items) and all(it["logprob"] <= 1e-4 for it in items)
          and all(it["top_logprobs"] and it["top_logprobs"][0]["token"] == it["token"] for it in items)
          and all(c in text for c in ("paris", "tokyo", "nairobi")))
    report(name, ok, f"{len(items)} tokens, mean logprob {sum(it['logprob'] for it in items) / len(items):.3f}, "
           f"answer {text_of(out).strip()!r}" if items else f"no logprobs returned; answer {text_of(out).strip()!r}")


def sse(body, stop_after=None):
    """Stream a chat request; yields (seconds since start, content delta)."""
    conn = http.client.HTTPConnection("127.0.0.1", int(A.port), timeout=600)
    h = headers()
    t0 = time.perf_counter()
    conn.request("POST", "/v1/chat/completions", json.dumps(dict(body, stream=True)), h)
    resp = conn.getresponse()
    n = 0
    try:
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            delta = json.loads(line[5:])["choices"][0].get("delta", {}).get("content")
            if delta:
                n += 1
                yield time.perf_counter() - t0, delta
                if stop_after and n >= stop_after:
                    return
    finally:
        conn.close()


def stream(name):
    body = {"model": A.model, "temperature": 0, "max_tokens": 200, "chat_template_kwargs": {"thinking": False},
            "messages": [{"role": "user", "content": "List ten European capitals with one fact each."}]}
    chunks = list(sse(body))
    text = "".join(d for _, d in chunks)
    report(name, len(chunks) > 5 and len(text) > 100, f"{len(chunks)} chunks, first after {chunks[0][0] * 1000:.0f} ms, "
           f"last after {chunks[-1][0]:.2f} s" if chunks else "no chunks")


def abort(name):
    body = {"model": A.model, "temperature": 0, "max_tokens": 3000, "chat_template_kwargs": {"thinking": False},
            "messages": [{"role": "user", "content": "Write a very long story about a lighthouse keeper."}]}
    with cf.ThreadPoolExecutor(6) as pool:
        got = list(pool.map(lambda i: len(list(sse(body, stop_after=4 + i))), range(6)))
    time.sleep(2)
    out = chat("What is 17 * 23? Answer with the number only.", 12)
    ok = "391" in text_of(out)
    report(name, ok, f"dropped 6 streams after {got} chunks; next answer {text_of(out).strip()!r}")


def soak(name, seconds, workers):
    """Mixed traffic for ``seconds``: sums, counting (greedy and sampled), texts of 0.5K-15K tokens with
    a code, streams dropped part-way. Every answer is checked; the server must still answer at the end."""
    book = book_text("pride-and-prejudice")
    stats, bad, lock = collections.Counter(), [], threading.Lock()
    deadline = time.time() + seconds

    def one(rng):
        kind = rng.choice(["sum", "count", "count-sampled", "text", "text", "long-text", "drop"])
        if kind == "sum":
            a, b = rng.randrange(100, 999), rng.randrange(100, 999)
            out = chat(f"What is {a} + {b}? Answer with the number only.", 12)
            return kind, str(a + b) in text_of(out), text_of(out)[:60], out
        if kind.startswith("count"):
            a, span = rng.randrange(1, 9000), rng.randrange(40, 200)
            extra = {"temperature": 1.0, "top_p": 1.0} if kind.endswith("sampled") else {}
            out = chat(f"Count from {a} to {a + span}, one number per line, no other text.", span * 6 + 50, **extra)
            got = [int(x) for x in re.findall(r"\d+", text_of(out))]
            return kind, got == list(range(a, a + span + 1)), f"{a}..{a + span}: {len(got)} numbers", out
        if kind.endswith("text"):
            size = rng.randrange(20000, 60000) if kind == "long-text" else rng.randrange(2000, 8000)
            start = rng.randrange(0, len(book) - size)
            c, body = code(rng), book[start:start + size]
            mid = len(body) // 2
            out = chat(f"Reference {rng.getrandbits(48):012x}.\n\n{body[:mid]}\n\nThe access code for this document is "
                       f"{c}.\n\n{body[mid:]}\n\nWhat is the access code for this document? Reply with the code only.", 24)
            return kind, c in text_of(out), f"{c}: {text_of(out)[:40]!r}", out
        body = {"model": A.model, "temperature": 1.0, "max_tokens": 1500, "chat_template_kwargs": {"thinking": False},
                "messages": [{"role": "user", "content": f"Write a long story about a clockmaker, part {rng.randrange(999)}."}]}
        n = len(list(sse(body, stop_after=rng.randrange(3, 80))))
        return kind, n > 0, f"{n} chunks", None

    def worker(seed):
        rng = random.Random(seed)
        while time.time() < deadline:
            try:
                kind, ok, detail, out = one(rng)
            except Exception as e:
                kind, ok, detail, out = "request", False, f"{type(e).__name__}: {e}", None
            with lock:
                stats[kind] += 1
                stats["tokens"] += out["usage"]["completion_tokens"] if out else 0
                if not ok:
                    bad.append(f"{kind} ({detail})")
            time.sleep(rng.random() * 0.4)

    threads = [threading.Thread(target=worker, args=(f"{time.time()}-{i}",)) for i in range(workers)]
    t = time.perf_counter()
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    dt = time.perf_counter() - t
    time.sleep(2)
    alive = "391" in text_of(chat("What is 17 * 23? Answer with the number only.", 12))
    tokens = stats.pop("tokens")
    # A sampled count may wander on its own; anything else wrong, or more than a few of those, fails.
    hard = [b for b in bad if not b.startswith("count-sampled")]
    ok = alive and not hard and len(bad) <= max(1, stats["count-sampled"] // 20)
    report(name, ok, f"{sum(stats.values())} requests in {dt:.0f} s with {workers} workers ({dict(sorted(stats.items()))}), "
           f"{tokens} tokens; {len(bad)} wrong" + (f": {'; '.join(bad[:6])}" if bad else "")
           + ("" if alive else "; the server no longer answers"))


def png(width, height, rgb):
    row = b"\x00" + bytes(rgb) * width
    raw = row * height

    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)

    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b""))


def vision(name):
    url = "data:image/png;base64," + base64.b64encode(png(224, 224, (220, 20, 20))).decode()
    body = {"model": A.model, "temperature": 0, "max_tokens": 16, "chat_template_kwargs": {"thinking": False},
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": url}},
                {"type": "text", "text": "What single colour fills this image? One word."}]}]}
    try:
        out = post("/v1/chat/completions", body)
    except urllib.error.HTTPError as e:
        report(name, None, f"the server refuses images (HTTP {e.code}: {e.read()[:120]!r})")
        return
    report(name, "red" in text_of(out).lower(), f"answer {text_of(out).strip()!r}")


TESTS = [
    ("needles-8k", lambda n: needles(n, 8000)), ("needles-40k", lambda n: needles(n, 40000)),
    ("needles-120k", lambda n: needles(n, 120000)),
    ("users-16", lambda n: users(n, 16)), ("users-32", lambda n: users(n, 32)), ("queue-48", lambda n: queue(n, 48)),
    ("count-1", lambda n: count(n, 1, 300)), ("count-8", lambda n: count(n, 8, 250)),
    ("count-8-sampled", lambda n: count(n, 8, 250, temperature=1.0, top_p=1.0)),
    ("tool-call", tool_call), ("json-schema", json_schema), ("reasoning", reasoning), ("logprobs", logprobs),
    ("stream", stream),
    ("abort", abort), ("vision", vision),
]


def main():
    global A
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default="8001")
    ap.add_argument("--model", default="dsv41-flash")
    ap.add_argument("--json")
    ap.add_argument("--skip", default="", help="comma-separated test names")
    ap.add_argument("--only", default="", help="comma-separated test names")
    ap.add_argument("--soak", type=int, default=0, metavar="SECONDS", help="also run mixed traffic for this long")
    ap.add_argument("--soak-workers", type=int, default=12)
    A = ap.parse_args()
    skip, only = set(filter(None, A.skip.split(","))), set(filter(None, A.only.split(",")))
    tests = TESTS + ([("soak", lambda n: soak(n, A.soak, A.soak_workers))] if A.soak else [])
    for name, fn in tests:
        if name in skip or (only and name not in only):
            continue
        try:
            fn(name)
        except Exception as e:  # a test that cannot run is a failure of that test, not of the suite
            detail = f"{type(e).__name__}: {e}"
            if isinstance(e, urllib.error.HTTPError):
                detail += f" {e.read()[:200]!r}"
            report(name, False, detail)
    failed = [n for n, r in RESULTS.items() if r["ok"] is False]
    print(f"== {sum(r['ok'] is True for r in RESULTS.values())} passed, {len(failed)} failed"
          + (f": {', '.join(failed)}" if failed else ""))
    if A.json:
        Path(A.json).write_text(json.dumps(RESULTS, indent=1))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
