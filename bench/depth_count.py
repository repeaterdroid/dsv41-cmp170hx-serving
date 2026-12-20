#!/usr/bin/env python3
"""depth_count.py PORT DEPTH N [KIND] [MODEL]: N streamed greedy requests after DEPTH tokens of context (count
or prose); prints the time to the first token and the decode rate after it. Sends the key of the checkout's
.env when there is one."""
import hashlib
import json
import sys
import time
import urllib.request
from pathlib import Path

port, depth, n = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
kind = sys.argv[4] if len(sys.argv) > 4 else "count"
base = f"http://127.0.0.1:{port}"
M = sys.argv[5] if len(sys.argv) > 5 else "dsv41-flash"
HDR = {"Content-Type": "application/json"}
_env = Path(__file__).resolve().parent.parent / ".env"
if _env.exists():
    for _line in _env.read_text().splitlines():
        if _line.startswith("API_KEY="):
            HDR["Authorization"] = "Bearer " + _line[len("API_KEY="):].strip().strip("\"'")
ASK = {"count": "Ignore any text above. Count from 1 to 400, one number per line, nothing else.",
       "prose": "Continue the story from exactly where the text above stops. Write about 400 words in the same style."}


def post(path, body, timeout=3600):
    req = urllib.request.Request(base + path, json.dumps(body).encode(), HDR)
    return json.load(urllib.request.urlopen(req, timeout=timeout))


excerpt = ""
if depth:
    text = (Path(__file__).resolve().parent / ".cache" / "war-and-peace.txt").read_text(encoding="utf-8", errors="replace")
    text = text[text.find("CHAPTER I"):]
    ids = post("/tokenize", {"model": M, "prompt": text[: 6 * depth]})["tokens"][:depth]
    excerpt = post("/detokenize", {"model": M, "tokens": ids})["prompt"] + "\n\n"
for i in range(n):
    body = {"model": M, "max_tokens": 400, "temperature": 0, "stream": True, "stream_options": {"include_usage": True},
            "messages": [{"role": "user", "content": excerpt + ASK[kind]}],
            "chat_template_kwargs": {"enable_thinking": False, "thinking": False}}
    req = urllib.request.Request(base + "/v1/chat/completions", json.dumps(body).encode(), HDR)
    t0 = time.perf_counter()
    first = last = None
    usage = {}
    text = []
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
                    now = time.perf_counter()
                    first = first or now
                    last = now
    done = usage.get("completion_tokens", 0)
    print(f"depth {depth:6d} {kind} #{i}: first token {first - t0:6.2f} s, {done} tokens, "
          f"{(done - 1) / (last - first):6.1f} tok/s after it, text sha1 "
          f"{hashlib.sha1(''.join(text).encode()).hexdigest()[:12]}", flush=True)
