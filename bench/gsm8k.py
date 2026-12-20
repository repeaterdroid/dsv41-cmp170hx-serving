#!/usr/bin/env python3
"""GSM8K task-level check (stdlib only): 5-shot raw completions, greedy, exact final-number match.

  bench/gsm8k.py DATA_JSON OUT_JSON [--port 8001] [--model dsv41-flash] [--n 295] [--conc 8] [--nonce]

DATA_JSON: a list of {"q": question, "a": answer ending in "#### number"}; problems 0-4 are the
few-shot exemplars, the next n are scored. --nonce starts every prompt with its own line, so the
prefix cache never serves the exemplars and the whole prompt (~900 tokens) runs through the prefill
kernels: the setting to compare two prefill kernels with. --compare A.json B.json lists the problems
two runs answer differently."""
import argparse
import concurrent.futures as cf
import json
import os
import re
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CALC = re.compile(r"<<[^>]*>>")
FINAL = re.compile(r"####\s*(-?[\d,]*\.?\d+)")
NUM = re.compile(r"-?\d[\d,]*\.?\d*")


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


def norm(x):
    x = x.replace(",", "").strip().rstrip(".")
    try:
        f = float(x)
        return str(int(f)) if f == int(f) else str(f)
    except ValueError:
        return x


def extract(text):
    m = FINAL.search(text)
    if m:
        return norm(m.group(1))
    nums = NUM.findall(text)
    return norm(nums[-1]) if nums else None


def compare(pa, pb):
    A, B = json.load(open(pa)), json.load(open(pb))
    a = {r["i"]: r for r in A["results"]}
    b = {r["i"]: r for r in B["results"]}
    both = sorted(set(a) & set(b))
    only_a = sum(a[i]["ok"] and not b[i]["ok"] for i in both)
    only_b = sum(b[i]["ok"] and not a[i]["ok"] for i in both)
    same_text = sum(a[i]["text"] == b[i]["text"] for i in both)
    print(f"A {A['correct']}/{A['n']}  B {B['correct']}/{B['n']}  right only in A {only_a}, only in B {only_b}; "
          f"answers with the same last 300 characters: {same_text}/{len(both)}")


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "--compare":
        compare(sys.argv[2], sys.argv[3])
        return
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("out")
    ap.add_argument("--port", default=os.environ.get("PORT", "8001"))
    ap.add_argument("--model", default="dsv41-flash")
    ap.add_argument("--n", type=int, default=295)
    ap.add_argument("--conc", type=int, default=8)
    ap.add_argument("--nonce", action="store_true")
    a = ap.parse_args()
    base = f"http://127.0.0.1:{a.port}"
    rows = json.load(open(a.data))
    shots = "".join(f"Question: {r['q']}\nAnswer: {CALC.sub('', r['a'])}\n\n" for r in rows[:5])
    items = rows[5:5 + a.n]
    hdr = headers()

    def run(i_r):
        i, r = i_r
        head = f"Worksheet {i * 7919 + 1013}\n\n" if a.nonce else ""
        body = {"model": a.model, "prompt": head + shots + f"Question: {r['q']}\nAnswer:", "max_tokens": 320,
                "temperature": 0.0, "stop": ["\n\nQuestion:", "Question:"]}
        req = urllib.request.Request(f"{base}/v1/completions", data=json.dumps(body).encode(), headers=hdr)
        text = "ERROR"
        for _ in range(3):
            try:
                with urllib.request.urlopen(req, timeout=900) as resp:
                    text = json.load(resp)["choices"][0]["text"]
                break
            except Exception as e:  # noqa: BLE001
                text = f"ERROR {e}"
                time.sleep(5)
        gold = norm(FINAL.search(r["a"]).group(1))
        pred = extract(text)
        return {"i": i, "gold": gold, "pred": pred, "ok": pred == gold, "text": text[-300:]}

    t0 = time.time()
    with cf.ThreadPoolExecutor(a.conc) as ex:
        res = sorted(ex.map(run, enumerate(items)), key=lambda x: x["i"])
    out = {"n": len(res), "correct": sum(r["ok"] for r in res),
           "accuracy": round(sum(r["ok"] for r in res) / len(res), 4),
           "errors": sum(r["text"].startswith("ERROR") for r in res), "seconds": round(time.time() - t0, 1),
           "nonce": a.nonce, "results": res}
    json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps({k: out[k] for k in ("n", "correct", "accuracy", "errors", "seconds")}))


if __name__ == "__main__":
    main()
