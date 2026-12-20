#!/usr/bin/env python3
"""Parity & A/B Throughput Benchmark for hyb6mx + DeepInfer-SM80 v0.2 Graft (1017 & 1214).

Measures against an OpenAI-compatible vLLM endpoint:
  1. Deterministic greedy canary outputs & needle-in-a-haystack verification (T=0).
  2. Cold uncached prefill throughput & TTFT at 16K and 40K tokens (unique cache salts).
  3. Concurrent speculative decode throughput (C = 1, 4, 8, 16) on Code and Prose workloads.
  4. Prometheus `/metrics` DSpark draft acceptance rate.
  5. Optional `--compare <baseline.json>` summary table (speedup ratios & canary parity).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Any


CANARIES = [
    {
        "id": "code_tarjan",
        "kind": "code",
        "prompt": (
            "Write a clean, self-contained Python 3 implementation of Tarjan's strongly "
            "connected components algorithm with iterative DFS (no recursion limit issues) "
            "and 3 unit tests."
        ),
        "max_tokens": 256,
    },
    {
        "id": "math_CRT",
        "kind": "math",
        "prompt": (
            "Find the smallest positive integer x such that x ≡ 2 (mod 3), x ≡ 3 (mod 5), "
            "x ≡ 2 (mod 7), and x ≡ 4 (mod 11). End your response with ANSWER: <integer>."
        ),
        "expect_substr": "343",  # 343 % 3=1 -> wait: 23 % 3=2, 23%5=3, 23%7=2, 23+105*k ≡ 4 mod 11 -> 2+6k ≡ 4 -> 6k ≡ 2 -> k=4 -> 443!
        "max_tokens": 384,
    },
    {
        "id": "prose_arch",
        "kind": "prose",
        "prompt": (
            "Explain how PCIe Gen4 switch topologies interact with tensor parallelism and "
            "pipeline parallelism on 8-GPU Ampere servers without NVLink, focusing on "
            "all-reduce latency vs activation hand-off bandwidth."
        ),
        "max_tokens": 256,
    },
]
CANARIES[1]["expect_substr"] = "443"

CODE_BENCH_PROMPT = (
    "Implement a production-grade lock-free ring buffer and work-stealing deque in Rust "
    "with explicit memory orderings (Acquire/Release/SeqCst), ABA hazard explanation, "
    "and comprehensive concurrency stress tests."
)
PROSE_BENCH_PROMPT = (
    "Provide a detailed technical history of error-correcting codes in high-bandwidth "
    "memory (HBM2e and HBM3), covering on-die ECC, row remapping, scrub intervals, "
    "and soft-error mitigation under high-density compute workloads."
)


def _headers(api_key: str) -> dict[str, str]:
    h = {"Content-Type": "application/json"}
    if api_key:
        h["Authorization"] = f"Bearer {api_key}"
    return h


def _post_json(url: str, payload: dict[str, Any], api_key: str, timeout: float = 600.0) -> dict[str, Any]:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers=_headers(api_key),
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _stream_chat(
    base_url: str,
    model: str,
    prompt: str,
    max_tokens: int,
    temperature: float,
    api_key: str,
    extra_body: dict[str, Any] | None = None,
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if extra_body:
        body.update(extra_body)
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers=_headers(api_key),
        method="POST",
    )
    t0 = time.perf_counter()
    ttft: float | None = None
    chunks: list[str] = []
    usage: dict[str, Any] = {}
    with urllib.request.urlopen(req, timeout=900.0) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data: "):
                continue
            data = line[6:]
            if data == "[DONE]":
                break
            obj = json.loads(data)
            if obj.get("usage"):
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                txt = (
                    (delta.get("reasoning") or "")
                    + (delta.get("reasoning_content") or "")
                    + (delta.get("content") or "")
                )
                if txt:
                    if ttft is None:
                        ttft = time.perf_counter() - t0
                    chunks.append(txt)
    t_end = time.perf_counter()
    wall = t_end - t0
    if ttft is None:
        ttft = wall
    comp_toks = int(usage.get("completion_tokens") or 0)
    prompt_toks = int(usage.get("prompt_tokens") or 0)
    cached_toks = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
    decode_time = max(wall - ttft, 1e-6)
    return {
        "text": "".join(chunks),
        "ttft_s": ttft,
        "wall_s": wall,
        "decode_s": decode_time,
        "prompt_tokens": prompt_toks,
        "cached_tokens": cached_toks,
        "completion_tokens": comp_toks,
        "decode_tok_s": comp_toks / decode_time if comp_toks > 0 else 0.0,
        "e2e_tok_s": comp_toks / max(wall, 1e-6) if comp_toks > 0 else 0.0,
    }


def _fetch_dspark_metrics(base_url: str, api_key: str) -> dict[str, float]:
    out: dict[str, float] = {}
    try:
        req = urllib.request.Request(f"{base_url.rstrip('/')}/metrics", headers=_headers(api_key))
        with urllib.request.urlopen(req, timeout=10.0) as resp:
            text = resp.read().decode("utf-8", errors="replace")
        for key in ("num_drafts", "num_draft_tokens", "num_accepted_tokens"):
            m = re.findall(rf"^vllm:spec_decode_{key}(?:\{{[^}}]*\}})?\s+([0-9.eE+-]+)", text, flags=re.M)
            if m:
                out[key] = sum(float(v) for v in m)
    except Exception:
        pass
    return out


def _build_haystack_prompt(approx_tokens: int, salt: str, needle: str) -> str:
    # ~18 tokens per line -> deterministic length, unique cache salt at token 0
    block = (
        "System log frame: PCIe switch PEX88096 lane Deskew OK, HBM2e scrub cycle nominal, "
        "MLA compressed KV slot ring verified clean.\n"
    )
    n_blocks = max(10, int(approx_tokens / 22))
    half = n_blocks // 2
    return (
        f"[CACHE_SALT={salt}]\n"
        + (block * half)
        + f"\nCRITICAL_VERIFICATION_CODE: {needle}\n"
        + (block * (n_blocks - half))
        + "\nWhat is the exact CRITICAL_VERIFICATION_CODE in the log above? Reply with ONLY the code."
    )


def run_suite(args: argparse.Namespace) -> dict[str, Any]:
    api_key = args.api_key or os.environ.get("API_KEY", "")
    print(f"==> Warming server {args.url} (model={args.model}, label={args.label})...")
    _stream_chat(args.url, args.model, f"[{uuid.uuid4()}] Say OK.", 16, 0.0, api_key)

    results: dict[str, Any] = {
        "label": args.label,
        "model": args.model,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "canaries": {},
        "cold_prefill": {},
        "decode": {},
    }

    # 1. Greedy Canaries
    print("==> 1. Running deterministic T=0 canaries...")
    for c in CANARIES:
        r = _stream_chat(
            args.url,
            args.model,
            c["prompt"],
            c["max_tokens"],
            0.0,
            api_key,
            extra_body={"reasoning_effort": "none"},
        )
        ok = True
        if "expect_substr" in c:
            ok = c["expect_substr"] in r["text"]
        results["canaries"][c["id"]] = {
            "pass": ok,
            "completion_tokens": r["completion_tokens"],
            "decode_tok_s": round(r["decode_tok_s"], 2),
            "text_head": r["text"][:240],
            "text_full": r["text"],
        }
        print(f"  [{c['id']}] pass={ok} tok/s={r['decode_tok_s']:.1f} head={r['text'][:70]!r}")

    # 2. Cold Prefill + Needle Verification (16K & 40K)
    print("==> 2. Running cold prefill + needle verification...")
    for target_k in (int(x) for x in args.prefill_ks.split(",") if x.strip()):
        salt = uuid.uuid4().hex
        needle = f"OMEGA-{uuid.uuid4().hex[:8].upper()}"
        prompt = _build_haystack_prompt(target_k * 1024, salt, needle)
        r = _stream_chat(
            args.url,
            args.model,
            prompt,
            32,
            0.0,
            api_key,
            extra_body={"reasoning_effort": "none"},
        )
        uncached = max(r["prompt_tokens"] - r["cached_tokens"], 1)
        prefill_tps = uncached / max(r["ttft_s"], 1e-6)
        needle_ok = needle in r["text"]
        results["cold_prefill"][f"{target_k}k"] = {
            "prompt_tokens": r["prompt_tokens"],
            "cached_tokens": r["cached_tokens"],
            "ttft_s": round(r["ttft_s"], 3),
            "prefill_tok_s": round(prefill_tps, 1),
            "needle_pass": needle_ok,
            "reply": r["text"].strip()[:80],
        }
        print(
            f"  [prefill {target_k}K] {r['prompt_tokens']} tok (cached={r['cached_tokens']}) "
            f"TTFT={r['ttft_s']:.2f}s -> {prefill_tps:,.1f} tok/s | needle={needle_ok}"
        )

    # 3. Concurrent Decode Scaling (Code & Prose)
    concurrencies = [int(x) for x in args.concurrencies.split(",") if x.strip()]
    m_before = _fetch_dspark_metrics(args.url, api_key)
    for kind, base_prompt in (("code", CODE_BENCH_PROMPT), ("prose", PROSE_BENCH_PROMPT)):
        results["decode"][kind] = {}
        for conc in concurrencies:
            salted_prompts = [f"[REQ_SALT={uuid.uuid4().hex}]\n{base_prompt}" for _ in range(conc)]
            t_start = time.perf_counter()
            with concurrent.futures.ThreadPoolExecutor(max_workers=conc) as pool:
                futs = [
                    pool.submit(
                        _stream_chat,
                        args.url,
                        args.model,
                        p,
                        args.decode_tokens,
                        0.0,
                        api_key,
                    )
                    for p in salted_prompts
                ]
                outs = [f.result() for f in futs]
            wall_span = time.perf_counter() - t_start
            total_comp = sum(o["completion_tokens"] for o in outs)
            agg_wall_tps = total_comp / max(wall_span, 1e-6)
            sum_stream_decode_tps = sum(o["decode_tok_s"] for o in outs)
            results["decode"][kind][f"c{conc}"] = {
                "concurrency": conc,
                "total_completion_tokens": total_comp,
                "wall_s": round(wall_span, 3),
                "agg_wall_tok_s": round(agg_wall_tps, 1),
                "sum_decode_tok_s": round(sum_stream_decode_tps, 1),
                "per_seq_decode_tok_s": round(sum_stream_decode_tps / conc, 1),
            }
            print(
                f"  [decode {kind:5s} C={conc:2d}] agg_decode={sum_stream_decode_tps:7.1f} tok/s "
                f"(wall={agg_wall_tps:7.1f} tok/s, {sum_stream_decode_tps/conc:5.1f}/seq)"
            )
    m_after = _fetch_dspark_metrics(args.url, api_key)
    d_toks = m_after.get("num_draft_tokens", 0.0) - m_before.get("num_draft_tokens", 0.0)
    a_toks = m_after.get("num_accepted_tokens", 0.0) - m_before.get("num_accepted_tokens", 0.0)
    d_steps = m_after.get("num_drafts", 0.0) - m_before.get("num_drafts", 0.0)
    if d_toks > 0:
        results["dspark"] = {
            "draft_accept_pct": round(100.0 * a_toks / d_toks, 2),
            "mean_accepted_len": round(1.0 + (a_toks / max(d_steps, 1.0)), 3),
            "draft_steps": int(d_steps),
        }
        print(
            f"  [DSpark] accept={results['dspark']['draft_accept_pct']:.2f}% "
            f"(mean_len={results['dspark']['mean_accepted_len']:.3f} over {int(d_steps)} steps)"
        )
    return results


def print_comparison(base: dict[str, Any], cand: dict[str, Any]) -> str:
    lines = [
        f"## A/B Comparison: `{base['label']}` -> `{cand['label']}`",
        "",
        "| Metric | Baseline (`GRAFT=0`) | Grafted (`GRAFT=1`) | Speedup / Parity |",
        "| :--- | :---: | :---: | :---: |",
    ]
    for cid, b_c in base.get("canaries", {}).items():
        c_c = cand.get("canaries", {}).get(cid, {})
        exact = b_c.get("text_full") == c_c.get("text_full")
        b_toks = set((b_c.get("text_full") or "").split())
        c_toks = set((c_c.get("text_full") or "").split())
        jacc = len(b_toks & c_toks) / max(len(b_toks | c_toks), 1)
        lines.append(
            f"| Canary `{cid}` | pass={b_c.get('pass')} ({b_c.get('decode_tok_s')} tok/s) | "
            f"pass={c_c.get('pass')} ({c_c.get('decode_tok_s')} tok/s) | "
            f"{'EXACT' if exact else f'Jaccard={jacc:.2f}'} |"
        )
    for pk, b_p in base.get("cold_prefill", {}).items():
        c_p = cand.get("cold_prefill", {}).get(pk, {})
        bt, ct = float(b_p.get("prefill_tok_s", 0)), float(c_p.get("prefill_tok_s", 0))
        ratio = f"**`{ct/bt:.2f}x`**" if bt > 0 else "n/a"
        lines.append(
            f"| Cold Prefill `{pk.upper()}` | `{bt:,.1f} tok/s` (`{b_p.get('ttft_s')}s`, needle={b_p.get('needle_pass')}) | "
            f"**`{ct:,.1f} tok/s`** (`{c_p.get('ttft_s')}s`, needle={c_p.get('needle_pass')}) | {ratio} |"
        )
    for kind in ("code", "prose"):
        for ck, b_d in base.get("decode", {}).get(kind, {}).items():
            c_d = cand.get("decode", {}).get(kind, {}).get(ck, {})
            bt, ct = float(b_d.get("sum_decode_tok_s", 0)), float(c_d.get("sum_decode_tok_s", 0))
            bw, cw = float(b_d.get("agg_wall_tok_s", 0)), float(c_d.get("agg_wall_tok_s", 0))
            ratio = f"**`{ct/bt:.2f}x`** (`{(ct/bt - 1)*100:+.1f}%`, wall `{(cw/bw - 1)*100:+.1f}%`)" if bt > 0 and bw > 0 else "n/a"
            lines.append(
                f"| Decode `{kind}` `{ck.upper()}` | `{bt:,.1f} tok/s` (wall `{bw:,.1f}`) | "
                f"**`{ct:,.1f} tok/s`** (wall `{cw:,.1f}`) | {ratio} |"
            )
    md = "\n".join(lines) + "\n"
    print("\n" + md)
    return md


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default=os.environ.get("VLLM_BASE_URL", "http://127.0.0.1:8000"))
    ap.add_argument("--model", default="dsv41-flash")
    ap.add_argument("--label", required=True)
    ap.add_argument("--api-key", default="")
    ap.add_argument("--prefill-ks", default="16,40")
    ap.add_argument("--concurrencies", default="1,4,8,16")
    ap.add_argument("--decode-tokens", type=int, default=256)
    ap.add_argument("--out", required=True)
    ap.add_argument("--compare", default="")
    ap.add_argument("--summary-md", default="")
    args = ap.parse_args()

    res = run_suite(args)
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"==> Saved benchmark results -> {out_p}")

    if args.compare and Path(args.compare).is_file():
        base = json.loads(Path(args.compare).read_text(encoding="utf-8"))
        md = print_comparison(base, res)
        if args.summary_md:
            Path(args.summary_md).write_text(md, encoding="utf-8")


if __name__ == "__main__":
    main()

