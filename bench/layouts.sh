#!/bin/bash
# Check and measure the 8-card layouts on this machine, one after the other.
#
#   bench/layouts.sh                         # tp4pp2 (the default layout), DSpark on and off
#   LAYOUTS="tp4pp2 tp2pp4 tp8" SPECS=dspark bench/layouts.sh
#   ONE_M=0 ACCEPT=0 bench/layouts.sh        # skip the 1M-context start / the acceptance tests
#   OUT=bench/results/NAME bench/layouts.sh  # that folder; run again to resume (finished runs are kept)
#
# For each layout and speculation mode it restarts the server (./start.sh restart, boot check
# included), records whether it came up, the start time, the KV pool and P2P state, then runs
#   bench/sanity.py   greedy answers (compared with the 4-card recipe's, bench/ref/sanity-4card.json),
#                     a needle 6K tokens back, a prefix-cache repeat, the prompt NLL;
#   bench/accept.py   needles at 8K / 40K / 120K tokens, 16 and 32 users with their own texts, a queue
#                     of 48, tool call, JSON schema, reasoning, streaming, dropped streams, an image;
#   bench/mia.py      the MiaAI-Lab decode protocol at 1, 2, 4, 8... users up to the layout's sequences;
#   bench/loads.py    a different prompt per user, greedy and sampled at temperature 1.0;
#   bench/prefill.py  the cold prefill;
# with 1 Hz GPU telemetry, the lowest MemAvailable of the host over the run (the owner's rule: 4 GiB
# stay free) and the kernel's Xid count. With ONE_M=1 it also restarts with --max-model-len 1048576
# and records how many full 1M requests the pool holds.
#
# A new Xid stops the server and the comparison at once: a card that faults is not loaded further
# (look at it before anything else runs).
#
# Run it detached; it takes about 20 minutes per layout and mode:
#   setsid -f bench/layouts.sh > bench/layouts.out 2>&1 < /dev/null
# Results: bench/results/<timestamp>/ (per-run folders, summary.md, summary.json).
set -u
cd "$(dirname "$0")/.."
LAYOUTS="${LAYOUTS:-tp4pp2}"
SPECS="${SPECS:-dspark nospec}"
ONE_M="${ONE_M:-1}"
ACCEPT="${ACCEPT:-1}"
OUT="${OUT:-bench/results/$(date +%Y%m%d-%H%M%S)}"   # an existing folder is resumed: finished runs are kept
mkdir -p "$OUT"
API_KEY="$(sed -n 's/^API_KEY=//p' .env 2>/dev/null | tail -1)"; export API_KEY
PORT="$(sed -n 's/^PORT=//p' .env 2>/dev/null | tail -1)"; PORT="${PORT:-8001}"
MODEL="$(sed -n 's/^SERVED_MODEL_NAME=//p' .env 2>/dev/null | tail -1)"; MODEL="${MODEL:-dsv41-flash}"
SERVE_LOG=logs/serve.log
xids_since() { sudo -n journalctl -k --since "$1" --no-pager 2>/dev/null | grep -c "NVRM: Xid"; }
# The users the decode protocol runs: up to the sequences serve.sh gives the layout.
users_for() { case "$1" in tp4pp2) echo 1,2,4,8,16,32 ;; tp2pp4) echo 1,2,4,8,16 ;; *) echo 1,2,4,8 ;; esac; }

# start LAYOUT EXTRA DIR: restart the server; 0 when healthy. Copies the start output and the
# server-log lines worth keeping into DIR.
start() {
    local layout="$1" extra="$2" dir="$3" t0 rc
    ./start.sh stop >/dev/null 2>&1 || true
    t0=$(date +%s)
    LAYOUT="$layout" EXTRA_ARGS="$extra" ./start.sh restart > "$dir/start.log" 2>&1
    rc=$?
    echo $(( $(date +%s) - t0 )) > "$dir/start_seconds"
    sed 's/\x1b\[[0-9;]*m//g' "$SERVE_LOG" 2>/dev/null | grep -E '\[p2p\]|Pipeline stage|GPU KV cache size|Available KV cache|Maximum concurrency|Model loading took|gate is closed|Error|ERROR|Traceback|NotImplementedError|ValueError|OutOfMemory' \
        | awk '!seen[$0]++' | tail -80 > "$dir/serve-key-lines.log"
    return $rc
}

# watch DIR SINCE: until DIR/watch-stop appears, keep the lowest MemAvailable (kB) in DIR/mem_min_kb
# and stop the server at the first new Xid (DIR/xid-stop then holds the kernel's lines).
watch() {
    local dir="$1" since="$2" min=999999999 a n=0
    while [ ! -e "$dir/watch-stop" ]; do
        a=$(awk '/MemAvailable/{print $2}' /proc/meminfo)
        if [ "$a" -lt "$min" ]; then min=$a; echo "$min" > "$dir/mem_min_kb"; fi
        n=$((n + 1))
        if [ $((n % 5)) = 0 ] && [ ! -e "$dir/xid-stop" ] && [ "$(xids_since "$since")" -gt 0 ]; then
            sudo -n journalctl -k --since "$since" --no-pager 2>/dev/null | grep "NVRM: Xid" | head -20 > "$dir/xid-stop"
            ./start.sh stop >/dev/null 2>&1 || true
        fi
        sleep 1
    done
}

faulted=""
for layout in $LAYOUTS; do
    for spec in $SPECS; do
        run="$OUT/$layout-$spec"; mkdir -p "$run"
        if [ -e "$run/result.json" ] && [ ! -e "$run/xid-stop" ]; then echo "== $layout / $spec: done already"; continue; fi
        rm -f "$run/watch-stop" "$run/xid-stop" "$run/mem_min_kb"
        extra=""; [ "$spec" = nospec ] && extra="--speculative-config null"
        echo "== $layout / $spec  $(date +%T)"
        since="$(date '+%F %T')"
        watch "$run" "$since" &
        if ! start "$layout" "$extra" "$run"; then
            echo "   did not start (see $run/start.log, $run/serve-key-lines.log)"
            echo '{"started": false}' > "$run/result.json"
        else
            nvidia-smi --query-gpu=timestamp,index,power.draw,clocks.sm,temperature.gpu,temperature.memory --format=csv,noheader -l 1 > "$run/telemetry.csv" &
            tel=$!
            python3 bench/sanity.py --port "$PORT" --model "$MODEL" --json "$run/sanity.json" > "$run/sanity.log" 2>&1
            [ "$ACCEPT" = 1 ] && python3 bench/accept.py --port "$PORT" --model "$MODEL" --json "$run/accept.json" > "$run/accept.log" 2>&1
            python3 bench/mia.py --port "$PORT" --model "$MODEL" --label "$layout-$spec" --users "$(users_for "$layout")" > "$run/mia.log" 2>&1
            python3 bench/loads.py --port "$PORT" --model "$MODEL" --json "$run/loads.json" > "$run/loads.log" 2>&1
            python3 bench/prefill.py --port "$PORT" --model "$MODEL" > "$run/prefill.log" 2>&1
            kill $tel 2>/dev/null
            python3 - "$run" "$(xids_since "$since")" <<'PY'
import collections, csv, json, os, re, sys
run, xid = sys.argv[1], int(sys.argv[2])
load = lambda name: json.load(open(f"{run}/{name}")) if os.path.isfile(f"{run}/{name}") else None
res = {"started": True, "new_xid": xid, "start_seconds": int(open(f"{run}/start_seconds").read())}
keys = open(f"{run}/serve-key-lines.log").read()
m = re.findall(r"GPU KV cache size: ([\d,]+) tokens", keys)
res["kv_pool_tokens"] = int(m[-1].replace(",", "")) if m else None
m = re.findall(r"Available KV cache memory: ([\d.]+) GiB", keys)
res["kv_gib_per_card"] = float(m[-1]) if m else None
res["p2p"] = "enabled" if "P2P enabled" in keys else ("disabled" if "[p2p]" in keys else None)
sanity, ref = load("sanity.json"), None
if os.path.isfile("bench/ref/sanity-4card.json"):
    ref = json.load(open("bench/ref/sanity-4card.json"))
if sanity:
    res["sanity"] = {
        "greedy_same_as_4card": sum(a["answer"] == b["answer"] for a, b in zip(ref["greedy"], sanity["greedy"])) if ref else None,
        "needle": sanity["needle"]["found"], "repeat_identical": sanity["prefix_cache"]["repeat_identical"],
        "needle_after_hit": sanity["prefix_cache"]["needle_after_hit"], "nll": round(sanity["nll"]["mean_nll"], 4)}
accept = load("accept.json")
if accept is not None:
    res["accept"] = {"passed": sum(v["ok"] is True for v in accept.values()), "run": len(accept),
                     "failed": [k for k, v in accept.items() if v["ok"] is False],
                     "skipped": [k for k, v in accept.items() if v["ok"] is None]}
mia = re.findall(r"^MIA \S+ (\{.*\})$", open(f"{run}/mia.log").read(), re.M)
res["decode"] = json.loads(mia[-1]) if mia else None
res["loads"] = load("loads.json")
pre = re.findall(r"cold prefill median of \d+: (\d+) tok/s", open(f"{run}/prefill.log").read())
res["prefill_tok_s"] = int(pre[-1]) if pre else None
by = collections.defaultdict(list)
for r in csv.reader(open(f"{run}/telemetry.csv")):
    try: by[r[1].strip()].append((float(r[2].split()[0]), int(r[4]), int(r[5])))
    except (IndexError, ValueError): pass
res["peaks"] = {g: {"power_w": max(v)[0], "core_c": max(x[1] for x in v), "hbm_c": max(x[2] for x in v)} for g, v in sorted(by.items())}
json.dump(res, open(f"{run}/result.json", "w"), indent=1)
print("  ", {k: res.get(k) for k in ("kv_pool_tokens", "prefill_tok_s", "new_xid", "sanity", "accept")}, res["decode"])
PY
            if [ "$ONE_M" = 1 ] && [ ! -e "$run/xid-stop" ]; then
                mkdir -p "$run/1m"
                if start "$layout" "$extra --max-model-len 1048576" "$run/1m"; then
                    grep -oE "Maximum concurrency for 1,048,576 tokens per request: [0-9.]+x" "$run/1m/serve-key-lines.log" | tail -1 | sed 's/.*: //' > "$run/1m/concurrency"
                    echo "   1M requests at once: $(cat "$run/1m/concurrency")"
                else
                    echo "   1M profile did not start"
                fi
            fi
        fi
        touch "$run/watch-stop"; wait
        if [ -e "$run/xid-stop" ]; then
            echo "   Xid during this run: server stopped, comparison stopped"; sed 's/^/   /' "$run/xid-stop" | head -5
            faulted="$layout-$spec"; break 2
        fi
    done
done
./start.sh stop >/dev/null 2>&1 || true

python3 - "$OUT" "$faulted" <<'PY'
import json, os, sys
out, faulted = sys.argv[1], sys.argv[2]
LOADS = ("1 code", "1 structured", "1 prose", "4 code", "4 structured", "16 code", "16 prose")
rows = []
table = ["| layout | spec | up | start s | KV pool | 1M at once | same as 4-card | checks | RAM left GiB | Xid |",
         "|---|---|---|---:|---:|---:|---|---|---:|---:|"]
speed = ["", "MiaAI protocol (every user the same prompt, temperature 0), tok/s structured/code/prose; cold prefill tok/s:", "",
         "| layout | spec | 1 user | 2 users | 4 users | 8 users | 16 users | 32 users | prefill |", "|---|---|---|---|---|---|---|---|---:|"]
loads = ["", "A different prompt per user (bench/loads.py), tok/s greedy / sampled at temperature 1.0:", "",
         "| layout | spec | " + " | ".join(l.replace("structured", "JSON").replace("prose", "essay") for l in LOADS) + " |",
         "|---|---|" + "---|" * len(LOADS)]
for name in sorted(os.listdir(out)):
    p = os.path.join(out, name, "result.json")
    if not os.path.isfile(p): continue
    r = json.load(open(p)); layout, spec = name.rsplit("-", 1)
    c = os.path.join(out, name, "1m", "concurrency")
    r["one_m_concurrency"] = open(c).read().strip() if os.path.isfile(c) else None
    m = os.path.join(out, name, "mem_min_kb")
    r["mem_available_min_gib"] = round(int(open(m).read()) / 1048576, 1) if os.path.isfile(m) else None
    rows.append(dict(r, layout=layout, spec=spec))
    d = r.get("decode") or {}
    f = lambda u: "/".join(str(round(d[f"{kind} {u}u"])) if f"{kind} {u}u" in d else "-" for kind in ("structured", "code", "prose"))
    s, a = r.get("sanity") or {}, r.get("accept")
    same = f"{s.get('greedy_same_as_4card', '-')}/4, NLL {s.get('nll', '-')}" if s else "-"
    checks = "-"
    if s or a:
        bad = [k for k in ("needle", "repeat_identical", "needle_after_hit") if s and not s.get(k)] + ((a or {}).get("failed") or [])
        n = (3 if s else 0) + ((a or {}).get("run") or 0)
        checks = f"{n - len(bad)}/{n}" + (f" (failed: {', '.join(bad)})" if bad else "")
    table.append(f"| {layout} | {spec} | {'yes' if r.get('started') else 'NO'} | {r.get('start_seconds', '-')} | "
                 f"{r.get('kv_pool_tokens') or '-'} | {r.get('one_m_concurrency') or '-'} | {same} | {checks} | "
                 f"{r.get('mem_available_min_gib') or '-'} | {r.get('new_xid', '-')} |")
    if not r.get("started"): continue
    speed.append(f"| {layout} | {spec} | " + " | ".join(f(u) for u in (1, 2, 4, 8, 16, 32)) + f" | {r.get('prefill_tok_s') or '-'} |")
    l = r.get("loads") or {}
    cell = lambda k: "/".join(str(round(l[f"{k} T{t}"])) if f"{k} T{t}" in l else "-" for t in (0, 1))
    loads.append(f"| {layout} | {spec} | " + " | ".join(cell(k) for k in LOADS) + " |")
if faulted:
    table.append(f"\nStopped at {faulted}: the kernel logged an Xid (see its xid-stop file).")
text = "\n".join(table + speed + loads) + "\n"
json.dump(rows, open(os.path.join(out, "summary.json"), "w"), indent=1)
open(os.path.join(out, "summary.md"), "w").write(text)
print(text)
PY
echo "results: $OUT"
