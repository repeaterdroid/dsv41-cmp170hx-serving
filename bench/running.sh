#!/bin/bash
# Bench the 8-card server that is already up (no restart): correctness first (bench/sanity.py),
# then the MiaAI decode protocol and the cold prefill, with telemetry of all eight cards and the
# kernel Xid count around it.
#
#   LABEL=tp2pp4-dspark USERS=1,2,4,8 bench/running.sh
#
# Results: bench/results/<timestamp>-<label>/
set -u
cd "$(dirname "$0")/.."
LABEL="${LABEL:-run}"; USERS="${USERS:-1,2,4,8}"; PORT="${PORT:-8001}"
API_KEY="$(sed -n 's/^API_KEY=//p' .env 2>/dev/null | tail -1)"; export API_KEY
OUT="bench/results/$(date +%Y%m%d-%H%M%S)-$LABEL"; mkdir -p "$OUT"
xids() { sudo -n journalctl -k -b --no-pager 2>/dev/null | grep -c Xid; }
x0=$(xids)
sed 's/\x1b\[[0-9;]*m//g' logs/serve.log 2>/dev/null | grep -E 'Pipeline stage|GPU KV cache size|Available KV cache|Model loading took|gate is closed|Decoder SWA|Error|Traceback' \
    | awk '!seen[$0]++' | tail -80 > "$OUT/serve-key-lines.log"
echo "== $LABEL  $(date +%T)  $(grep -oE 'GPU KV cache size: [0-9,]+ tokens.*' "$OUT/serve-key-lines.log" | tail -1)"
nvidia-smi --query-gpu=timestamp,index,power.draw,clocks.sm,temperature.gpu,temperature.memory,utilization.gpu \
    --format=csv,noheader -l 1 > "$OUT/telemetry.csv" &
tel=$!
python3 bench/sanity.py --port "$PORT" --json "$OUT/sanity.json" > "$OUT/sanity.log" 2>&1
grep -E "^--- (needle|prompt NLL)" "$OUT/sanity.log"
python3 bench/mia.py --port "$PORT" --model dsv41-flash --label "$LABEL" --users "$USERS" > "$OUT/mia.log" 2>&1
grep -E "^MIA " "$OUT/mia.log" | tail -1
python3 bench/prefill.py --port "$PORT" --model dsv41-flash > "$OUT/prefill.log" 2>&1
grep -E "cold prefill median" "$OUT/prefill.log" | tail -1
kill $tel 2>/dev/null
echo "   new Xid: $(( $(xids) - x0 ))"
awk -F', ' '{p[$2]=($3+0>p[$2]?$3+0:p[$2]); t[$2]=($5>t[$2]?$5:t[$2]); m[$2]=($6>m[$2]?$6:m[$2])} END {for (i in p) printf "   gpu %s peak %.0f W core %s C hbm %s C\n", i, p[i], t[i], m[i]}' "$OUT/telemetry.csv" | sort
echo "done $(date +%T): $OUT"
