#!/bin/bash
# One timed load on the server that is up with VLLM_SM80_LIGHT_TIMING (dir /cache/lt):
# N concurrent chat requests of TOKENS tokens between two timer dumps, then the per-stage
# summary (bench/lt_summary.py, run in the container, which has numpy).
#
#   bench/lt_load.sh 8 [TOKENS=400] [KIND=structured|prose|code|count]
#   TEMP=1 bench/lt_load.sh 8 400 code       # sampled (the server's default) instead of greedy
set -u
cd "$(dirname "$0")/.."
N="${1:-1}"; TOKENS="${2:-400}"; KIND="${3:-structured}"; PORT="${PORT:-8001}"; TEMP="${TEMP:-0}"
API_KEY="$(sed -n 's/^API_KEY=//p' .env 2>/dev/null | tail -1)"
case "$KIND" in
  prose) Q="Write a long reflective essay about the sea, memory and growing older. Essay number" ;;
  count) Q="Count from 1 to 400, one number after the other separated by commas, no other text. Run" ;;
  code) Q="Write a complete, well-commented Python module implementing an LRU cache, a trie with prefix search and a binary heap, each as a class with docstrings and type hints, followed by unit tests. Variant number" ;;
  *) Q="Write a JSON array of 40 objects with fields id, name, city, age for fictional people. Batch number" ;;
esac
id=$(( $(cat cache/lt/request 2>/dev/null || echo 0) + 1 ))
echo "$id" > cache/lt/request; sleep 1.5
t0=$(date +%s.%N)
for i in $(seq 1 "$N"); do
  curl -s "http://127.0.0.1:$PORT/v1/chat/completions" -H "Content-Type: application/json" \
    -H "Authorization: Bearer $API_KEY" -o "/tmp/lt_load.$i.json" \
    -d "{\"model\":\"dsv41-flash\",\"temperature\":$TEMP,\"max_tokens\":$TOKENS,\"ignore_eos\":true,\"chat_template_kwargs\":{\"thinking\":false},\"messages\":[{\"role\":\"user\",\"content\":\"$Q $i.\"}]}" &
done
wait
t1=$(date +%s.%N)
id2=$(( id + 1 )); echo "$id2" > cache/lt/request; sleep 2.5
toks=$(python3 -c "
import json,sys
print(sum(json.load(open(f'/tmp/lt_load.{i}.json'))['usage']['completion_tokens'] for i in range(1,$N+1)))")
[ "$TEMP" = 0 ] || KIND="$KIND at temperature $TEMP"
python3 -c "print(f'== $N x $TOKENS $KIND: {$toks} tokens in {$t1-$t0:.2f} s = {$toks/($t1-$t0):.1f} tok/s aggregate')"
cp bench/lt_summary.py cache/lt_summary.py
ls cache/lt/rank0."$id2".npz > /dev/null 2>&1 || exit 0     # server without the timer: throughput only
docker exec -w /cache "${CONTAINER:-dsv41-8card}" /opt/venv/bin/python /cache/lt_summary.py lt "$id2" --brief
