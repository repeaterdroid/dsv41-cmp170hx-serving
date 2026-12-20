#!/bin/bash
# specstat.sh N TOKENS KIND: one lt_load run with the server draft counters around it: rounds,
# mean drafts per round, accepted per round, and the accepted count per draft position / rounds.
cd "$(dirname "$0")/.."
KEY="$(sed -n "s/^API_KEY=//p" .env | tail -1)"
snap() { curl -s -H "Authorization: Bearer $KEY" "http://127.0.0.1:${PORT:-8001}/metrics" | grep -E "^vllm:spec_decode_num_(drafts|draft_tokens|accepted_tokens|accepted_tokens_per_pos)_total"; }
a=$(snap); out=$(bench/lt_load.sh "$@" 2>&1 | sed -n 1p); b=$(snap)
python3 - "$out" <<PY
import sys, re
def parse(t):
    d = {}
    for line in t.strip().splitlines():
        m = re.match(r"vllm:spec_decode_num_(\w+)_total\{([^}]*)\} ([0-9.e+]+)", line)
        if not m: continue
        pos = re.search(r"position=\"(\d+)\"", m[2])
        d[m[1] + (("_" + pos[1]) if pos else "")] = float(m[3])
    return d
a = parse("""$a"""); b = parse("""$b""")
d = {k: b[k] - a.get(k, 0) for k in b}
r = d["drafts"] or 1
pos = [d.get(f"accepted_tokens_per_pos_{i}", 0) / r for i in range(7)]
print(sys.argv[1].replace("== ", ""), "| rounds %d, drafts/round %.2f, accepted/round %.2f, accepted by position / rounds: %s" % (r, d["draft_tokens"] / r, d["accepted_tokens"] / r, " ".join("%.2f" % p for p in pos)))
PY
