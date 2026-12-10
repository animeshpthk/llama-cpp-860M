#!/usr/bin/env bash
# Cheap agentic smoke test: tool call -> file write -> shell -> DONE.
# Catches gross breakage of tool calling, not subtle quality drift.
set -u
ROOT=/var/home/fine/llama-swap/bench/direct
LOG=$ROOT/results/agentic.log
SUMMARY=$ROOT/results/agentic-summary.txt
cd "$ROOT"
exec >>"$LOG" 2>&1

echo
echo "=== agentic toy start $(date -Is) ==="
while pgrep -f '[p]refill_ab.py --label' >/dev/null 2>&1 || \
      pgrep -f '[l]lama-server.*--port 18080' >/dev/null 2>&1; do
  sleep 10
done

BIN=$ROOT/src/llama-keeper/build-keeper/bin/llama-server
[ -x "$BIN" ] || BIN=$ROOT/src/llama-q4fast/build-q4fast/bin/llama-server
[ -x "$BIN" ] || { echo "no binary"; exit 1; }
echo "bin: $BIN"

cleanup_gpu() {
  pkill -f '[l]lama-server.*--port 18080' >/dev/null 2>&1 || true
  sleep 3
}

for kv in q8_0 q4_0; do
  echo; echo "### agentic $kv $(date -Is)"
  cleanup_gpu
  python3 agentic_toy.py --bin "$BIN" --ctk "$kv" --ctv "$kv" --label "agentic-$kv" \
    2>&1 | tee -a "$SUMMARY"
  cleanup_gpu
done

{
  echo
  echo "=== result ==="
  python3 - <<'PY'
import collections, json
rows = []
for line in open("/var/home/fine/llama-swap/bench/direct/results/agentic.jsonl"):
    r = json.loads(line)
    if str(r.get("label", "")).startswith("agentic-"):
        rows.append(r)
by = collections.defaultdict(dict)
tasks = []
for r in rows:
    by[r["kv"]][r["task"]] = r["ok"]
    if r["task"] not in tasks:
        tasks.append(r["task"])
kvs = sorted(by)
print(f"{'task':18s}" + "".join(f"{k:10s}" for k in kvs))
for t in tasks:
    print(f"{t:18s}" + "".join(f"{'PASS' if by[k].get(t) else 'FAIL':10s}" for k in kvs))
for k in kvs:
    v = by[k]
    print(f"{k}: {sum(v.values())}/{len(v)}")
PY
} | tee -a "$SUMMARY"

echo "=== agentic toy done $(date -Is) ==="
