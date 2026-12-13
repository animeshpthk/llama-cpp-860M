#!/usr/bin/env bash
# Task-level quality: retrieval, code, multilingual, tool-call, arithmetic.
# PPL can miss KV damage that shows up as failed retrieval, so this runs the
# same probes for q8_0 and q4_0 on the keeper binary.
set -u
ROOT=/var/home/fine/llama-swap/bench/direct
LOG=$ROOT/results/quality-tasks.log
SUMMARY=$ROOT/results/quality-tasks-summary.txt
cd "$ROOT"
exec >>"$LOG" 2>&1

echo
echo "=== quality tasks start $(date -Is) ==="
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
  echo; echo "### tasks $kv $(date -Is)"
  cleanup_gpu
  python3 quality_tasks.py --label "tasks-$kv" --bin "$BIN" \
    --ctk "$kv" --ctv "$kv" --ctx 131072 --scale lite 2>&1 | tee -a "$SUMMARY"
  cleanup_gpu
done

echo; echo "### comparison"
python3 - <<'PY' | tee -a "$SUMMARY"
import json, pathlib
root = pathlib.Path("/var/home/fine/llama-swap/bench/direct/results")
arms = {}
for p in sorted(root.glob("quality-tasks-tasks-*.jsonl")):
    for line in p.read_text().splitlines():
        r = json.loads(line)
        arms.setdefault(r["kv"], {})[r["task"]] = r["ok"]
keys = sorted(set().union(*[set(v) for v in arms.values()])) if arms else []
print(f"{'task':18s}" + "".join(f"{k:10s}" for k in arms))
for t in keys:
    line = f"{t:18s}" + "".join(f"{'PASS' if v.get(t) else 'FAIL':10s}" for v in arms.values())
    print(line)
for kv, v in arms.items():
    print(f"{kv}: {sum(v.values())}/{len(v)}")
PY

echo "=== quality tasks done $(date -Is) ==="
