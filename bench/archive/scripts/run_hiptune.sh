#!/usr/bin/env bash
# Runtime knob sweep on the HIP binary, after the ROCm baseline.
# Cheap tier of "tuning gfx1152": no rebuilds, just flags. Validated at 64K after.
set -u
ROOT=/var/home/fine/llama-swap/bench/direct
LOG=$ROOT/results/hiptune.log
SUMMARY=$ROOT/results/hiptune-summary.txt
cd "$ROOT"
exec >>"$LOG" 2>&1

echo
echo "=== hiptune start $(date -Is) ==="
while pgrep -f '[r]un_hip.sh' >/dev/null 2>&1; do sleep 30; done
while pgrep -f '[p]refill_ab.py --label' >/dev/null 2>&1 || \
      pgrep -f '[l]lama-server.*--port 18080' >/dev/null 2>&1; do
  sleep 10
done

BIN=$ROOT/src/llama-master/build-hip/bin/llama-server
if [ ! -x "$BIN" ]; then echo "no HIP binary"; exit 1; fi
echo "bin: $BIN"

cleanup_gpu() {
  pkill -f '[l]lama-server.*--port 18080' >/dev/null 2>&1 || true
  sleep 3
}
bench() {
  local label=$1; shift
  echo; echo "### bench $label $(date -Is)"
  cleanup_gpu
  LLAMA_SERVER_BIN="$BIN" python3 prefill_ab.py --label "$label" "$@" \
    || echo "ARM FAIL: $label"
  cleanup_gpu
}

# Shallow depth: knob effects transfer, and 5 arms cost ~15 min instead of an hour.
COMMON=(--ctx 65536 --ckpt 8 --cache-ram 512 --no-warmup
        --depth 8192 --cold 0 --reps 1 --cold-reps 0 --ctk q8_0 --ctv q8_0)

bench tune-ub512 --ubatch 512 "${COMMON[@]}"
bench tune-ub256 --ubatch 256 "${COMMON[@]}"
bench tune-ub1024 --ubatch 1024 "${COMMON[@]}"
bench tune-ub2048 --ubatch 2048 "${COMMON[@]}"

{
  echo "=== hiptune summary $(date -Is) ==="
  python3 analyze.py --base rocm-q8-64k 2>/dev/null | grep -E 'tune-|rocm-q8-64k' || true
  echo
  echo "== raw =="
  python3 - <<'PY'
import json
rows = [json.loads(l) for l in open("/var/home/fine/llama-swap/bench/direct/results/runs.jsonl")]
for r in rows:
    if str(r.get("label", "")).startswith("tune-"):
        print(f"{r['label']:14s} ub={r.get('ubatch'):5d} pp={r.get('pp', 0):7.1f} temp={r.get('temp_c', '?')}")
PY
} >"$SUMMARY" 2>&1

echo "=== hiptune done $(date -Is) ==="
