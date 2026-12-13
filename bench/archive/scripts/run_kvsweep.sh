#!/usr/bin/env bash
# Mixed KV check: q8_0 K + q4_0 V. With #30738 both sides are quantized, so the
# pair takes the dequant+transpose fast path; K keeps full fidelity, V halves.
set -u
ROOT=/var/home/fine/llama-swap/bench/direct
LOG=$ROOT/results/kvsweep.log
SUMMARY=$ROOT/results/kvsweep-summary.txt
cd "$ROOT"
exec >>"$LOG" 2>&1

BIN=""
echo
echo "=== kvsweep start $(date -Is) ==="
for cand in keeper q4fast final2 final; do
  p=$ROOT/src/llama-$cand/build-$cand/bin/llama-server
  if [ -x "$p" ]; then BIN=$p; break; fi
done
[ -n "$BIN" ] || { echo "no binary"; exit 1; }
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

bench kvsweep-q8k-q4v-64k --ctx 245760 --ckpt 8 --cache-ram 512 --no-warmup \
  --depth 65536 --cold 67000 --reps 2 --cold-reps 1 --ctk q8_0 --ctv q4_0

{
  echo "=== kvsweep summary $(date -Is) ==="
  echo "bin: $BIN"
  python3 analyze.py --base keeper-q4-256k-64k \
    | grep -E 'kvsweep|keeper|final' || true
} >"$SUMMARY" 2>&1

echo "=== kvsweep done $(date -Is) ==="
