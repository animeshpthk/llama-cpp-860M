#!/usr/bin/env bash
# Does sparse prefill still help once q4_0 KV takes the #30738 dequant path?
#
# The sparse prefill gate requires k_type_eff == F16. Without #30738, q4_0 KV
# leaves k_type_eff = q4_0, so sparse prefill could never fire (our pre-patch
# measurement of "0% for q4" was structural, not a speed result).
#
# The gate is getenv-based, so this is a runtime A/B on the same binary:
#   default        -> sparse prefill active
#   SPARSE_PREFILL_DISABLE=1 -> sparse prefill off
set -u
ROOT=/var/home/fine/llama-swap/bench/direct
LOG=$ROOT/results/sparse-q4.log
SUMMARY=$ROOT/results/sparse-q4-summary.txt
cd "$ROOT"
exec >>"$LOG" 2>&1

echo
echo "=== sparse vs q4 start $(date -Is) ==="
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
bench() {
  local label=$1; shift
  echo; echo "### $label $(date -Is) sparse_prefill=${GGML_VK_FA_SPARSE_PREFILL_DISABLE:+off}"
  cleanup_gpu
  LLAMA_SERVER_BIN="$BIN" python3 prefill_ab.py --label "$label" "$@" \
    || echo "ARM FAIL: $label"
  cleanup_gpu
}

# Sparse OFF on the patched binary: this is the missing control.
export GGML_VK_FA_SPARSE_PREFILL_DISABLE=1
bench nosparse-q4-256k-64k --ctx 262144 --ckpt 8 --cache-ram 512 --no-warmup \
  --depth 65536 --cold 67000 --reps 3 --cold-reps 1 --ctk q4_0 --ctv q4_0
bench nosparse-q8-131k-64k --ctx 131072 --ckpt 8 --cache-ram 512 --no-warmup \
  --depth 65536 --cold 67000 --reps 2 --cold-reps 1 --ctk q8_0 --ctv q8_0
unset GGML_VK_FA_SPARSE_PREFILL_DISABLE

{
  echo "=== sparse vs q4 summary $(date -Is) ==="
  echo "bin: $BIN"
  echo
  echo "-- with sparse (from the earlier q4fast/keeper runs) --"
  grep -E 'q4fast-q4-256k-64k|keeper-q4-256k-64k|q4fast-q8-131k-64k|keeper-64k' \
    "$ROOT/results/runs.jsonl" 2>/dev/null | tail -20 || true
  echo
  echo "-- sparse disabled --"
  python3 - <<'PY'
import json
for line in open("/var/home/fine/llama-swap/bench/direct/results/runs.jsonl"):
    r = json.loads(line)
    if str(r.get("label", "")).startswith("nosparse-"):
        print(f"{r['label']:24s} {r.get('kind'):12s} pp={r.get('pp', 0):7.1f} "
              f"ctx={r.get('ctx')} ctk={r.get('ctk')}")
PY
} >"$SUMMARY" 2>&1

echo "=== sparse vs q4 done $(date -Is) ==="
