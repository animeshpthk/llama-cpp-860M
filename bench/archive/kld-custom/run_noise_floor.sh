#!/usr/bin/env bash
# Calibrate the KLD noise floor by changing only -ub.
# PPL is skipped: llama-perplexity is not runnable on this box (crashes
# past ~32K tokens / OOMs during load with the 20 GB engram PLE).
# Re-add it with --kld-only removed only if that is ever fixed upstream.
# Not a benchmark: it answers "how big is a delta when nothing changed?".
set -u
ROOT=/var/home/fine/llama-swap/bench/direct
LOG=$ROOT/results/noise-floor.log
SUMMARY=$ROOT/results/noise-floor.txt
cd "$ROOT"
exec >>"$LOG" 2>&1

echo
echo "=== noise floor run start $(date -Is) ==="
while pgrep -f '[p]refill_ab.py --label' >/dev/null 2>&1 || \
      pgrep -f '[l]lama-server.*--port 18080' >/dev/null 2>&1; do
  sleep 15
done

BIN=$ROOT/src/llama-keeper/build-keeper/bin/llama-perplexity
[ -x "$BIN" ] || BIN=$ROOT/src/llama-13085/build-stock/bin/llama-perplexity
[ -x "$BIN" ] || { echo "no perplexity binary"; exit 1; }
echo "bin: $BIN"

cleanup_gpu() {
  pkill -f '[l]lama-server.*--port 18080' >/dev/null 2>&1 || true
  sleep 3
}

cleanup_gpu
python3 noise_floor.py --bin "$BIN" --ctk q8_0 --ctv q8_0 \
  --ubs 128,512,1024 --kld-depth 16384 --kld-ctx 65536 --kld-only 2>&1 | tee -a "$SUMMARY"
cleanup_gpu

echo "=== noise floor run done $(date -Is) ==="
