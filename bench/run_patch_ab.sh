#!/usr/bin/env bash
# Stock vs #33836 sparse-prefill at 64K and 128K, same commit/config.
set -u
cd /var/home/fine/llama-swap/bench/direct
LOG=results/patch_ab.log
exec >>"$LOG" 2>&1

STOCK=/var/home/fine/llama-swap/bench/direct/src/llama-13085/build-stock/bin/llama-server
SPARSE=/var/home/fine/llama-swap/bench/direct/src/llama-sparse/build-sparse/bin/llama-server

echo
echo "=== patch A/B start $(date -Is) profile=$(cat /sys/firmware/acpi/platform_profile) tuned=$(tuned-adm active 2>/dev/null) ==="

run() {
  local label=$1 bin=$2
  shift 2
  echo
  echo "### $(date -Is) $label bin=$bin"
  LLAMA_SERVER_BIN="$bin" python3 prefill_ab.py --label "$label" "$@" \
    || echo "ARM FAILED: $label"
}

run patch-stock-64k  "$STOCK"  --ctx 131072 --ckpt 8 --cache-ram 512 --no-warmup \
    --depth 65536 --cold 67000 --reps 3 --cold-reps 1 --ctk q8_0 --ctv q8_0
run patch-sparse-64k "$SPARSE" --ctx 131072 --ckpt 8 --cache-ram 512 --no-warmup \
    --depth 65536 --cold 67000 --reps 3 --cold-reps 1 --ctk q8_0 --ctv q8_0

run patch-stock-128k  "$STOCK"  --ctx 178688 --ckpt 8 --cache-ram 512 --no-warmup \
    --depth 131072 --cold 131072 --reps 2 --cold-reps 1 --ctk q8_0 --ctv q8_0
run patch-sparse-128k "$SPARSE" --ctx 178688 --ckpt 8 --cache-ram 512 --no-warmup \
    --depth 131072 --cold 131072 --reps 2 --cold-reps 1 --ctk q8_0 --ctv q8_0

python3 analyze.py --base patch-stock-64k 2>&1 | tee results/patch-summary.txt || true
echo
echo "=== patch A/B done $(date -Is) ==="
