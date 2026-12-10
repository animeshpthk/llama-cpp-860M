#!/usr/bin/env bash
# #33836 sparse prefill with q4_0 KV, at the q4 fit context (~343K).
set -u
cd /var/home/fine/llama-swap/bench/direct
LOG=results/patch_q4.log
exec >>"$LOG" 2>&1

STOCK=/var/home/fine/llama-swap/bench/direct/src/llama-13085/build-stock/bin/llama-server
SPARSE=/var/home/fine/llama-swap/bench/direct/src/llama-sparse/build-sparse/bin/llama-server

echo
echo "=== q4 patch run start $(date -Is) profile=$(cat /sys/firmware/acpi/platform_profile) tuned=$(tuned-adm active 2>/dev/null) ==="

# Wait for the q8 A/B to finish.
while pgrep -f '[r]un_patch_ab.sh' >/dev/null 2>&1; do sleep 20; done
while pgrep -f '[p]refill_ab.py --label' >/dev/null 2>&1 || \
      pgrep -f '[l]lama-server.*--port 18080' >/dev/null 2>&1; do
  sleep 10
done
for _ in $(seq 1 120); do
  gtt=$(awk '{print $1}' /sys/class/drm/card0/device/mem_info_gtt_used 2>/dev/null || echo 0)
  if [ "${gtt:-0}" -lt 2147483648 ]; then break; fi
  sleep 5
done
echo "=== GPU free $(date -Is) gtt=$gtt ==="

run() {
  local label=$1 bin=$2
  shift 2
  echo
  echo "### $(date -Is) $label bin=$bin"
  LLAMA_SERVER_BIN="$bin" python3 prefill_ab.py --label "$label" "$@" \
    || echo "ARM FAILED: $label"
}

run patch-stock-q4-64k  "$STOCK"  --ctx 343552 --ckpt 8 --cache-ram 512 --no-warmup \
    --depth 65536 --cold 67000 --reps 3 --cold-reps 1 --ctk q4_0 --ctv q4_0
run patch-sparse-q4-64k "$SPARSE" --ctx 343552 --ckpt 8 --cache-ram 512 --no-warmup \
    --depth 65536 --cold 67000 --reps 3 --cold-reps 1 --ctk q4_0 --ctv q4_0

run patch-stock-q4-128k  "$STOCK"  --ctx 343552 --ckpt 8 --cache-ram 512 --no-warmup \
    --depth 131072 --cold 131072 --reps 2 --cold-reps 1 --ctk q4_0 --ctv q4_0
run patch-sparse-q4-128k "$SPARSE" --ctx 343552 --ckpt 8 --cache-ram 512 --no-warmup \
    --depth 131072 --cold 131072 --reps 2 --cold-reps 1 --ctk q4_0 --ctv q4_0

python3 analyze.py --base patch-stock-q4-64k 2>&1 | tee results/patch-q4-summary.txt || true
echo
echo "=== q4 patch run done $(date -Is) ==="
