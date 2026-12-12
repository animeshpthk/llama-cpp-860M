#!/usr/bin/env bash
# Balanced A/B: 64K and 128K q8/q8, compared with the performance-mode runs.
set -u
cd /var/home/fine/llama-swap/bench/direct
LOG=results/balanced.log
exec >>"$LOG" 2>&1

echo
echo "=== balanced start $(date -Is) profile=$(cat /sys/firmware/acpi/platform_profile) tuned=$(tuned-adm active 2>/dev/null) ==="

wait_gpu() {
  while pgrep -f '[p]refill_ab.py --label' >/dev/null 2>&1 || \
        pgrep -f '[l]lama-server.*--port 18080' >/dev/null 2>&1; do
    sleep 10
  done
  for _ in $(seq 1 120); do
    gtt=$(awk '{print $1}' /sys/class/drm/card0/device/mem_info_gtt_used 2>/dev/null || echo 0)
    if [ "${gtt:-0}" -lt 2147483648 ]; then break; fi
    sleep 5
  done
}

run() {
  wait_gpu
  echo
  echo "### $(date -Is) $*"
  python3 prefill_ab.py "$@" || echo "ARM FAILED: $*"
}

run --label power-B-64k --ctx 131072 --ckpt 8 --cache-ram 512 --no-warmup \
    --depth 65536 --cold 67000 --reps 2 --cold-reps 1 --ctk q8_0 --ctv q8_0

run --label q8-178k-128k-B --ctx 178688 --ckpt 8 --cache-ram 512 --no-warmup \
    --depth 131072 --cold 131072 --reps 2 --cold-reps 1 --ctk q8_0 --ctv q8_0

python3 analyze.py --base base-131k-64k 2>&1 | tee results/balanced-summary.txt || true
echo
echo "=== balanced done $(date -Is) ==="
