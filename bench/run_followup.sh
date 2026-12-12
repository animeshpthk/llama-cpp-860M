#!/usr/bin/env bash
# Runs after run_all_remaining.sh. Remaining tests, chosen for TTFT value.
set -u
cd /var/home/fine/llama-swap/bench/direct
LOG=results/followup.log
exec >>"$LOG" 2>&1

echo
echo "=== followup start $(date -Is) profile=$(cat /sys/firmware/acpi/platform_profile) tuned=$(tuned-adm active 2>/dev/null) ==="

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

# 1) Balanced A/B if we can switch without a password; always restore.
if sudo -n true 2>/dev/null; then
  trap 'sudo -n tuned-adm profile throughput-performance >/dev/null 2>&1 || true' EXIT
  echo "### switching to balanced $(date -Is)"
  sudo -n tuned-adm profile balanced
  run --label power-B-64k --ctx 131072 --ckpt 8 --cache-ram 512 --no-warmup \
      --depth 65536 --cold 67000 --reps 2 --cold-reps 1
  echo "### restoring throughput-performance $(date -Is)"
  sudo -n tuned-adm profile throughput-performance
else
  echo "### no passwordless sudo; skipping balanced A/B"
fi

# 2) Mixed K/V: q4 K + q8 V and q8 K + q4 V, same shape as q8/q4.
run --label q4k-q8v-131k-64k --ctx 131072 --ckpt 8 --cache-ram 512 --no-warmup \
    --ctk q4_0 --ctv q8_0 --depth 65536 --cold 67000 --reps 3 --cold-reps 1
run --label q8k-q4v-131k-64k --ctx 131072 --ckpt 8 --cache-ram 512 --no-warmup \
    --ctk q8_0 --ctv q4_0 --depth 65536 --cold 67000 --reps 3 --cold-reps 1

# 3) UB 256 vs 512 at 64K depth, same ctx.
run --label ub256-131k-64k --ctx 131072 --ckpt 8 --cache-ram 512 --no-warmup \
    --ubatch 256 --depth 65536 --cold 0 --reps 3
run --label ub512-131k-64k --ctx 131072 --ckpt 8 --cache-ram 512 --no-warmup \
    --ubatch 512 --depth 65536 --cold 0 --reps 3

# 4) Stream-K on the same shape.
run --label streamk-131k-64k --ctx 131072 --ckpt 8 --cache-ram 512 --no-warmup \
    --env GGML_VK_FORCE_STREAM_K=1 --depth 65536 --cold 0 --reps 3

# 5) Where the 64K prefill time actually goes.
run --label perflog-131k-64k --ctx 131072 --ckpt 8 --cache-ram 512 --no-warmup \
    --env GGML_VK_PERF_LOGGER=1 --depth 65536 --cold 0 --reps 2

# 6) Long context with the mixed K/V candidate (q4 K, q8 V), fit-managed.
run --label fit-q4k-q8v-1024-128k --fit-auto --fit-target 1024 \
    --ctk q4_0 --ctv q8_0 --cache-ram 512 --no-warmup \
    --depth 131072 --cold 131072 --reps 2 --cold-reps 1

# 6) Summary.
wait_gpu
python3 analyze.py --base base-131k-64k 2>&1 | tee results/followup-summary.txt || true

echo
echo "=== followup done $(date -Is) ==="
