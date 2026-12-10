#!/usr/bin/env bash
# Performance-mode prefill matrix. Run from the direct/ directory.
set -u
cd /var/home/fine/llama-swap/bench/direct
mkdir -p results/logs
LOG=results/matrix-P.log
exec >>"$LOG" 2>&1

echo
echo "=== start $(date -Is) profile=$(cat /sys/firmware/acpi/platform_profile) tuned=$(tuned-adm active 2>/dev/null) ==="

run() {
  echo
  echo "### $(date -Is) $*"
  python3 prefill_ab.py "$@" || echo "ARM FAILED: $*"
}

# Main reference: 64K depth + cold 67K.
run --label base-P --depth 65536 --cold 67000 --reps 3 --cold-reps 1

# Env knobs at 64K depth only (no cold arm, to save time).
run --label streamk-P --depth 65536 --cold 0 --reps 3 \
    --env GGML_VK_FORCE_STREAM_K=1
run --label memprio-P --depth 65536 --cold 0 --reps 3 \
    --env GGML_VK_ENABLE_MEMORY_PRIORITY=1

# Checkpoint cost on the cold 67K prompt.
run --label ckpt0-P --depth 65536 --cold 67000 --reps 3 --cold-reps 1 --ckpt 0

# Fit arm: no -ot, --fit on, PLE kept lazy, smaller ctx first.
run --label base-P32 --depth 32768 --cold 0 --reps 2
run --label fit-P32 --depth 32768 --cold 32768 --reps 2 --cold-reps 1 \
    --fit --no-ot --ctx 65536 --cache-ram 0 --ckpt 0 --no-warmup

# Profiling run: which ops dominate the 64K depth prefill.
run --label perflog-P --depth 65536 --cold 0 --reps 2 \
    --env GGML_VK_PERF_LOGGER=1

echo
echo "=== done $(date -Is) ==="
