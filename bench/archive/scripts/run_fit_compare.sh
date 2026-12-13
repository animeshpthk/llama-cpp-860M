#!/usr/bin/env bash
# Fit-managed baseline vs explicit -ot configs at the same contexts.
set -u
cd /var/home/fine/llama-swap/bench/direct
mkdir -p results/logs
LOG=results/fit_compare.log
exec >>"$LOG" 2>&1

echo
echo "=== start $(date -Is) profile=$(cat /sys/firmware/acpi/platform_profile) tuned=$(tuned-adm active 2>/dev/null) ==="

run() {
  echo
  echo "### $(date -Is) $*"
  python3 prefill_ab.py "$@" || echo "ARM FAILED: $*"
}

# Fit-managed: no -c, no -ngl, no -ot. 1024 MiB margin -> 178,688 ctx.
run --label fit-1024-64k --depth 65536 --cold 67000 --reps 3 --cold-reps 1 \
    --fit-auto --fit-target 1024 --cache-ram 512 --no-warmup

# Same context, explicit -ot, all layers.
run --label base-178k-64k --depth 65536 --cold 67000 --reps 3 --cold-reps 1 \
    --ctx 178688 --ckpt 8 --cache-ram 512 --no-warmup

# Fit-managed: 2048 MiB margin -> 111,360 ctx.
run --label fit-2048-64k --depth 65536 --cold 67000 --reps 3 --cold-reps 1 \
    --fit-auto --fit-target 2048 --cache-ram 512 --no-warmup

# Same context, explicit -ot.
run --label base-111k-64k --depth 65536 --cold 67000 --reps 3 --cold-reps 1 \
    --ctx 111360 --ckpt 8 --cache-ram 512 --no-warmup

# Current manual profile reference.
run --label base-131k-64k --depth 65536 --cold 67000 --reps 3 --cold-reps 1 \
    --ctx 131072 --ckpt 8 --cache-ram 512 --no-warmup

echo
echo "=== done $(date -Is) ==="
