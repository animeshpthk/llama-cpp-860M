#!/usr/bin/env bash
# After the follow-up: q8/q8 at 128K depth, to separate depth cost from q4K cost.
set -u
cd /var/home/fine/llama-swap/bench/direct
LOG=results/extra.log
exec >>"$LOG" 2>&1

echo
echo "=== extra start $(date -Is) ==="
while pgrep -f '[r]un_followup.sh' >/dev/null 2>&1; do sleep 15; done
while pgrep -f '[p]refill_ab.py --label' >/dev/null 2>&1 || \
      pgrep -f '[l]lama-server.*--port 18080' >/dev/null 2>&1; do
  sleep 10
done
for _ in $(seq 1 120); do
  gtt=$(awk '{print $1}' /sys/class/drm/card0/device/mem_info_gtt_used 2>/dev/null || echo 0)
  if [ "${gtt:-0}" -lt 2147483648 ]; then break; fi
  sleep 5
done
echo "### GPU free $(date -Is) gtt=$gtt"

python3 prefill_ab.py --label q8-178k-128k --ctx 178688 --ckpt 8 \
  --cache-ram 512 --no-warmup --depth 131072 --cold 131072 \
  --reps 2 --cold-reps 1 --ctk q8_0 --ctv q8_0 \
  || echo "ARM FAILED: q8-178k-128k"

python3 analyze.py --base base-131k-64k 2>&1 | tee results/extra-summary.txt || true
echo "=== extra done $(date -Is) ==="
