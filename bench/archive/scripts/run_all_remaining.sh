#!/usr/bin/env bash
# Scheduled at 15:30: wait for any current benchmark, then run the remaining suite.
set -u
cd /var/home/fine/llama-swap/bench/direct
LOG=results/auto_1530.log
exec >>"$LOG" 2>&1

echo
echo "=== auto runner start $(date -Is) profile=$(cat /sys/firmware/acpi/platform_profile) tuned=$(tuned-adm active 2>/dev/null) ==="

# Wait for the in-flight power arm / any private server to finish.
while pgrep -f '[p]refill_ab.py --label' >/dev/null 2>&1 || \
      pgrep -f '[l]lama-server.*--port 18080' >/dev/null 2>&1; do
  sleep 10
done

# Wait for GTT to drain.
gtt=999999999999
for _ in $(seq 1 120); do
  gtt=$(awk '{print $1}' /sys/class/drm/card0/device/mem_info_gtt_used 2>/dev/null || echo 0)
  if [ "${gtt:-0}" -lt 2147483648 ]; then
    break
  fi
  sleep 5
done
echo "=== GPU free $(date -Is) gtt_bytes=$gtt ==="

if [ "${gtt:-0}" -ge 2147483648 ]; then
  echo "=== refusing to start: GTT still occupied ==="
  exit 1
fi

# Fit baseline first, then KV / I-O / PPL / KLD.
./run_fit_compare.sh
./run_kvgen.sh   # was run_kv.sh, archived 2026-12-10

echo "=== auto runner done $(date -Is) ==="
