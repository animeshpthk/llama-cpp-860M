#!/usr/bin/env bash
# Host-side wrapper: wait for the Vulkan queue, then build+bench HIP in steambox.
set -u
ROOT=/var/home/fine/llama-swap/bench/direct
LOG=$ROOT/results/hip.log
cd "$ROOT"
exec >>"$LOG" 2>&1

echo
echo "=== hip wrapper start $(date -Is) ==="

# PARKED 2026-12-09: the fork is Vulkan-only (prefill, memory, decode), so HIP
# is out of the routine chain. It costs 45-55 min of GPU and serves none of the
# current aims. Run it by hand when the question is live:
#   HIP_FORCE=1 ./run_hip.sh
if [ "${HIP_FORCE:-0}" != "1" ]; then
  echo "hip: parked, skipping (HIP_FORCE=1 to run)"
  echo "=== hip wrapper done $(date -Is) (skipped) ==="
  exit 0
fi

while pgrep -f '[r]un_kvsweep.sh' >/dev/null 2>&1; do sleep 30; done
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

chmod +x "$ROOT/run_hip_inner.sh" 2>/dev/null || true
timeout 7200 distrobox enter steambox -- bash -lc \
  "cd $ROOT && ./run_hip_inner.sh"
echo "=== hip wrapper done $(date -Is) rc=$? ==="
