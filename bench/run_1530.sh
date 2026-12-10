#!/usr/bin/env bash
# HISTORICAL (2026-12-09). The live queue is bench-night / run_night.sh;
# see HANDOFF.md. This chain is kept for reference only.
# 15:30 orchestrator. Runs the remaining stages in priority order, each
# detached-safe and waiting for the GPU to be free between arms.
set -u
ROOT=/var/home/fine/llama-swap/bench/direct
LOG=$ROOT/results/run1530.log
cd "$ROOT"
exec >>"$LOG" 2>&1

echo
echo "=== 1530 orchestrator start $(date -Is) profile=$(cat /sys/firmware/acpi/platform_profile 2>/dev/null) ==="
if [ ! -f "$ROOT/results/hip-prep.DONE" ]; then
  echo "NOTE: 14:30 HIP prebuild marker missing; HIP stage will build inline."
fi

stage() {
  local name=$1 script=$2
  echo
  echo "=== stage $name start $(date -Is) ==="
  bash "$ROOT/$script"
  echo "=== stage $name done $(date -Is) rc=$? ==="
}

stage vulkan-extra   run_vulkan_extra.sh
stage sparse-vs-q4   run_sparse_q4.sh
stage fit-extra      run_fit_extra.sh
stage decode-extra   run_decode_extra.sh
# stage wave32-exp2 archived 2026-12-10 (run_wave32.sh)
# KLD stage archived 2026-12-10; use kld_upstream.sh
stage quality-ref    run_quality_ref.sh
stage agentic-toy    run_agentic.sh
# quality-tasks (NIAH/code/tool probes) intentionally not in the chain:
# PPL + KLD only. Run run_quality_tasks.sh by hand if a specific bug needs it.
# kvsweep (q8_0 K + q4_0 V) left out to keep the chain bounded; run by hand.
# stage kvsweep        run_kvsweep.sh
stage hip            run_hip.sh
# hiptune (ub sweep) intentionally left out of the 15:30 chain to keep it bounded;
# run ./run_hiptune.sh by hand if the HIP numbers look close to Vulkan.

echo "=== 1530 orchestrator done $(date -Is) ==="
