#!/usr/bin/env bash
# Resume after the 18:31 OOM kill, then run the night's queue.
#
# At 18:30:42 the chain entered quality-ref and llama-perplexity touched the
# 20.5 GB model mmap while a browser held 6.3 GB; the kernel OOM-killed the whole
# tmux scope (17.8 GB peak), taking run_1530.sh, the post-chain queue and the
# first PPL arm with it. Nothing was corrupted -- the stages that ran had already
# written their summaries; quality-ref died on its first arm.
#
# This restarts from quality-ref and then runs the queue in priority order.
# A memory guard logs MemAvailable before each stage: the PPL arms are the ones
# that spike, and a second OOM would take the whole run with it.
set -u
ROOT=/var/home/fine/llama-swap/bench/direct
LOG=$ROOT/results/resume.log
cd "$ROOT"
exec >>"$LOG" 2>&1

# Keep the slice the dead run already drew, so nothing has to be re-sampled.
export QUALITY_SEED=${QUALITY_SEED:-1796821242}

echo
echo "=== resume start $(date -Is) seed=$QUALITY_SEED ==="
while pgrep -f '[p]refill_ab.py --label' >/dev/null 2>&1 || \
      pgrep -f '[l]lama-server.*--port 18080' >/dev/null 2>&1 || \
      pgrep -f '[l]lama-perplexity' >/dev/null 2>&1; do
  sleep 15
done

mem_guard() {
  local avail
  avail=$(awk '/^MemAvailable:/{print int($2/1024)}' /proc/meminfo)
  local i=0
  while [ "$avail" -lt 5000 ] && [ "$i" -lt 20 ]; do
    echo "[mem] only ${avail} MiB available, waiting 30s (OOM risk)"
    sleep 30
    avail=$(awk '/^MemAvailable:/{print int($2/1024)}' /proc/meminfo)
    i=$((i+1))
  done
  echo "[mem] ${avail} MiB available before stage"
}

stage() {
  local name=$1 script=$2
  echo
  echo "=== rstage $name start $(date -Is) ==="
  mem_guard
  bash "$ROOT/$script"
  echo "=== rstage $name done $(date -Is) rc=$? ==="
}

# --- remaining chain stage ---------------------------------------------------
# quality-ref (paired PPL) is dropped: llama-perplexity dies past ~32K tokens and
# OOMs during load here, taking the whole session with it (twice tonight).
stage agentic-toy run_agentic.sh

# --- queue, highest value first --------------------------------------------
# KLD/noise stages archived 2026-12-10; use kld_upstream.sh
# (noise floor now measured by kld_upstream.sh --floor)
stage fit         run_fit_fix.sh
stage keeper-min-q4 run_qminab.sh

echo
echo "=== resume done $(date -Is) ==="