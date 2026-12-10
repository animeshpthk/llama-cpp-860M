#!/usr/bin/env bash
# Night queue: serialized, deadline-aware. Everything after the sparse PR data.
#
# The GPU window ends at 06:30. Each stage is skipped (not started) if we are
# already past 06:20, so nothing gets cut off mid-arm and leaves the machine hot.
set -u
ROOT=/var/home/fine/llama-swap/bench/direct
cd "$ROOT"
LOG=$ROOT/results/night.log
exec >>"$LOG" 2>&1

deadline=0620
past_deadline() { [ "$(date +%H%M)" \> "$deadline" ]; }

stage() {
  local name=$1 script=$2
  if past_deadline; then
    echo "=== SKIP $name (past $deadline) $(date -Is) ==="
    return 0
  fi
  echo
  echo "=== night stage $name start $(date -Is) ==="
  bash "$ROOT/$script"
  echo "=== night stage $name done $(date -Is) rc=$? ==="
}

echo
echo "=== night queue start $(date -Is) ==="
pkill -f 'llama-server.*--port 18080' >/dev/null 2>&1 || true; sleep 5

stage sparse-pr   run_sparse_pr.sh
stage niah        run_niah.sh
stage kvgen       run_kvgen.sh
stage attribution run_attrib.sh
stage table       run_table.sh

pkill -f 'llama-server.*--port 18080' >/dev/null 2>&1 || true
echo "=== night queue done $(date -Is) ==="