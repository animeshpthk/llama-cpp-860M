#!/usr/bin/env bash
# Order per user: keeper-min comparison first (prefill + decode), then fit.
set -u
ROOT=/var/home/fine/llama-swap/bench/direct; cd "$ROOT"
echo "=== tail start $(date -Is) ==="
bash "$ROOT/run_qminab.sh"
pkill -f 'llama-server.*--port 18080' >/dev/null 2>&1 || true; sleep 3
bash "$ROOT/run_fit_fix.sh"
echo "=== tail done $(date -Is) ==="
