#!/usr/bin/env bash
# Re-run only the compact-table KLD (p99.9 over 1000 positions).
#
# The 04:54 attempt saved arm A but the B arm was OOM-killed (the two 32k-prob
# dicts plus the 20 GB model exceed the host). This runs both arms at top-8k,
# logs stderr instead of hiding it, and recomputes from the saved dists.
set -u
ROOT=/var/home/fine/llama-swap/bench/direct
BASE=$ROOT/src/llama-base-new/build-base/bin/llama-server
FULL=$ROOT/src/llama-keeper-new/build-keeper/bin/llama-server
cd "$ROOT"

cleanup() { pkill -f 'llama-server.*--port 18080' >/dev/null 2>&1 || true; sleep 3; }

echo
echo "=== kld-table start $(date -Is) ==="
cleanup
timeout 3600 python3 kld_full.py --bin-a "$FULL" --bin-b "$BASE" \
  --npos 1000 --chars 72000 --n-probs 8192 --save-topk 8192 --tag table \
  >results/kld-table.log 2>&1
rc=$?
cleanup
if [ "$rc" -ne 0 ]; then
  echo "KLD FAILED rc=$rc"
  tail -20 results/kld-table.log
  exit "$rc"
fi
echo "--- recompute from saved dists ---"
python3 kld_recompute.py results/dist/table-A.json.gz results/dist/table-B.json.gz \
  | tee -a results/compact-table.txt
echo "=== kld-table done $(date -Is) ==="
