#!/usr/bin/env bash
# Controls for the 0.000000 master-vs-full KLD claim.
#
#   control-same : same binary twice, same ub      -> must be exactly 0 (determinism)
#   noise-ub     : same binary, ub 128 vs ub 512   -> the re-batching floor
#   kvq4         : same binary, q8 vs q4_0 KV      -> known-different control
#   verify-full  : master vs full, 200 fresh positions -> does 0.0 hold off-sample?
#
# 64 positions each (except verify-full at 200), top-8k probs, chars 72000.
set -u
ROOT=/var/home/fine/llama-swap/bench/direct
BASE=$ROOT/src/llama-base-new/build-base/bin/llama-server
FULL=$ROOT/src/llama-keeper-new/build-keeper/bin/llama-server
cd "$ROOT"

cleanup() { pkill -f 'llama-server.*--port 18080' >/dev/null 2>&1 || true; sleep 3; }

run() {
  local tag=$1; shift
  echo; echo "### $tag $(date -Is)"
  cleanup
  timeout 1800 python3 kld_full.py "$@" --chars 72000 \
    --n-probs 8192 --save-topk 8192 --tag "$tag" 2>&1 | tail -6
  cleanup
}

echo
echo "=== controls start $(date -Is) ==="

run control-same --bin-a "$BASE" --bin-b "$BASE" --npos 64
run noise-ub     --bin-a "$BASE" --bin-b "$BASE" --ub-a 128 --ub-b 512 --npos 64
run kvq4         --bin-a "$BASE" --bin-b "$BASE" --a-kv q8_0 --b-kv q4_0 --npos 64
run verify-full  --bin-a "$FULL" --bin-b "$BASE" --npos 200

echo; echo "=== controls done $(date -Is) ==="
