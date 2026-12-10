#!/usr/bin/env bash
# KLD scale test with a bounded metric, after the legacy number proved to track
# truncation noise (ub 128 vs 512 gave KLD 5.6 while sparse-vs-stock gave 0.67).
#
#   1. ub 128 vs 512  -- pure re-batching on one binary: the floor
#   2. ub 512 vs 512  -- determinism: must be exactly 0
#   3. sparse vs stock at 16K -- the patch question, against that floor
set -u
ROOT=/var/home/fine/llama-swap/bench/direct
cd "$ROOT"
K=$ROOT/src/llama-keeper/build-keeper/bin/llama-server
S=$ROOT/src/llama-sparse/build-sparse/bin/llama-server
G=$ROOT/src/llama-13085/build-stock/bin/llama-server

cleanup() { pkill -f 'llama-server.*--port 18080' >/dev/null 2>&1 || true; sleep 3; }

run() {
  local tag=$1 ba=$2 bb=$3 ua=$4 ub=$5
  cleanup
  echo "=== $tag $(date -Is)"
  timeout 600 python3 kld_corpus.py --bin-a "$ba" --bin-b "$bb" \
    --a-ubatch "$ua" --b-ubatch "$ub" \
    --a-ctk q8_0 --a-ctv q8_0 --b-ctk q8_0 --b-ctv q8_0 \
    --depth 16384 --ctx 65536 --gen 8 --seed 20261209 --tag "$tag" \
    > "results/js-$tag.log" 2>&1
  echo "[$tag] rc=$?"
  grep -E 'positions=|JS mean|legacy-KLD' "results/js-$tag.log"
  cleanup
}

echo "=== js floor start $(date -Is) ==="
run floor-ub128-512 "$K" "$K" 128 512
run floor-ub512-512 "$K" "$K" 512 512
run sparse-vs-stock "$S" "$G" 512 512
echo "=== js floor done $(date -Is) ==="