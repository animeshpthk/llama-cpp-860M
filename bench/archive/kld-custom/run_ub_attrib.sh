#!/usr/bin/env bash
# Separate the three hypotheses for the ub sensitivity:
#   1. metric is broken
#   2. the patches are responsible
#   3. mainline/batching genuinely changes outputs
#
# Test A: STOCK binary, ub 128 vs 512. No patches at all. If this breaks, the
#         metric or batching itself is the story (1 or 3).
# Test B: KEEPER binary, sparse DISABLED, ub 128 vs 512. If A is clean and B is
#         dirty, the sparse path is the ub-sensitive part (2, our patch).
#         If both are clean, the earlier 0.321 came from sparse being active.
set -u
ROOT=/var/home/fine/llama-swap/bench/direct
cd "$ROOT"
K=$ROOT/src/llama-keeper/build-keeper/bin/llama-server
G=$ROOT/src/llama-13085/build-stock/bin/llama-server

cleanup() { pkill -f 'llama-server.*--port 18080' >/dev/null 2>&1 || true; sleep 3; }

run() {
  local tag=$1 ba=$2 bb=$3
  cleanup
  echo "=== $tag $(date -Is)"
  timeout 600 python3 kld_corpus.py --bin-a "$ba" --bin-b "$bb" \
    --a-ubatch 128 --b-ubatch 512 \
    --a-ctk q8_0 --a-ctv q8_0 --b-ctk q8_0 --b-ctv q8_0 \
    --depth 16384 --ctx 65536 --gen 8 --seed 20261209 --tag "$tag" \
    > "results/js-$tag.log" 2>&1
  echo "[$tag] rc=$?"
  grep -E 'positions=|JS mean|legacy-KLD' "results/js-$tag.log"
  cleanup
}

echo "=== ub attribution start $(date -Is) ==="
run ub-stock-128-512 "$G" "$G"
export GGML_VK_FA_SPARSE_PREFILL_DISABLE=1
run ub-keeper-nosparse-128-512 "$K" "$K"
unset GGML_VK_FA_SPARSE_PREFILL_DISABLE
echo "=== ub attribution done $(date -Is) ==="