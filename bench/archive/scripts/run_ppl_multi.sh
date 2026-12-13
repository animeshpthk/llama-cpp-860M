#!/usr/bin/env bash
# Run the many-short-runs paired PPL, but only if the 4-chunk probe survived.
set -u
ROOT=/var/home/fine/llama-swap/bench/direct
cd "$ROOT"

if ! grep -q 'Final estimate' results/ppl-probe.log 2>/dev/null; then
  echo "ppl-probe did not produce a PPL -- skipping the multi-slice run"
  exit 0
fi

KEEPER=$ROOT/src/llama-keeper/build-keeper/bin/llama-perplexity
STOCK=$ROOT/src/llama-13085/build-stock/bin/llama-perplexity
[ -x "$KEEPER" ] || { echo "keeper perplexity missing"; exit 1; }
[ -x "$STOCK" ] || { echo "stock perplexity missing"; exit 1; }

echo "=== ppl multi start $(date -Is) ==="
python3 ppl_multi.py --bin-a "$KEEPER" --bin-b "$STOCK" \
  --slices 6 --chunks 4 --ctx 4096 --kv q8_0 2>&1 | tee -a results/ppl-multi.log
echo "=== ppl multi done $(date -Is) ==="