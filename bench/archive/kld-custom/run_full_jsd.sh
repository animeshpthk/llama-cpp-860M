#!/usr/bin/env bash
# Full-vocabulary JSD: the audit's decisive test.
#
#  1. floor   -- stock, ub 128 vs 512. If JSD ~1e-6 the old 4.88/0.24 were
#                truncation artifacts; if >=1e-2, re-batching really changes the
#                model and no numeric gate is trustworthy here.
#  2. control -- keeper vs final at q8 (patch is q4-only): must be exactly 0.
#  3. patch   -- sparse vs stock, teacher-forced, deep positions.
set -u
ROOT=/var/home/fine/llama-swap/bench/direct
cd "$ROOT"
K=$ROOT/src/llama-keeper/build-keeper/bin/llama-server
F=$ROOT/src/llama-final/build-final/bin/llama-server
S=$ROOT/src/llama-sparse/build-sparse/bin/llama-server
G=$ROOT/src/llama-13085/build-stock/bin/llama-server

echo "=== full JSD start $(date -Is) ==="
while pgrep -f 'run_ub_[a]ttrib' >/dev/null 2>&1; do sleep 20; done
pkill -f 'llama-server.*--port 18080' >/dev/null 2>&1 || true
sleep 3

echo; echo "--- 1. floor: stock ub128 vs ub512 $(date -Is)"
timeout 900 python3 kld_full.py --bin-a "$G" --bin-b "$G" --ub-a 128 --ub-b 512 \
  --chars 20000 --positions 512,1024,2048 --tag floor-ub128-512 2>&1 | tail -12

pkill -f 'llama-server.*--port 18080' >/dev/null 2>&1 || true
sleep 3
echo; echo "--- 2. control: keeper vs final (q8) $(date -Is)"
timeout 900 python3 kld_full.py --bin-a "$K" --bin-b "$F" \
  --chars 20000 --positions 1024 --tag ctl-keeper-final 2>&1 | tail -10

pkill -f 'llama-server.*--port 18080' >/dev/null 2>&1 || true
sleep 3
echo; echo "--- 3. sparse vs stock, deep $(date -Is)"
timeout 1200 python3 kld_full.py --bin-a "$S" --bin-b "$G" \
  --chars 72000 --positions 4096,8192,16384 --tag sparse-vs-stock 2>&1 | tail -12

echo "=== full JSD done $(date -Is) ==="