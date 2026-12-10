#!/usr/bin/env bash
# Standard-scale measurement: KLD mean/median/p95 plus JSD, over 32 teacher-forced
# positions. JSD gates, KLD is the number people can compare against.
set -u
ROOT=/var/home/fine/llama-swap/bench/direct; cd "$ROOT"
K=$ROOT/src/llama-keeper/build-keeper/bin/llama-server
S=$ROOT/src/llama-sparse/build-sparse/bin/llama-server
G=$ROOT/src/llama-13085/build-stock/bin/llama-server
pkill -f 'llama-server.*--port 18080' >/dev/null 2>&1 || true; sleep 3
echo "=== 1. ub floor: stock 128 vs 512 $(date -Is)"
timeout 1800 python3 kld_full.py --bin-a "$G" --bin-b "$G" --ub-a 128 --ub-b 512 \
  --npos 32 --chars 72000 --tag stdfloor 2>&1 | tail -12
pkill -f 'llama-server.*--port 18080' >/dev/null 2>&1 || true; sleep 3
echo "=== 2. sparse vs stock $(date -Is)"
timeout 1800 python3 kld_full.py --bin-a "$S" --bin-b "$G" \
  --npos 32 --chars 72000 --tag stdsparse 2>&1 | tail -12
echo "=== done $(date -Is) ==="
