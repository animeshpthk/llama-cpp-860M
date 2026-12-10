#!/usr/bin/env bash
# Quality gate on real text, sampled from the large corpus.
#
# Policy:
#   gate-*    patched binary vs MASTER binary, identical KV -> must be KLD 0
#   control-* master vs master, same binary                 -> must be KLD 0
#   info-*    q4_0 vs q8_0 on the same binary               -> known trade, reported only
#
# The corpus is never used for training, so it is always held out. Each
# comparison draws one random slice (recorded seed) shared by both arms.
set -u
ROOT=/var/home/fine/llama-swap/bench/direct
LOG=$ROOT/results/kld-corpus.log
SUMMARY=$ROOT/results/kld-corpus-summary.txt
CORPUS=$ROOT/results/corpus-large.txt
SEED_FILE=$ROOT/results/quality-seed.txt
cd "$ROOT"
exec >>"$LOG" 2>&1

echo
echo "=== kld corpus start $(date -Is) ==="
while pgrep -f '[p]refill_ab.py --label' >/dev/null 2>&1 || \
      pgrep -f '[l]lama-server.*--port 18080' >/dev/null 2>&1; do
  sleep 10
done

KEEPER=$ROOT/src/llama-keeper/build-keeper/bin/llama-server
Q4FAST=$ROOT/src/llama-q4fast/build-q4fast/bin/llama-server
MASTER=$ROOT/src/llama-13085/build-stock/bin/llama-server
if [ -x "$KEEPER" ]; then PATCHED=$KEEPER
elif [ -x "$Q4FAST" ]; then PATCHED=$Q4FAST
else echo "no patched binary"; exit 1; fi
[ -x "$MASTER" ] || { echo "no master binary"; exit 1; }
[ -s "$CORPUS" ] || { echo "corpus missing"; exit 1; }

SEED=${QUALITY_SEED:-$(date +%s)}
echo "patched=$PATCHED"
echo "master =$MASTER"
echo "corpus=$CORPUS seed=$SEED"
echo "seed=$SEED corpus=$CORPUS" >"$SEED_FILE"

cleanup_gpu() {
  pkill -f '[l]lama-server.*--port 18080' >/dev/null 2>&1 || true
  sleep 3
}
run() {
  local tag=$1; shift
  echo; echo "### $tag $(date -Is)"
  cleanup_gpu
  python3 kld_corpus.py --tag "$tag" --corpus "$CORPUS" --gen 96 --n-probs 20 "$@" 2>&1 | tee -a "$SUMMARY"
  cleanup_gpu
}

# Harness control: identical binary, two independent server runs, same slice.
run control-stock-4k --bin-a "$MASTER" --bin-b "$MASTER" \
  --a-ctk q8_0 --a-ctv q8_0 --b-ctk q8_0 --b-ctv q8_0 \
  --depth 4096 --ctx 32768 --seed $((SEED + 1))

# THE gate: patched vs master, same KV, at depth.
run gate-q8-16k --bin-a "$PATCHED" --bin-b "$MASTER" \
  --a-ctk q8_0 --a-ctv q8_0 --b-ctk q8_0 --b-ctv q8_0 \
  --depth 16384 --ctx 65536 --seed $((SEED + 2))
run gate-q8-64k --bin-a "$PATCHED" --bin-b "$MASTER" \
  --a-ctk q8_0 --a-ctv q8_0 --b-ctk q8_0 --b-ctv q8_0 \
  --depth 65536 --ctx 131072 --seed $((SEED + 3))
run gate-q4-16k --bin-a "$PATCHED" --bin-b "$MASTER" \
  --a-ctk q4_0 --a-ctv q4_0 --b-ctk q4_0 --b-ctv q4_0 \
  --depth 16384 --ctx 65536 --seed $((SEED + 4))

# Known quant trade, reported for the record.
run info-q4-vs-q8-16k --bin-a "$PATCHED" --bin-b "$PATCHED" \
  --a-ctk q8_0 --a-ctv q8_0 --b-ctk q4_0 --b-ctv q4_0 \
  --depth 16384 --ctx 65536 --seed $((SEED + 5))
run info-q4-vs-q8-64k --bin-a "$PATCHED" --bin-b "$PATCHED" \
  --a-ctk q8_0 --a-ctv q8_0 --b-ctk q4_0 --b-ctv q4_0 \
  --depth 65536 --ctx 131072 --seed $((SEED + 6))

echo; echo "### quality gate $(date -Is)"
python3 quality_gate.py 2>&1 | tee -a "$SUMMARY" || echo "QUALITY GATE FAILED"

echo "=== kld corpus done $(date -Is) ==="
