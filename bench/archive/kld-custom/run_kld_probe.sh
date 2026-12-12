#!/usr/bin/env bash
# Gate the queue on one comparison that must produce a non-degenerate KLD.
#
# History: the harness printed KLD 0 for everything because (a) the parser wanted
# "top_probs" while the server sent "top_logprobs", and (b) after fixing that it
# asked for post_sampling_probs with top_k=1, so the sampler returned a single
# candidate at prob 1.0 -- again making every distribution identical.
#
# Now: pre-sampling logits, no top_k clamp. This runs ONE 16K comparison and
# refuses to start the queue unless the probability vectors are real.
set -u
ROOT=/var/home/fine/llama-swap/bench/direct
cd "$ROOT"
OUT=$ROOT/results/probe-kld.log
KEEPER=$ROOT/src/llama-keeper/build-keeper/bin/llama-server
MASTER=$ROOT/src/llama-13085/build-stock/bin/llama-server

echo "=== kld gate probe start $(date -Is) ==="
python3 kld_corpus.py --bin-a "$KEEPER" --bin-b "$MASTER" \
  --a-ctk q8_0 --a-ctv q8_0 --b-ctk q8_0 --b-ctv q8_0 \
  --depth 16384 --ctx 65536 --seed 20261209 --tag gate-probe >"$OUT" 2>&1
rc=$?
LINE=$(grep -m1 'approx KLD mean=' "$OUT" || true)
HDR=$(grep -m1 'positions=' "$OUT" || true)
echo "probe rc=$rc"
echo "probe header: $HDR"
echo "probe kld:    $LINE"

if [ "$rc" -ne 0 ]; then
  echo "probe FAILED (rc=$rc) -- not starting the queue"
  exit 1
fi
if [ -z "$LINE" ]; then
  echo "no KLD line: the comparison bailed at position 0 -- not starting the queue"
  exit 2
fi
if echo "$LINE" | grep -q 'mean=0\.000000'; then
  echo "KLD is exactly 0 -- distributions are likely still degenerate (1.0/1.0)"
  echo "not starting the queue"
  exit 3
fi
echo "probe OK: real distributions. starting the queue."
exec "$ROOT/run_resume2.sh"