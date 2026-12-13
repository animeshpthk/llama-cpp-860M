#!/usr/bin/env bash
# Upstream KLD instead of the custom harness.
#
# llama-perplexity --kl-divergence compares a model against a saved logit file,
# full vocab, and prints mean/median/99.9/max plus PPL ratio and top-p agreement.
# This is the metric llama.cpp's quant PRs use.
#
#   base.kld        logits from the base build, ub 512
#   control          base vs its own logits          -> must be ~0
#   full-vs-base     the 7-patch build vs base       -> the gate
#   base-ub128.kld   base logits with ub 128
#   floor            base ub 512 vs base ub 128      -> re-batching floor
set -u
ROOT=/var/home/fine/llama-swap/bench/direct
BASE=$ROOT/src/llama-base-new/build-base/bin/llama-perplexity
FULL=$ROOT/src/llama-keeper-new/build-keeper/bin/llama-perplexity
MODEL=/var/home/fine/gitclones/llama.cpp/models/Qwen4-35B-A3B-IQ4_XS.gguf
PLE=/var/home/fine/gitclones/llama.cpp/models/Qwen4-35B-A3B-engram-Q8_0.gguf
CORPUS=$ROOT/results/ppl-sample.txt
cd "$ROOT"
exec >>"$ROOT/results/kld-upstream.log" 2>&1

COMMON=(-m "$MODEL" --ple "$PLE" -f "$CORPUS" -c 512 --chunks 4 \
        -fa on -ngl 999 -t 7 -lm mmap -lzm on -ot per_layer_token_embd=CPU)

echo
echo "=== upstream KLD start $(date -Is) ==="
rm -f results/base.kld results/base-ub128.kld

echo; echo "--- 1. save base logits (ub 512) $(date -Is)"
timeout 1800 "$BASE" "${COMMON[@]}" --save-all-logits results/base.kld \
  | grep -E 'saving all logits|Final estimate|error' | tail -3

echo; echo "--- 2. control: base vs base.kld $(date -Is)"
timeout 1800 "$BASE" "${COMMON[@]}" --kl-divergence --kl-divergence-base results/base.kld \
  | grep -E 'Mean +KLD|Median +KLD|Maximum KLD|99\.9% +KLD|Mean PPL|Same top p'

echo; echo "--- 3. full vs base.kld $(date -Is)"
timeout 1800 "$FULL" "${COMMON[@]}" --kl-divergence --kl-divergence-base results/base.kld \
  | grep -E 'Mean +KLD|Median +KLD|Maximum KLD|99\.9% +KLD|Mean PPL|Same top p'

echo; echo "--- 4. save base logits (ub 128) $(date -Is)"
timeout 1800 "$BASE" "${COMMON[@]}" -ub 128 --save-all-logits results/base-ub128.kld \
  | grep -E 'saving all logits|Final estimate|error' | tail -3

echo; echo "--- 5. floor: base ub 512 vs ub 128 $(date -Is)"
timeout 1800 "$BASE" "${COMMON[@]}" --kl-divergence --kl-divergence-base results/base-ub128.kld \
  | grep -E 'Mean +KLD|Median +KLD|Maximum KLD|99\.9% +KLD|Mean PPL|Same top p'

echo; echo "=== upstream KLD done $(date -Is) ==="
