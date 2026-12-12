#!/usr/bin/env bash
# KV quant / long context / I/O comparison. Run after the fit comparison.
set -u
cd /var/home/fine/llama-swap/bench/direct
mkdir -p results/logs
LOG=results/kv_compare.log
exec >>"$LOG" 2>&1

echo
echo "=== start $(date -Is) profile=$(cat /sys/firmware/acpi/platform_profile) tuned=$(tuned-adm active 2>/dev/null) ==="

run() {
  echo
  echo "### $(date -Is) $*"
  python3 prefill_ab.py "$@" || echo "ARM FAILED: $*"
}

# 1) How much context does q4 KV buy under fit?
for t in 512 1024 2048; do
  run --label "fit-q4-probe-$t" --fit-auto --fit-target "$t" --fit-ctx 4096 \
      --ctk q4_0 --ctv q4_0 --probe-only --no-warmup
done
# Mixed K/V probes at the two useful margins.
for t in 512 1024; do
  run --label "fit-q4k-q8v-probe-$t" --fit-auto --fit-target "$t" --fit-ctx 4096 \
      --ctk q4_0 --ctv q8_0 --probe-only --no-warmup
  run --label "fit-q8k-q4v-probe-$t" --fit-auto --fit-target "$t" --fit-ctx 4096 \
      --ctk q8_0 --ctv q4_0 --probe-only --no-warmup
done

# 2) Same ctx, q8 vs q4: speed, GTT, and per-request NVMe reads.
run --label q8-131k-64k --ctx 131072 --ckpt 8 --cache-ram 512 --no-warmup \
    --ctk q8_0 --ctv q8_0 --depth 65536 --cold 67000 --reps 3 --cold-reps 1
run --label q4-131k-64k --ctx 131072 --ckpt 8 --cache-ram 512 --no-warmup \
    --ctk q4_0 --ctv q4_0 --depth 65536 --cold 67000 --reps 3 --cold-reps 1

# 3) Does -ot (PLE on CPU) change I/O or speed at the same ctx?
run --label io-no-ot-131k --ctx 131072 --ckpt 8 --cache-ram 512 --no-warmup \
    --no-ot --depth 65536 --cold 67000 --reps 2 --cold-reps 1

# 3b) Clean cold-cache I/O A/B: evict the PLE page cache before the cold run.
run --label io-cold-ot --ctx 131072 --ckpt 8 --cache-ram 512 --no-warmup \
    --evict-ple --cal-chars 4096 --depth 0 --reps 0 --cold 67000 --cold-reps 1
run --label io-cold-no-ot --ctx 131072 --ckpt 8 --cache-ram 512 --no-warmup \
    --evict-ple --cal-chars 4096 --depth 0 --reps 0 --cold 67000 --cold-reps 1 \
    --no-ot

# 4) Does memory priority reduce NVMe reads or only I/O burden?
run --label io-memprio-131k --ctx 131072 --ckpt 8 --cache-ram 512 --no-warmup \
    --env GGML_VK_ENABLE_MEMORY_PRIORITY=1 \
    --depth 65536 --cold 67000 --reps 2 --cold-reps 1

# 5) Fit-managed q4 at the 1024 MiB margin (probe above tells the ctx).
run --label fit-q4-1024-64k --fit-auto --fit-target 1024 --ctk q4_0 --ctv q4_0 \
    --cache-ram 512 --no-warmup --depth 65536 --cold 67000 --reps 3 --cold-reps 1

# 6) PPL at 4K, q8 vs q4 (degradation).
PPL=/home/linuxbrew/.linuxbrew/opt/llama.cpp/bin/llama-perplexity
MODEL=/var/home/fine/gitclones/llama.cpp/models/Qwen4-35B-A3B-IQ4_XS.gguf
PLE=/var/home/fine/gitclones/llama.cpp/models/Qwen4-35B-A3B-engram-Q8_0.gguf
if [ ! -s corpus.txt ]; then
  find /var/home/fine/notes /var/home/fine/writings /var/home/fine/llama-swap/bench \
    -type f \( -name '*.md' -o -name '*.txt' \) -size -500k 2>/dev/null \
    | head -40 | xargs cat 2>/dev/null | head -c 200000 > corpus.txt
fi
echo "### corpus bytes: $(wc -c < corpus.txt)"
for pair in "q8_0 q8_0" "q4_0 q4_0" "q4_0 q8_0" "q8_0 q4_0"; do
  set -- $pair
  ct=$1
  cv=$2
  echo "### PPL k=$ct v=$cv $(date -Is)"
  "$PPL" -m "$MODEL" --ple "$PLE" -lzm on -ot per_layer_token_embd=CPU \
    -fa on -ngl 999 -t 7 -tb 7 -c 4096 -b 2048 -ub 512 \
    -ctk "$ct" -ctv "$cv" -f corpus.txt --chunks 4 2>&1 \
    | tee "results/ppl-${ct}-${cv}.log" | grep -E 'Final estimate|PPL =' || true
done

# 7) Generated-token degradation at depth (16K first, cheap).
python3 kv_kld.py --depth 16384 --ctx 65536 --gen 64 2>&1 \
  | tee results/kld-16k.log | tail -20 || true

echo
echo "=== done $(date -Is) ==="
