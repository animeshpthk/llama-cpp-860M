#!/usr/bin/env bash
# Single 4-chunk PPL probe (16,384 tokens), deliberately isolated.
#
# Two failures tonight, both in llama-perplexity: the load/first-chunk OOM that
# killed the whole session twice, and the known crash past ~32K tokens. This
# runs exactly the historical known-good shape (4 chunks, as used on Dec 8) in
# its own transient unit, so an OOM takes the unit and not the session.
set -u
ROOT=/var/home/fine/llama-swap/bench/direct
PPL=$ROOT/src/llama-keeper/build-keeper/bin/llama-perplexity
MODEL=/var/home/fine/gitclones/llama.cpp/models/Qwen4-35B-A3B-IQ4_XS.gguf
PLE=/var/home/fine/gitclones/llama.cpp/models/Qwen4-35B-A3B-engram-Q8_0.gguf
LOG=$ROOT/results/ppl-probe.log
cd "$ROOT"

echo "=== ppl probe start $(date -Is) ==="
awk '/^MemAvailable/{printf "avail before: %.1f GiB\n",$2/1048576}' /proc/meminfo

timeout 900 "$PPL" -m "$MODEL" --ple "$PLE" -f "$ROOT/results/ppl-sample.txt" \
  -c 4096 --chunks 4 -fa on -ngl 999 -t 7 \
  -ctk q8_0 -ctv q8_0 -lm mmap -lzm on \
  -ot per_layer_token_embd=CPU >"$LOG" 2>&1
rc=$?
echo "rc=$rc" >>"$LOG"
echo "=== ppl probe done $(date -Is) rc=$rc ==="
grep -E 'Final estimate|perplexity: calculating' "$LOG" | tail -3
awk '/^MemAvailable/{printf "avail after: %.1f GiB\n",$2/1048576}' /proc/meminfo