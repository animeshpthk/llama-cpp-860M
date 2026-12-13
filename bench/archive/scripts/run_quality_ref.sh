#!/usr/bin/env bash
# Directional quality: paired perplexity + KLD to the f16 reference.
#
# Cheap by design: one random 400 KB slice of the large corpus, 20 chunks of
# 4096, three KV types. No task benchmarks, no long-context suites.
set -u
ROOT=/var/home/fine/llama-swap/bench/direct
PPL_BIN=$ROOT/src/llama-keeper/build-keeper/bin/llama-perplexity
[ -x "$PPL_BIN" ] || PPL_BIN=$ROOT/src/llama-13085/build-stock/bin/llama-perplexity
LOG=$ROOT/results/quality-ref.log
CHUNKS=$ROOT/results/ppl-chunks.jsonl
SAMPLES=$ROOT/results/ppl-sample.txt
SUMMARY=$ROOT/results/quality-ref-summary.txt
CORPUS=$ROOT/results/corpus-large.txt
SEED_FILE=$ROOT/results/quality-seed.txt
cd "$ROOT"
exec >>"$LOG" 2>&1

MODEL=/var/home/fine/gitclones/llama.cpp/models/Qwen4-35B-A3B-IQ4_XS.gguf
PLE=/var/home/fine/gitclones/llama.cpp/models/Qwen4-35B-A3B-engram-Q8_0.gguf

echo
echo "=== quality ref start $(date -Is) ==="
echo "ppl bin: $PPL_BIN"
rm -f "$CHUNKS"

SEED=${QUALITY_SEED:-$(date +%s)}
echo "seed=$SEED" | tee "$SEED_FILE"
python3 sample_corpus.py --corpus "$CORPUS" --chars 400000 --seed "$SEED" --out "$SAMPLES" \
  2>&1 | tee -a "$SUMMARY"

cleanup_gpu() {
  pkill -f '[l]lama-server.*--port 18080' >/dev/null 2>&1 || true
  sleep 3
}

WIKI=$ROOT/results/corpus-wikitext.txt
CHUNKS_WIKI=$ROOT/results/ppl-chunks-wiki.jsonl

perplexity() {
  local kv=$1 file=$2 out=$3 tag=$4
  local log=$ROOT/results/ppl-$tag.log
  echo; echo "### perplexity $tag kv=$kv file=$(basename "$file") $(date -Is)"
  cleanup_gpu
  # --chunks 4 = 16384 tokens: the known-good ceiling. 8 chunks (32K)
  # is where llama-perplexity dies, and 20 chunks OOMs the box.
  "$PPL_BIN" -m "$MODEL" --ple "$PLE" -f "$file" \
    -c 4096 --chunks 4 -fa on -ngl 999 -t 7 \
    -ctk "$kv" -ctv "$kv" -lm mmap -lzm on -ot per_layer_token_embd=CPU \
    >"$log" 2>&1
  local rc=$?
  echo "rc=$rc  $(grep -o 'Final estimate: PPL = .*' "$log" | tail -1)"
  python3 - "$kv" "$log" "$out" <<'PY'
import json, re, sys
kv, log, out = sys.argv[1], sys.argv[2], sys.argv[3]
text = open(log, errors="replace").read()
vals = re.findall(r"\[(\d+)\](\d+\.\d+),", text)
with open(out, "a") as f:
    for idx, ppl in vals:
        f.write(json.dumps({"kv": kv, "chunk": int(idx), "ppl": float(ppl)}) + "\n")
print(f"{kv}: parsed {len(vals)} chunk PPLs")
PY
  cleanup_gpu
}

# Mixed corpus (prose + code): sensitive to backend damage.
perplexity f16  "$SAMPLES" "$CHUNKS"      ppl-mixed-f16
perplexity q8_0 "$SAMPLES" "$CHUNKS"      ppl-mixed-q8
perplexity q4_0 "$SAMPLES" "$CHUNKS"      ppl-mixed-q4

# WikiText-only: the number comparable to published PPL work.
rm -f "$CHUNKS_WIKI"
perplexity q8_0 "$WIKI" "$CHUNKS_WIKI"    ppl-wiki-q8
perplexity q4_0 "$WIKI" "$CHUNKS_WIKI"    ppl-wiki-q4

echo; echo "### paired stats (mixed corpus) $(date -Is)"
python3 ppl_pairs.py --src "$CHUNKS" --out "$ROOT/results/ppl-pairs.txt" 2>&1 | tee -a "$SUMMARY"

echo; echo "### paired stats (wikitext only) $(date -Is)"
python3 ppl_pairs.py --src "$CHUNKS_WIKI" --out "$ROOT/results/ppl-pairs-wiki.txt" 2>&1 | tee -a "$SUMMARY"

echo; echo "### KLD to f16 reference (upstream) $(date -Is)"
if [ -x "$PPL_BIN" ]; then
  for kv in q8_0 q4_0; do
    echo "--- f16 (base) vs $kv (test), upstream KLD"
    cleanup_gpu
    bash "$ROOT/kld_upstream.sh" --base "$PPL_BIN" --test "$PPL_BIN" \
      --ctk-base f16 --ctv-base f16 --ctk-test "$kv" --ctv-test "$kv" \
      --tag "ref-$kv" --ctx 512 --chunks 4 --force 2>&1 | tee -a "$SUMMARY"
    cleanup_gpu
  done
else
  echo "no llama-perplexity; skipping KLD reference"
fi

echo "=== quality ref done $(date -Is) ==="
