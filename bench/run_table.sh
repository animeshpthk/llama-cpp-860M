#!/usr/bin/env bash
# The compact table: master vs our patched build, prefill / decode / upstream KLD.
# Set TABLE_TAG to keep sessions apart, e.g. TABLE_TAG=f7.
set -u
ROOT=/var/home/fine/llama-swap/bench/direct
PREFIX=${TABLE_TAG:-table}
BASE=${BASE_BIN:-$ROOT/src/llama-base-new/build-base/bin/llama-server}
FULL=${FULL_BIN:-$ROOT/src/llama-keeper-new/build-keeper/bin/llama-server}
BASE_PPL=$(dirname "$BASE")/llama-perplexity
FULL_PPL=$(dirname "$FULL")/llama-perplexity
cd "$ROOT"

cleanup() { pkill -f 'llama-server.*--port 18080' >/dev/null 2>&1 || true; sleep 3; }

pf() {
  local label=$1 bin=$2 depth=$3 ctx=$4
  echo; echo "### $label $(date -Is)"
  cleanup
  LLAMA_SERVER_BIN="$bin" python3 prefill_ab.py --label "$label" \
    --ctx "$ctx" --ckpt 8 --cache-ram 512 --no-warmup \
    --depth "$depth" --reps 2 --cold-reps 0 --ctk q8_0 --ctv q8_0 \
    || echo "ARM FAIL: $label"
  cleanup
}

dec() {
  local label=$1 bin=$2
  echo; echo "### $label $(date -Is)"
  cleanup
  python3 decode_bench.py --label "$label" --bin "$bin" \
    --ctx 131072 --depth 65536 --gen 128 --ctk q8_0 --ctv q8_0 \
    || echo "ARM FAIL: $label"
  cleanup
}

echo "=== table start $(date -Is) ==="
for pair in "master $BASE" "full $FULL"; do
  set -- $pair
  pf "$PREFIX-$1-64k"  "$2" 65536  131072
  pf "$PREFIX-$1-128k" "$2" 131072 178688
  dec "$PREFIX-dec-$1" "$2"
done

echo; echo "### upstream KLD (c 512, 4 chunks) $(date -Is)"
cleanup
bash "$ROOT/kld_upstream.sh" --base "$BASE_PPL" --test "$FULL_PPL" --tag "$PREFIX" \
  --ctx 512 --chunks 4 --force || echo "KLD FAILED"
cleanup

{
  echo
  echo "=== compact table $(date -Is) ==="
  python3 - <<'PY'
import json, os, statistics as st
prefix = os.environ.get("TABLE_TAG", "table")
rows = [json.loads(l) for l in open("/var/home/fine/llama-swap/bench/direct/results/runs.jsonl")]
pf = [r for r in rows if str(r.get("label","")).startswith(prefix+"-") and r.get("kind","").startswith("append")]
dec = [json.loads(l) for l in open("/var/home/fine/llama-swap/bench/direct/results/decode.jsonl")]
dec = [r for r in dec if str(r.get("label","")).startswith(prefix+"-dec-")]
for depth in (65536, 131072):
    m = [r["pp"] for r in pf if "master" in r["label"] and r["depth"] == depth]
    f = [r["pp"] for r in pf if "-full-" in r["label"] and r["depth"] == depth]
    if m and f:
        print(f"prefill {depth:6d}: master {st.median(m):6.1f}  full {st.median(f):6.1f}  "
              f"{100*(st.median(f)/st.median(m)-1):+.1f}%")
for r in dec:
    print(f"decode 65536 : {r['label']:18s} tg={r.get('tg') or 0:.2f}")
md = [r for r in dec if "master" in r["label"]]; fd = [r for r in dec if "full" in r["label"]]
if md and fd:
    a = md[0].get("tg") or 0; b = fd[0].get("tg") or 0
    if a: print(f"decode delta: {100*(b/a-1):+.1f}%")
PY
  echo
  tail -8 "$ROOT/results/kld-$PREFIX-summary.txt" 2>/dev/null
} | tee -a "$ROOT/results/compact-table.txt"

echo "=== table done $(date -Is) ==="