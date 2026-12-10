#!/usr/bin/env bash
# Validate the rebase: is keeper-new still correct, and did 62 upstream commits
# change the numbers?
set -u
ROOT=/var/home/fine/llama-swap/bench/direct
SRC=$ROOT/src
BASE=$SRC/llama-base-new/build-base/bin/llama-server
NEW=$SRC/llama-keeper-new/build-keeper/bin/llama-server
OLD=$SRC/llama-keeper/build-keeper/bin/llama-server
BASE_PPL=$(dirname "$BASE")/llama-perplexity
NEW_PPL=$(dirname "$NEW")/llama-perplexity
cd "$ROOT"

cleanup() { pkill -f 'llama-server.*--port 18080' >/dev/null 2>&1 || true; sleep 3; }

echo "=== rebase check start $(date -Is) ==="
cleanup

echo; echo "--- 1. KLD gate: keeper-new vs base-new (32 pos, full vocab) $(date -Is)"
bash "$ROOT/kld_upstream.sh" --base "$BASE_PPL" --test "$NEW_PPL" \
  --tag newbase-gate --ctx 512 --chunks 4 --force || echo "KLD FAILED"
cleanup

echo; echo "--- 2. prefill: old keeper vs new keeper vs new base, 64K q8 $(date -Is)"
for pair in "old $OLD" "new $NEW" "base $BASE"; do
  set -- $pair
  cleanup
  echo "### prefill $1"
  LLAMA_SERVER_BIN="$2" python3 prefill_ab.py --label "rebase-$1-64k" \
    --ctx 131072 --ckpt 8 --cache-ram 512 --no-warmup \
    --depth 65536 --reps 2 --cold-reps 1 --ctk q8_0 --ctv q8_0 \
    || echo "ARM FAIL: $1"
done
cleanup

echo; echo "--- 3. decode 64K q8 $(date -Is)"
for pair in "old $OLD" "new $NEW" "base $BASE"; do
  set -- $pair
  cleanup
  echo "### decode $1"
  python3 decode_bench.py --label "rebase-dec-$1-64k" --bin "$2" \
    --ctx 131072 --depth 65536 --gen 128 --ctk q8_0 --ctv q8_0 \
    || echo "ARM FAIL: dec-$1"
done
cleanup

{
  echo
  echo "=== rebase summary $(date -Is) ==="
  python3 - <<'PY'
import json
pf, dec = [], []
for line in open("/var/home/fine/llama-swap/bench/direct/results/runs.jsonl"):
    r = json.loads(line)
    if str(r.get("label", "")).startswith("rebase-"):
        pf.append(r)
for line in open("/var/home/fine/llama-swap/bench/direct/results/decode.jsonl"):
    r = json.loads(line)
    if str(r.get("label", "")).startswith("rebase-dec-"):
        dec.append(r)
print("-- prefill q8 64K")
for r in pf:
    print(f"  {r['label']:20s} {r['kind']:12s} pp={r['pp']:6.1f} temp={r.get('temp_c')}")
print("-- decode q8 64K")
for r in dec:
    print(f"  {r['label']:24s} tg={r.get('tg') or 0:6.2f} pp={r.get('pp') or 0:6.1f}")
PY
} | tee -a "$ROOT/results/rebase-check.txt"

echo "=== rebase check done $(date -Is) ==="