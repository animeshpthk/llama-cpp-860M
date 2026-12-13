#!/usr/bin/env bash
# keeper (9 patches) vs keeper-min (3 patches): prefill AND decode.
#
# Prefill: balanced A/B/B/A at q4_0 256K, 64K depth -- the arm where the two
#          disagreed by 2.6%, which is larger than the q8 spread.
# Decode:  q8_0 default, 4K and 64K depth, one arm each.
set -u
ROOT=/var/home/fine/llama-swap/bench/direct
SRC=$ROOT/src
KEEPER=$SRC/llama-keeper/build-keeper/bin/llama-server
KMIN=$SRC/llama-keeper-min/build-min/bin/llama-server
cd "$ROOT"

cleanup() { pkill -f 'llama-server.*--port 18080' >/dev/null 2>&1 || true; sleep 3; }

prefill() {
  local label=$1 bin=$2
  echo; echo "### prefill $label $(date -Is)"
  cleanup
  LLAMA_SERVER_BIN="$bin" python3 prefill_ab.py --label "$label" \
    --ctx 262144 --ckpt 8 --cache-ram 512 --no-warmup \
    --depth 65536 --reps 1 --cold-reps 0 --ctk q4_0 --ctv q4_0 \
    || echo "ARM FAIL: $label"
  cleanup
}

decode() {
  local label=$1 bin=$2 ctx=$3 depth=$4
  echo; echo "### decode $label $(date -Is)"
  cleanup
  python3 decode_bench.py --label "$label" --bin "$bin" \
    --ctx "$ctx" --depth "$depth" --gen 128 --ctk q8_0 --ctv q8_0 \
    || echo "ARM FAIL: $label"
  cleanup
}

if [ ! -x "$KEEPER" ] || [ ! -x "$KMIN" ]; then
  echo "keeper or keeper-min binary missing"; exit 1
fi

echo "=== keeper vs keeper-min start $(date -Is) ==="

# --- prefill: balanced order so thermal drift hits both equally
prefill qminab-keeper-1 "$KEEPER"
prefill qminab-min-1    "$KMIN"
prefill qminab-min-2    "$KMIN"
prefill qminab-keeper-2 "$KEEPER"

# --- decode: default KV, shallow and deep
for pair in "keeper $KEEPER" "min $KMIN"; do
  set -- $pair
  decode "qmin-dec-$1-4k"  "$2" 65536  4096
  decode "qmin-dec-$1-64k" "$2" 131072 65536
done

{
  echo
  echo "=== keeper vs keeper-min summary $(date -Is) ==="
  python3 - <<'PY'
import json, statistics as st
pf, dec = [], []
for line in open("/var/home/fine/llama-swap/bench/direct/results/runs.jsonl"):
    r = json.loads(line)
    if str(r.get("label", "")).startswith("qminab-"):
        pf.append(r)
for line in open("/var/home/fine/llama-swap/bench/direct/results/decode.jsonl"):
    r = json.loads(line)
    if str(r.get("label", "")).startswith("qmin-dec-"):
        dec.append(r)

print("-- prefill q4_0 256K, 64K depth")
for r in pf:
    print(f"  {r['label']:20s} pp={r['pp']:6.1f} temp={r.get('temp_c')}")
k = [r["pp"] for r in pf if "keeper" in r["label"]]
m = [r["pp"] for r in pf if "-min-" in r["label"]]
if k and m:
    print(f"  keeper {st.median(k):.1f}  min {st.median(m):.1f}  "
          f"delta {100*(st.median(m)/st.median(k)-1):+.2f}%")

print("-- decode q8_0, gen 128")
for r in dec:
    print(f"  {r['label']:20s} depth={r['depth']:6d} pp={r.get('pp') or 0:6.1f} "
          f"tg={r.get('tg') or 0:6.2f}")
by = {}
for r in dec:
    who = "keeper" if "keeper" in r["label"] else "min"
    by[(who, r["depth"])] = r.get("tg") or 0
for depth in sorted({d for (_, d) in by}):
    a, b = by.get(("keeper", depth)), by.get(("min", depth))
    if a and b:
        print(f"  depth {depth:6d}: keeper {a:.2f}  min {b:.2f}  "
              f"delta {100*(b/a-1):+.2f}%")
PY
} | tee -a "$ROOT/results/qminab.txt"

echo "=== keeper vs keeper-min done $(date -Is) ==="