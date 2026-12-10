#!/usr/bin/env bash
# Decode repeat: is keeper-min's -3.4% at 4K real or thermal?
# 4K gets a balanced A/B/B/A (4 arms, ~1.5 min each); 64K gets one pair.
set -u
ROOT=/var/home/fine/llama-swap/bench/direct
SRC=$ROOT/src
KEEPER=$SRC/llama-keeper/build-keeper/bin/llama-server
KMIN=$SRC/llama-keeper-min/build-min/bin/llama-server
cd "$ROOT"

cleanup() { pkill -f 'llama-server.*--port 18080' >/dev/null 2>&1 || true; sleep 3; }

dec() {
  local label=$1 bin=$2 ctx=$3 depth=$4
  echo; echo "### $label $(date -Is)"
  cleanup
  python3 decode_bench.py --label "$label" --bin "$bin" \
    --ctx "$ctx" --depth "$depth" --gen 128 --ctk q8_0 --ctv q8_0 \
    || echo "ARM FAIL: $label"
  cleanup
}

echo "=== decode repeat start $(date -Is) ==="
dec decr-keeper-1 "$KEEPER" 65536 4096
dec decr-min-1    "$KMIN"   65536 4096
dec decr-min-2    "$KMIN"   65536 4096
dec decr-keeper-2 "$KEEPER" 65536 4096
dec decr-keeper-64k "$KEEPER" 131072 65536
dec decr-min-64k    "$KMIN"   131072 65536

{
  echo
  echo "=== decode repeat summary $(date -Is) ==="
  python3 - <<'PY'
import json, statistics as st
rows = []
for line in open("/var/home/fine/llama-swap/bench/direct/results/decode.jsonl"):
    r = json.loads(line)
    if str(r.get("label", "")).startswith("decr-"):
        rows.append(r)
for r in rows:
    print(f"  {r['label']:20s} depth={r['depth']:6d} pp={r.get('pp') or 0:6.1f} "
          f"tg={r.get('tg') or 0:6.2f} temp={r.get('temp_c')}")
by = {}
for r in rows:
    who = "keeper" if "keeper" in r["label"] else "min"
    by.setdefault((who, r["depth"]), []).append(r.get("tg") or 0)
for depth in sorted({d for (_, d) in by}):
    k = by.get(("keeper", depth), [])
    m = by.get(("min", depth), [])
    if k and m:
        print(f"  depth {depth:6d}: keeper {st.median(k):.2f} (n={len(k)})  "
              f"min {st.median(m):.2f} (n={len(m)})  "
              f"delta {100*(st.median(m)/st.median(k)-1):+.2f}%")
PY
} | tee -a "$ROOT/results/dec-repeat.txt"

echo "=== decode repeat done $(date -Is) ==="