#!/usr/bin/env bash
# Depth attribution: where the time goes, dense vs sparse, with the new metrics.
#
# Per-token time = A + B*depth, where B is the 11 QSA layers (only they scale
# with context; the 30 GDN layers have a fixed-size state). Run with sparse OFF
# for a clean linear fit, then sparse ON to measure the saving.
#
# ms/token  = gpu_compute_ms / prompt_n        (measured GPU time, not busy%)
# bytes/token = (dram_read + dram_write) / pp  (MB/s over tokens/s)
# J/token   = energy_j / prompt_n
set -u
ROOT=/var/home/fine/llama-swap/bench/direct
BIN=$ROOT/src/llama-keeper-new/build-keeper/bin/llama-server
cd "$ROOT"

cleanup() { pkill -f 'llama-server.*--port 18080' >/dev/null 2>&1 || true; sleep 3; }

arm() {
  local label=$1 depth=$2 ctx=$3
  echo; echo "### $label $(date -Is)"
  cleanup
  LLAMA_SERVER_BIN="$BIN" python3 prefill_ab.py --label "$label" \
    --ctx "$ctx" --ckpt 8 --cache-ram 512 --no-warmup \
    --depth "$depth" --reps 2 --cold-reps 0 --ctk q8_0 --ctv q8_0 \
    || echo "ARM FAIL: $label"
  cleanup
}

echo "=== attribution start $(date -Is) ==="
for d in 8192 16384 32768 65536; do
  ctx=131072; [ "$d" -gt 65536 ] && ctx=262144
  export GGML_VK_FA_SPARSE_PREFILL_DISABLE=1
  arm "attr-dense-$d" "$d" "$ctx"
  unset GGML_VK_FA_SPARSE_PREFILL_DISABLE
  arm "attr-sparse-$d" "$d" "$ctx"
done

{
  echo
  echo "=== attribution summary $(date -Is) ==="
  python3 - <<'PY'
import json, statistics as st
rows = [json.loads(l) for l in open("/var/home/fine/llama-swap/bench/direct/results/runs.jsonl")]
rows = [r for r in rows if str(r.get("label","")).startswith("attr-") and r.get("kind","").startswith("append")]
by = {}
for r in rows:
    mode = "dense" if "dense" in r["label"] else "sparse"
    d = r["depth"]
    by.setdefault((mode, d), []).append(r)

def per_token(r):
    n = r.get("prompt_n") or 0
    ms = r.get("gpu_compute_ms")
    dr, dw = r.get("dram_read_mbs"), r.get("dram_write_mbs")
    pp = r.get("pp") or 0
    return (ms / n if (ms and n) else None,
            ((dr + dw) / pp) if (dr is not None and pp) else None,
            (r.get("energy_j") / n) if (r.get("energy_j") and n) else None)

print(f"{'mode':7s} {'depth':>7s} {'pp':>7s} {'ms/tok':>8s} {'MB/tok':>8s} {'J/tok':>8s}")
for (mode, d), v in sorted(by.items()):
    mss, mbs, js = zip(*[per_token(r) for r in v])
    mss = [x for x in mss if x]; mbs = [x for x in mbs if x]; js = [x for x in js if x]
    print(f"{mode:7s} {d:7d} {st.median([r['pp'] for r in v]):7.1f} "
          f"{st.median(mss) if mss else 0:8.3f} {st.median(mbs) if mbs else 0:8.1f} "
          f"{st.median(js) if js else 0:8.4f}")

# linear fit on the dense arm: ms/token = A + B*depth
import statistics
pts = [(d, st.median([per_token(r)[0] for r in v if per_token(r)[0]]))
       for (mode, d), v in sorted(by.items()) if mode == "dense"]
pts = [(d, y) for d, y in pts if y]
if len(pts) >= 3:
    xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
    n = len(xs); mx = sum(xs)/n; my = sum(ys)/n
    b = sum((x-mx)*(y-my) for x, y in pts) / sum((x-mx)**2 for x in xs)
    a = my - b*mx
    print(f"\ndense fit: ms/token = {a:.3f} + {b*1000:.4f} us per 1k depth")
    print(f"  attention share at 64k: {100*b*65536/(a+b*65536):.0f}%")
PY
} | tee -a "$ROOT/results/attribution.txt"

echo "=== attribution done $(date -Is) ==="