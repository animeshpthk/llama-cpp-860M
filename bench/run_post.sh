#!/usr/bin/env bash
# Post-chain queue. Waits for run_1530.sh to finish, then runs the night's
# follow-ups in priority order. Safe to leave unattended.
#
#   1. noise floor      -- calibrate what "KLD/PPL moved" even means
#   2. fit accuracy     -- target sweep + loud-failure build (#34080 is not adopted)
#   3. keeper-min q4    -- settle 3 vs 9 patches on the q4 arm, balanced A/B/B/A
#
# The KV-transpose build and the FA tuning sweep are deliberately NOT here: both
# need interpretation of the noise floor first.
set -u
ROOT=/var/home/fine/llama-swap/bench/direct
SRC=$ROOT/src
LOG=$ROOT/results/post-chain.log
cd "$ROOT"
exec >>"$LOG" 2>&1

echo
echo "=== post-chain queue start $(date -Is) ==="
while pgrep -f '[r]un_1530\.sh' >/dev/null 2>&1; do sleep 30; done
while pgrep -f '[p]refill_ab.py --label' >/dev/null 2>&1 || \
      pgrep -f '[l]lama-server.*--port 18080' >/dev/null 2>&1; do
  sleep 15
done
echo "=== chain is clear $(date -Is) ==="

stage() {
  local name=$1 script=$2
  echo
  echo "=== qstage $name start $(date -Is) ==="
  bash "$ROOT/$script"
  echo "=== qstage $name done $(date -Is) rc=$? ==="
}

# --- 0. KLD gate redo with a working probability parser ---------------------
# KLD/noise stages archived 2026-12-10; use kld_upstream.sh

# --- 1. noise floor ---------------------------------------------------------
# (noise floor now measured by kld_upstream.sh --floor)

# --- 2. fit ----------------------------------------------------------------
stage fit run_fit_fix.sh

# --- 3. keeper vs keeper-min on the q4 arm ---------------------------------
KEEPER=$SRC/llama-keeper/build-keeper/bin/llama-server
KMIN=$SRC/llama-keeper-min/build-min/bin/llama-server
echo
echo "=== qstage keeper-min-q4 start $(date -Is) ==="
if [ -x "$KEEPER" ] && [ -x "$KMIN" ]; then
  ab() {
    local label=$1 bin=$2
    echo; echo "### $label $(date -Is)"
    pkill -f '[l]lama-server.*--port 18080' >/dev/null 2>&1 || true
    sleep 2
    LLAMA_SERVER_BIN="$bin" python3 prefill_ab.py --label "$label" \
      --ctx 262144 --ckpt 8 --cache-ram 512 --no-warmup \
      --depth 65536 --reps 1 --cold-reps 0 --ctk q4_0 --ctv q4_0 \
      || echo "ARM FAIL: $label"
    pkill -f '[l]lama-server.*--port 18080' >/dev/null 2>&1 || true
    sleep 2
  }
  # balanced order: drift hits both arms equally
  ab qminab-keeper-1 "$KEEPER"
  ab qminab-min-1    "$KMIN"
  ab qminab-min-2    "$KMIN"
  ab qminab-keeper-2 "$KEEPER"

  {
    echo "=== keeper vs keeper-min, q4_0 256K, 64K depth $(date -Is) ==="
    python3 - <<'PY'
import json
rows = []
for line in open("/var/home/fine/llama-swap/bench/direct/results/runs.jsonl"):
    r = json.loads(line)
    if str(r.get("label", "")).startswith("qminab-"):
        rows.append(r)
for r in rows:
    print(f"{r['label']:20s} {r['kind']:12s} pp={r['pp']:.1f} "
          f"prompt_n={r['prompt_n']} temp={r.get('temp_c')}")
k = [r["pp"] for r in rows if "keeper" in r["label"]]
m = [r["pp"] for r in rows if "-min-" in r["label"]]
if k and m:
    import statistics as st
    print(f"\nkeeper median {st.median(k):.1f}  keeper-min median {st.median(m):.1f}  "
          f"delta {100*(st.median(m)/st.median(k)-1):+.2f}%")
PY
  } | tee -a "$ROOT/results/qminab.txt"
else
  echo "keeper or keeper-min binary missing"
fi
echo "=== qstage keeper-min-q4 done $(date -Is) ==="

echo
echo "=== post-chain queue done $(date -Is) ==="