#!/usr/bin/env bash
# Tester runbook. Runs one tuning iteration's evidence and records it.
# The tester must not analyse; the planner reads the evidence.
#
#   BASE_BIN=<keeper llama-server> TEST_BIN=<tuning llama-server> \
#   TAG=iterN [DEEP=1] [OP=MUL_MAT_ID] bash run_tuning_evidence.sh
#
# Writes results/TUNING-EVIDENCE-<TAG>.md and results/tuning-evidence-<TAG>.log.
set -u
ROOT=/var/home/fine/llama-swap/bench/direct
BASE_BIN=${BASE_BIN:-$ROOT/src/llama-keeper-f7/build-keeper/bin/llama-server}
TEST_BIN=${TEST_BIN:?set TEST_BIN}
TAG=${TAG:?set TAG}
DEEP=${DEEP:-0}
OP=${OP:-MUL_MAT_ID}
OUT=$ROOT/results/TUNING-EVIDENCE-$TAG.md
LOG=$ROOT/results/tuning-evidence-$TAG.log
cd "$ROOT"
exec >>"$LOG" 2>&1

cleanup() { pkill -f 'llama-server.*--port 18080' >/dev/null 2>&1 || true; sleep 3; }
ev() { echo "$@" | tee -a "$OUT"; }
stage() { echo; echo "=== $* $(date -Is)"; }

: >"$OUT"
ev "# Tuning evidence: $TAG"
ev
ev "Generated $(date -Is)"
ev "BASE_BIN=$BASE_BIN"
ev "TEST_BIN=$TEST_BIN"
ev "DEEP=$DEEP OP=$OP"
ev

# --- preconditions -----------------------------------------------------------
PP=$(cat /sys/firmware/acpi/platform_profile 2>/dev/null)
DPM=$(cat /sys/class/drm/card0/device/power_dpm_force_performance_level 2>/dev/null)
if [ "$PP" != "balanced" ] || [ "$DPM" != "auto" ]; then
  ev "ABORT: not stock (platform_profile=$PP dpm=$DPM)"
  exit 2
fi
if [ ! -x "$BASE_BIN" ] || [ ! -x "$TEST_BIN" ]; then
  ev "ABORT: missing binary"; exit 2
fi
if pgrep -f '[l]lama-server.*--port 18080' >/dev/null 2>&1; then
  ev "ABORT: a server is already on port 18080 (writer or stale run)"; exit 2
fi
if pgrep -f '[p]refill_ab\.py|[d]ecode_bench\.py|[l]lama-perplexity|[t]est-backend-ops' >/dev/null 2>&1; then
  ev "ABORT: another bench/gate process is running (writer still active?)"; exit 2
fi

# --- prefill A/B -------------------------------------------------------------
pf() {
  local label=$1 bin=$2 depth=$3 ctx=$4
  cleanup
  stage "prefill $label"
  LLAMA_SERVER_BIN="$bin" python3 prefill_ab.py --label "$label" \
    --ctx "$ctx" --ckpt 8 --cache-ram 512 --no-warmup --depth "$depth" \
    --reps 2 --cold-reps 0 --ctk q8_0 --ctv q8_0
  ev "prefill $label rc=$?"
}
stage "prefill A/B 64K"
pf "ev-$TAG-base-64k" "$BASE_BIN" 65536 131072
pf "ev-$TAG-test-64k" "$TEST_BIN" 65536 131072
if [ "$DEEP" = "1" ]; then
  stage "prefill A/B 128K"
  pf "ev-$TAG-base-128k" "$BASE_BIN" 131072 178688
  pf "ev-$TAG-test-128k" "$TEST_BIN" 131072 178688
fi

# --- decode ------------------------------------------------------------------
dec() {
  local label=$1 bin=$2
  cleanup
  stage "decode $label"
  python3 decode_bench.py --label "$label" --bin "$bin" \
    --ctx 131072 --depth 65536 --gen 128 --ctk q8_0 --ctv q8_0
  ev "decode $label rc=$?"
}
stage "decode A/B 64K"
dec "ev-$TAG-dec-base" "$BASE_BIN"
dec "ev-$TAG-dec-test" "$TEST_BIN"
cleanup

# --- KLD gate ----------------------------------------------------------------
stage "KLD"
BASE_PPL=$(dirname "$BASE_BIN")/llama-perplexity
TEST_PPL=$(dirname "$TEST_BIN")/llama-perplexity
bash "$ROOT/kld_upstream.sh" --base "$BASE_PPL" --test "$TEST_PPL" \
  --tag "ev-$TAG" --ctx 512 --chunks 4 --force
ev "KLD rc=$?"
cleanup

# --- correctness -------------------------------------------------------------
stage "test-backend-ops $OP"
"$(dirname "$TEST_BIN")/test-backend-ops" test -o "$OP" \
  >"$ROOT/results/tuning-test-ev-$TAG.txt" 2>&1
ev "test-backend-ops rc=$? (log results/tuning-test-ev-$TAG.txt)"
tail -3 "$ROOT/results/tuning-test-ev-$TAG.txt" | tee -a "$OUT"

# --- per-op profile ----------------------------------------------------------
stage "perf profile"
cleanup
GGML_VK_PERF_LOGGER=1 LLAMA_SERVER_BIN="$TEST_BIN" python3 prefill_ab.py \
  --label "ev-$TAG-perf" --ctx 131072 --ckpt 8 --cache-ram 512 --no-warmup \
  --depth 65536 --reps 1 --cold-reps 0 --ctk q8_0 --ctv q8_0
cleanup
python3 parse_vk_perf.py --glob "server-ev-$TAG-perf-*.log" \
  --out "vulkan-attribution-ev-$TAG.txt" --raw "vulkan-timings-ev-$TAG.txt"
ev "perf rc=$?"

# --- mechanical summary ------------------------------------------------------
{
  echo
  echo "## Raw results"
  echo
  python3 - "$TAG" "$DEEP" <<'PY'
import json, os, statistics as st, sys
tag, deep = sys.argv[1], sys.argv[2] == "1"
rows = [json.loads(l) for l in open("results/runs.jsonl")]
dec = [json.loads(l) for l in open("results/decode.jsonl")]
for depth in ([65536, 131072] if deep else [65536]):
    for who in ("base", "test"):
        v = [r["pp"] for r in rows
             if r.get("label") == f"ev-{tag}-{who}-{depth//1024}k"
             and str(r.get("kind", "")).startswith("append")]
        print(f"prefill {depth:6d} {who:5s} {[round(x,1) for x in v]} median={st.median(v) if v else 0:.1f}")
for who in ("base", "test"):
    v = [r.get("tg") or 0 for r in dec if r.get("label") == f"ev-{tag}-dec-{who}"]
    print(f"decode 65536 {who:5s} {[round(x,2) for x in v]}")
PY
  echo
  echo "## KLD"
  tail -8 "results/kld-ev-$TAG-summary.txt" 2>/dev/null
  echo
  echo "## Perf, top 10"
  head -10 "results/vulkan-attribution-ev-$TAG.txt" 2>/dev/null
} | tee -a "$OUT"

ev
ev "Evidence written to $OUT"
echo "=== done $(date -Is)"
