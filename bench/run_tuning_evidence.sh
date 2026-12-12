#!/usr/bin/env bash
# Tester runbook v2: llama-bench for prefill/decode, llama-perplexity for
# KLD/PPL, llama-server only as a startup smoke test.
#
#   BASE_BIN=<base>/llama-server TEST_BIN=<test>/llama-server TAG=iter4 \
#   [DEEP=1] [OP=FLASH_ATTN_EXT] [REPS=2] [FLOOR=0] [HIP=1] [PPL16=1] bash run_tuning_evidence.sh
#
# Rapid (DEEP=0): 8K and 16K, two interleaved rounds.
# Deep  (DEEP=1): adds 64K and 128K, one round (slower).
# PPL is 8K by default; 16K PPL OOMs this host, so it needs PPL16=1.
#
# HIP=1 swaps the Vulkan perf logger for a rocprofv3 kernel trace and bounds
# every process with timeout; the memory guard falls back to an explicit run
# when the container has no user systemd bus. Set
# GGML_CUDA_ENABLE_UNIFIED_MEMORY=0 on APUs: GTT keeps RSS ~16-19 GiB, managed
# memory costs ~28 GiB and hides the allocation from GTT monitoring.
#
# Writes results/TUNING-EVIDENCE-<TAG>.md and results/tuning-evidence-<TAG>.log.
# The tester runs this and reports exit codes and paths; no analysis.
set -u

ROOT=/var/home/fine/llama-swap/bench/direct
MODEL=${MODEL:-/var/home/fine/gitclones/llama.cpp/models/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf}
BASE_BIN=${BASE_BIN:?set BASE_BIN to the base llama-server}
TEST_BIN=${TEST_BIN:?set TEST_BIN to the tuning llama-server}
TAG=${TAG:?set TAG}
DEEP=${DEEP:-0}
OP=${OP:-FLASH_ATTN_EXT}
REPS=${REPS:-2}
FLOOR=${FLOOR:-0}
HIP=${HIP:-0}
PPL16=${PPL16:-0}
TIME_LIMIT=${TIME_LIMIT:-3600}

BASE_DIR=$(dirname "$BASE_BIN")
TEST_DIR=$(dirname "$TEST_BIN")
BASE_LB=$BASE_DIR/llama-bench
TEST_LB=$TEST_DIR/llama-bench
BASE_PPL=$BASE_DIR/llama-perplexity
TEST_PPL=$TEST_DIR/llama-perplexity
BASE_SRV=$BASE_BIN
TEST_SRV=$TEST_BIN

OUT=$ROOT/results/TUNING-EVIDENCE-$TAG.md
LOG=$ROOT/results/tuning-evidence-$TAG.log
LOGD=$ROOT/results/logs
mkdir -p "$LOGD"
cd "$ROOT"
exec >>"$LOG" 2>&1

ev()    { echo "$@" | tee -a "$OUT"; }
stage() { echo; echo "=== $* $(date -Is)"; }

: >"$OUT"
ev "# Tuning evidence: $TAG"
ev
ev "Generated $(date -Is)"
ev "BASE_BIN=$BASE_BIN"
ev "TEST_BIN=$TEST_BIN"
ev "MODEL=$MODEL"
ev "DEEP=$DEEP OP=$OP REPS=$REPS FLOOR=$FLOOR HIP=$HIP PPL16=$PPL16"
ev

cleanup() { pkill -f 'llama-server.*--port 18080' >/dev/null 2>&1 || true; sleep 2; }

# One bounded runner for every measured process. HIP runs must be bounded
# because a stuck kernel hits the ROCm GTT spin bug and never exits on its own.
SCOPE=0
systemd-run --user --scope -q true >/dev/null 2>&1 && SCOPE=1
if [ "$HIP" != "1" ] && [ "$SCOPE" != "1" ]; then
  ev "ABORT: no user systemd scope for the memory guard"; exit 2
fi
bounded() {
  if [ "$HIP" = "1" ]; then
    if [ "$SCOPE" = "1" ]; then
      systemd-run --user --scope -q -p MemoryMax=26G -p MemorySwapMax=0 -- \
        timeout --signal=INT --kill-after=120s "$TIME_LIMIT" "$@"
    else
      timeout --signal=INT --kill-after=120s "$TIME_LIMIT" "$@"
    fi
  elif [ "$SCOPE" = "1" ]; then
    systemd-run --user --scope -q -p MemoryMax=26G -p MemorySwapMax=0 -- \
      timeout --signal=INT --kill-after=60s "$TIME_LIMIT" "$@"
  else
    timeout --signal=INT --kill-after=60s "$TIME_LIMIT" "$@"
  fi
}
bounded_bg() {
  if [ "$HIP" = "1" ]; then
    timeout --signal=INT --kill-after=30 900 "$@" &
  else
    "$@" &
  fi
}

# --- preconditions -----------------------------------------------------------
PP=$(cat /sys/firmware/acpi/platform_profile 2>/dev/null)
DPM=$(cat /sys/class/drm/card0/device/power_dpm_force_performance_level 2>/dev/null)
if [ "$PP" != "balanced" ] || [ "$DPM" != "auto" ]; then
  ev "ABORT: not stock (platform_profile=$PP dpm=$DPM)"; exit 2
fi
for b in "$BASE_LB" "$TEST_LB" "$BASE_PPL" "$TEST_PPL" "$TEST_DIR/test-backend-ops"; do
  [ -x "$b" ] || { ev "ABORT: missing executable $b"; exit 2; }
done
[ -f "$MODEL" ] || { ev "ABORT: missing model $MODEL"; exit 2; }
if pgrep -af '[l]lama-server.*--port 18080' >/dev/null 2>&1; then
  ev "ABORT: a server is already on port 18080"; exit 2
fi
if pgrep -af '[l]lama-bench|[l]lama-perplexity|[t]est-backend-ops' >/dev/null 2>&1; then
  ev "ABORT: another bench process is running"; exit 2
fi

# --- startup smoke: server is a load test, never a benchmark -----------------
smoke() {
  local label=$1 srv=$2
  local log=$LOGD/server-smoke-$TAG-$label.log
  local ok=0 pid
  cleanup
  stage "startup smoke $label"
  bounded_bg "$srv" -m "$MODEL" -c 8192 -fa on -lm mmap -lzm on \
    -ot per_layer_token_embd=CPU -ngl 999 -t 7 \
    --host 127.0.0.1 --port 18080 >"$log" 2>&1
  pid=$!
  for _ in $(seq 1 180); do
    if curl -fsS -m 2 -o /dev/null http://127.0.0.1:18080/health; then ok=1; break; fi
    sleep 1
  done
  ev "startup $label rc=$((1-ok)) (log $log)"
  kill "$pid" 2>/dev/null; wait "$pid" 2>/dev/null
  cleanup
  return $((1-ok))
}
smoke base "$BASE_SRV" || true
smoke test "$TEST_SRV" || true

# --- llama-bench A/B ---------------------------------------------------------
DEPTHS="8192,16384"
if [ "$DEEP" = "1" ]; then DEPTHS="8192,16384,65536,131072"; fi
if [ "$DEEP" = "1" ]; then ROUNDS=1; else ROUNDS=2; fi

lb() {
  local label=$1 bin=$2
  local log=$LOGD/llama-bench-ev-$TAG-$label.log
  stage "llama-bench $label depths=$DEPTHS reps=$REPS"
  bounded "$bin" -m "$MODEL" -p 2048 -n 128 -d "$DEPTHS" -r "$REPS" \
      -ngl 999 -fa on -lm mmap -lzm on -ot per_layer_token_embd=CPU \
      -ctk q8_0 -ctv q8_0 >"$log" 2>&1
  ev "llama-bench $label rc=$? (log $log)"
  sed -n '/| model/,$p' "$log" | grep -E '^\| qwen4exp' | sed 's/^/  /' | tee -a "$OUT"
}

for r in $(seq 1 "$ROUNDS"); do
  if [ "$r" = "1" ]; then
    lb "base-r$r" "$BASE_LB"; lb "test-r$r" "$TEST_LB"
  else
    lb "test-r$r" "$TEST_LB"; lb "base-r$r" "$BASE_LB"
  fi
done

# --- KLD / PPL ---------------------------------------------------------------
# Full-vocab logits at 16K are ~15.2 GiB (16384 x 248320 x 4 B); with the ~19 GiB
# backbone that does not fit in 30 GiB. The deep sparse check is PPL-only; the
# ctx-512 KLD stays the full-vocab KLD gate.
kld_run() {
  local base=$1 test=$2 tag=$3 extra=$4 log=$5 ctx=${6:-512} chunks=${7:-4}
  # shellcheck disable=SC2086
  bounded bash "$ROOT/kld_upstream.sh" --base "$base" --test "$test" --tag "$tag" \
      --ctx "$ctx" --chunks "$chunks" $extra >"$log" 2>&1
}

stage "KLD same-binary control (ctx 512)"
kld_run "$BASE_PPL" "$BASE_PPL" "$TAG-ctl" "--force" "$LOGD/kld-$TAG-ctl.log" 512 4
ev "KLD control rc=$? (log $LOGD/kld-$TAG-ctl.log)"

stage "KLD base vs test (ctx 512)"
[ -f "$ROOT/results/kld-base-$TAG-ctl.kld" ] && \
  cp -f "$ROOT/results/kld-base-$TAG-ctl.kld" "$ROOT/results/kld-base-$TAG.kld"
FLOOR_ARG=""; [ "$FLOOR" = "1" ] && FLOOR_ARG="--floor"
kld_run "$BASE_PPL" "$TEST_PPL" "$TAG" "$FLOOR_ARG" "$LOGD/kld-$TAG.log" 512 4
ev "KLD test rc=$? (log $LOGD/kld-$TAG.log)"
for s in "$ROOT/results/kld-$TAG-ctl-summary.txt" "$ROOT/results/kld-$TAG-summary.txt"; do
  [ -f "$s" ] && { echo "## $(basename "$s")" | tee -a "$OUT"; tail -12 "$s" | tee -a "$OUT"; }
done

# 8K q8_0 is the default PPL stage. 16K PPL is off by default: its in-memory
# logits are 15.2 GiB, which with the ~19 GiB backbone OOMs this host and has
# taken services down. Set PPL16=1 only on a host with the headroom.
ppl_run() {
  local label=$1 bin=$2 ctx=$3
  local log=$LOGD/ppl-$TAG-$label-$((ctx / 1024))k.log
  stage "PPL $label d=$ctx q8_0"
  bounded "$bin" -m "$MODEL" -f "$ROOT/results/ppl-sample.txt" -c "$ctx" --chunks 1 \
      -fa on -ngl 999 -t 7 -lm mmap -lzm on -ot per_layer_token_embd=CPU \
      -ctk q8_0 -ctv q8_0 >"$log" 2>&1
  ev "PPL $label (d=$ctx) rc=$? (log $log)"
  grep -E 'Final estimate: PPL' "$log" | tee -a "$OUT"
}
ppl_run base "$BASE_PPL" 8192
ppl_run test "$TEST_PPL" 8192
if [ "$PPL16" = "1" ]; then
  ppl_run base "$BASE_PPL" 16384
  ppl_run test "$TEST_PPL" 16384
fi

# --- correctness -------------------------------------------------------------
# always cover the GDN prologue/cache suites in addition to OP; a single -o $OP
# leaves the fusion change untested when the plan only names another op.
SUITES="$OP GDN_PROLOGUE GATED_DELTA_NET GATED_DELTA_NET_CACHE_FUSION"
seen=""
for suite in $SUITES; do
  case " $seen " in *" $suite "*) continue ;; esac
  seen="$seen $suite"
  suite_log=$ROOT/results/tuning-test-ev-$TAG-$(echo "$suite" | tr '[:upper:]_' '[:lower:]-').txt
  stage "test-backend-ops $suite"
  bounded "$TEST_DIR/test-backend-ops" test -o "$suite" >"$suite_log" 2>&1
  ev "test-backend-ops $suite rc=$? (log ${suite_log#"$ROOT"/})"
  tail -3 "$suite_log" | tee -a "$OUT"
done

# --- attribution: separate, instrumented run ---------------------------------
# A rocprofv3 kernel trace at 64K hard-crashed this host on 2026-12-12 (desktop
# IPC died at 08:32, no kernel log, reboot). Attribution is capped at 16K;
# 64K/128K stay untraced e2e. Do not raise this.
PERF_DEPTH=16384
if [ "$HIP" = "1" ]; then
  # rocprofv3 is attribution only; the gate stays the llama-bench A/B above.
  ROCPROFV3=${ROCPROFV3:-rocprofv3}
  hip_perf() {
    local label=$1 bin=$2 depth=$3
    if [ "${depth:-0}" -gt 16384 ]; then
      ev "REFUSE hip kernel trace $label d=$depth: >16384 crashed the host on 2026-12-12"
      return
    fi
    local pref=$LOGD/hip-kernel-ev-$TAG-$label-$depth
    local log=$LOGD/hip-ev-$TAG-$label-$depth.log
    local out=$ROOT/results/hip-attribution-ev-$TAG-$label-$depth.txt
    local csv
    stage "hip kernel trace $label d=$depth"
    rm -f "$pref"*.csv
    bounded "$ROCPROFV3" --kernel-trace -f csv -o "$pref" -- \
      "$bin" -m "$MODEL" -p 2048 -n 0 -d "$depth" -r 1 \
        -ngl 999 -fa on -lm mmap -lzm on -ot per_layer_token_embd=CPU \
        -ctk q8_0 -ctv q8_0 >"$log" 2>&1
    ev "hip kernel trace $label rc=$? (log $log)"
    csv=$(find "$LOGD" -maxdepth 2 -name "$(basename "$pref")*.csv" -print 2>/dev/null | head -1)
    if [ -z "$csv" ]; then
      ev "hip kernel trace $label: no csv under $(basename "$pref")*"
      return
    fi
    python3 "$ROOT/tools/hip_perop.py" "$csv" --top 30 --mean-us -o "$out"
    ev "hip attribution $label d=$depth -> $out (csv $csv)"
    head -12 "$out" | tee -a "$OUT"
    echo "## dsv4_hc_post $label d=$depth" | tee -a "$OUT"
    grep 'dsv4_hc_post' "$out" | tee -a "$OUT"
  }
  hip_perf base "$BASE_LB" 8192
  hip_perf test "$TEST_LB" 8192
  hip_perf base "$BASE_LB" "$PERF_DEPTH"
  hip_perf test "$TEST_LB" "$PERF_DEPTH"
else
perf() {
  local label=$1 bin=$2 depth=$3
  local log=$LOGD/llama-bench-ev-$TAG-perf-$label-$depth.log
  stage "perf $label d=$depth"
  GGML_VK_PERF_LOGGER=1 systemd-run --user --scope -q -p MemoryMax=26G -p MemorySwapMax=0 -- \
    "$bin" -m "$MODEL" -p 2048 -n 0 -d "$depth" -r 1 \
      -ngl 999 -fa on -lm mmap -lzm on -ot per_layer_token_embd=CPU \
      -ctk q8_0 -ctv q8_0 >"$log" 2>&1
  ev "perf $label d=$depth rc=$? (log $log)"
  python3 "$ROOT/parse_vk_perf.py" --glob "$(basename "$log")" --last \
    --out "vulkan-attribution-ev-$TAG-$label-$depth.txt" \
    --raw "vulkan-timings-ev-$TAG-$label-$depth.txt" | tee -a "$OUT"
  echo "## FA per-op $label d=$depth" | tee -a "$OUT"
  grep '^FLASH_ATTN_EXT' "$ROOT/results/vulkan-timings-ev-$TAG-$label-$depth.txt" | tee -a "$OUT"
}
# 8K is the real B1 guard: the window case is numerically correct on both paths.
perf base "$BASE_LB" 8192
perf test "$TEST_LB" 8192
perf base "$BASE_LB" "$PERF_DEPTH"
perf test "$TEST_LB" "$PERF_DEPTH"
fi

ev
ev "Evidence written to $OUT"
echo "=== done $(date -Is)"
