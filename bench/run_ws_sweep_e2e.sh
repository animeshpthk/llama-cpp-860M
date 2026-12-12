#!/usr/bin/env bash
# iter9 step 0b: FA incremental cost vs working set, untraced.
#
#   T(D) = time to prefill 2048 tokens with a D-token KV already present.
#   Every op except attention is independent of D, so
#       T(D) - T(0) = 10 layers * [cost(n_kv=D+512) - cost(512)]
#   i.e. the marginal cost of the D extra KV rows. No profiler, no shape
#   guessing, no depth-fill kernels in the sample (the fill happens during
#   prompt load, outside the timed reps).
#
# Output: results/iter9-tf-vs-depth-e2e.txt
set -u
ROOT=/var/home/fine/llama-swap/bench/direct
BIN=$ROOT/src/llama-hip-fa/build-fa/bin
LOGD=$ROOT/results/logs
OUT=$ROOT/results/iter9-tf-vs-depth-e2e.txt
MODEL=/var/home/fine/gitclones/llama.cpp/models/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
COMMON=(-m "$MODEL" -n 0 -ngl 999 -fa on -lm mmap -lzm on
        -ot per_layer_token_embd=CPU -ctk q8_0 -ctv q8_0)
: >"$OUT"

gtt() { awk '{print $1}' /sys/class/drm/card0/device/mem_info_gtt_used; }
gate() {
  for _ in $(seq 1 150); do
    if ! pgrep -x llama-bench >/dev/null 2>&1 && [ "$(gtt)" -lt 1000000000 ]; then return 0; fi
    sleep 2
  done
  echo "GATE FAIL" >>"$OUT"; return 1
}

run() { # $1 depth
  local d=$1 log=$LOGD/wse2e-$1.log
  gate || return 1
  distrobox enter steambox -- env LD_LIBRARY_PATH=/opt/rocm/lib \
    PATH=/opt/rocm/bin:/usr/local/bin:/usr/bin:/bin \
    systemd-run --user --scope -q -p MemoryMax=27G -p MemorySwapMax=0 -- \
    env GGML_CUDA_ENABLE_UNIFIED_MEMORY=0 \
    timeout --signal=INT --kill-after=120s 900 "$BIN/llama-bench" "${COMMON[@]}" \
      -p 2048 -d "$d" -r 3 >"$log" 2>&1
  local t; t=$(grep -E '^\| qwen' "$log" | sed -E 's/.*\| +([0-9.]+) .*/\1/' | tail -1)
  [ -z "$t" ] && { echo "$d NO T/S" >>"$OUT"; return 1; }
  echo "$d $t" >>"$OUT"
  printf 'd=%-6s %s t/s\n' "$d" "$t"
}

echo "# depth  t/s" >>"$OUT"
for d in 0 2048 4096 8192 16384 32768 65536; do run "$d"; done

python3 - "$OUT" >"$OUT.analysis" <<'PY'
import sys, math
rows = []
for line in open(sys.argv[1]):
    line = line.strip()
    if not line or line.startswith("#"):
        continue
    a, b = line.split()
    rows.append((int(a), float(b)))
base = dict(rows).get(0)
if not base:
    print("no d=0 control"); raise SystemExit
T0 = 512.0 / base * 1000.0
print(f"\n# T(0) = {T0:.0f} ms for 512 tokens; per-row cost = (T(D)-T(0))/(10*D)")
print(f"{'depth':>6} {'n_kv':>7} {'T ms':>8} {'dT ms':>8} {'us/row/layer':>13} {'TF marginal':>11}")
fl_row = 4 * 16 * 256 * 2048  # per KV row per layer, n_q=512
for d, t in rows:
    if d == 0:
        continue
    T = 512.0 / t * 1000.0
    dt = T - T0
    u = dt * 1000.0 / (10.0 * d)          # us per row per layer
    tf = fl_row / (u * 1e-6) / 1e12
    print(f"{d:>6} {d+512:>7} {T:>8.0f} {dt:>8.0f} {u:>13.2f} {tf:>11.2f}")
PY

cat "$OUT.analysis" >>"$OUT"
echo DONE >>"$OUT"
