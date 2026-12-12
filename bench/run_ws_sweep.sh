#!/usr/bin/env bash
# SUPERSEDED 2026-12-12 by bench/run_ws_sweep_e2e.sh — do not use the numbers.
#
# Run against gfx1152 it produced values that contradict the known 16K and 64K
# points, for two reasons (see results/iter9-WS-SWEEP-2026-12-12.md):
#   1. `deepest` is not a shape: the trace mixes depth-fill kernels with the
#      measured-prompt kernels and the CSV carries no shapes;
#   2. the e2e TF was 10x low (per-layer FLOPs divided by whole-prefill time).
# Kept only for the record; the decision came from the untraced differential
# grid in run_ws_sweep_e2e.sh.
#
# iter9 step 0: FA efficiency vs working set. One shape, six depths.
#   <=16K: rocprofv3 kernel trace -> deepest FA call ms/TF (hard cap: no trace above 16K)
#   >16K : untraced e2e; FA is implied as (512/t - non_FA), non_FA = 1.719 s (HIP, 64K profile)
# Writes results/iter9-tf-vs-depth.txt
set -u
ROOT=/var/home/fine/llama-swap/bench/direct
BIN=$ROOT/src/llama-hip-fa/build-fa/bin
LOGD=$ROOT/results/logs
OUT=$ROOT/results/iter9-tf-vs-depth.txt
MODEL=/var/home/fine/gitclones/llama.cpp/models/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
NONFA_MS=1719
COMMON=(-m "$MODEL" -n 0 -r 1 -ngl 999 -fa on -lm mmap -lzm on
        -ot per_layer_token_embd=CPU -ctk q8_0 -ctv q8_0)
: > "$OUT"

gtt() { awk '{print $1}' /sys/class/drm/card0/device/mem_info_gtt_used; }
gate() {
  for _ in $(seq 1 90); do
    if ! pgrep -x llama-bench >/dev/null 2>&1 && [ "$(gtt)" -lt 1000000000 ]; then return 0; fi
    sleep 2
  done
  echo "GATE FAIL" >> "$OUT"; return 1
}

trace_run() { # $1 depth
  local d=$1
  gate
  rm -f "$LOGD"/ws-$d*kernel_trace.csv
  distrobox enter steambox -- env LD_LIBRARY_PATH=/opt/rocm/lib \
    PATH=/opt/rocm/bin:/usr/local/bin:/usr/bin:/bin \
    systemd-run --user --scope -q -p MemoryMax=27G -p MemorySwapMax=0 -- \
    env GGML_CUDA_ENABLE_UNIFIED_MEMORY=0 \
    timeout --signal=INT --kill-after=120s 900 \
    rocprofv3 --kernel-trace -f csv -o "$LOGD/ws-$d" -- "$BIN/llama-bench" "${COMMON[@]}" \
      -p 2048 -d "$d" > "$LOGD/ws-$d.log" 2>&1
  local csv; csv=$(ls "$LOGD"/ws-$d*kernel_trace.csv 2>/dev/null | head -1)
  [ -z "$csv" ] && { echo "$d NO CSV" >> "$OUT"; return; }
  python3 -c '
import csv, sys
f, d = sys.argv[1], int(sys.argv[2])
xs = []
for r in csv.DictReader(open(f)):
    if "flash_attn_ext" in r.get("Kernel_Name", ""):
        xs.append((int(r["End_Timestamp"]) - int(r["Start_Timestamp"])) / 1000.0)
xs.sort()
nkv = d + 512
ms = xs[-1] / 1000.0
fl = 4 * 256 * nkv * 2048 * 16
print(f"{nkv:6d} traced  deepest {ms:7.2f} ms  {fl/(ms/1000.0)/1e12:5.2f} TF  calls={len(xs)}")
' "$csv" "$d" >> "$OUT"
}

e2e_run() { # $1 depth
  local d=$1
  gate
  distrobox enter steambox -- env LD_LIBRARY_PATH=/opt/rocm/lib \
    PATH=/opt/rocm/bin:/usr/local/bin:/usr/bin:/bin \
    systemd-run --user --scope -q -p MemoryMax=27G -p MemorySwapMax=0 -- \
    env GGML_CUDA_ENABLE_UNIFIED_MEMORY=0 \
    timeout --signal=INT --kill-after=120s 900 "$BIN/llama-bench" "${COMMON[@]}" \
      -p 2048 -d "$d" > "$LOGD/ws-$d.log" 2>&1
  local t; t=$(grep -E '^\| qwen4exp' "$LOGD/ws-$d.log" | sed -E 's/.*\| +([0-9.]+) .*/\1/')
  [ -z "$t" ] && { echo "$d NO T/S" >> "$OUT"; return; }
  python3 -c '
import sys
d, t, nonfa = int(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3])
total = 2048.0 / t * 1000.0
fa = total - nonfa
nkv = d + 512
fl = 10 * 4 * 16 * 256 * nkv * 512   # 10 FA layer-calls; fa is the whole prefill
print(f"{nkv:6d} e2e     {t:7.2f} t/s  total {total:7.0f} ms  FA~{fa:7.1f} ms  {fl/(fa/1000.0)/1e12:5.2f} TF")
' "$d" "$t" "$NONFA_MS" >> "$OUT"
}

echo "== FA efficiency vs working set (Qwen4, n_q=512, q8_0 KV) ==" >> "$OUT"
for d in 2048 4096 8192 16384; do trace_run "$d"; done
for d in 32768 65536; do e2e_run "$d"; done
echo DONE >> "$OUT"
