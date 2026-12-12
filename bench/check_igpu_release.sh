#!/usr/bin/env bash
# igpu release checklist: dual-backend binary vs single-backend baselines.
# Implements bench/docs/RELEASE-igpu.md §Checklist. Serial, one GPU owner.
#
#   DUAL_BIN=<dir>/llama-bench VK_BIN=... HIP_BIN=... bash bench/check_igpu_release.sh
#   PPL=0 SKIP_64K=1   to trim
#
# Every run is bounded (systemd-run MemoryMax) and UM=0. ROCm lives in the
# steambox container, so all runs go through distrobox; that keeps one command
# able to load both backends of the dual binary.
set -uo pipefail

ROOT=/var/home/fine/llama-swap/bench/direct
MODEL=${MODEL:-/var/home/fine/gitclones/llama.cpp/models/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf}
DUAL=${DUAL_BIN:?set DUAL_BIN}
VK=${VK_BIN:?set VK_BIN}
HIP=${HIP_BIN:?set HIP_BIN}
OUT=${OUT:-$ROOT/results/igpu-checklist-$(date +%Y%m%d-%H%M)}
LOGD=$OUT/logs
PPL=${PPL:-1}
SKIP_64K=${SKIP_64K:-0}
OPS=${OPS:-1}
PP=${PP:-1}
mkdir -p "$LOGD"
SUM=$OUT/summary.txt
: >"$SUM"

COMMON=(-m "$MODEL" -fa on -ngl 999 -ctk q8_0 -ctv q8_0 -lm mmap -lzm on
        -ot per_layer_token_embd=CPU)

say() { echo "$*" | tee -a "$SUM"; }

gtt() { awk '{print $1}' /sys/class/drm/card0/device/mem_info_gtt_used; }
gate() {
  for _ in $(seq 1 150); do
    if ! pgrep -x llama-bench >/dev/null 2>&1 \
       && ! pgrep -x llama-perplexity >/dev/null 2>&1 \
       && ! pgrep -x test-backend-ops >/dev/null 2>&1 \
       && [ "$(gtt)" -lt 1000000000 ]; then return 0; fi
    sleep 2
  done
  say "GATE FAIL (busy device)"; return 1
}

bounded() { # $1=timeout  rest=command
  local t=$1; shift
  distrobox enter steambox -- env LD_LIBRARY_PATH=/opt/rocm/lib \
    PATH=/opt/rocm/bin:/usr/local/bin:/usr/bin:/bin \
    systemd-run --user --scope -q -p MemoryMax=27G -p MemorySwapMax=0 -- \
    env GGML_CUDA_ENABLE_UNIFIED_MEMORY=0 \
    timeout --signal=INT --kill-after=120s "$t" "$@"
}

# --- 1. devices -------------------------------------------------------------
say "== devices (dual) =="
distrobox enter steambox -- env LD_LIBRARY_PATH=/opt/rocm/lib \
  "$DUAL" --list-devices >"$LOGD/devices-dual.log" 2>&1
sed -n '/Available devices/,$p' "$LOGD/devices-dual.log" | tee -a "$SUM"

# --- 2-3. pp2048 at 16K and 64K --------------------------------------------
pp() { # $1=label $2=bin $3=device(optional) $4=depth $5=timeout
  local label=$1 bin=$2 dev=${3:-} d=$4 t=$5 log=$LOGD/pp-$1.log
  gate || return 1
  local args=("${COMMON[@]}" -p 2048 -n 0 -d "$d" -r 5)
  [ -n "$dev" ] && args+=(--device "$dev")
  bounded "$t" "$bin" "${args[@]}" >"$log" 2>&1
  grep -E '^\| qwen4exp|^\| qwen' "$log" | tee -a "$SUM" >/dev/null
  local line ts sd
  line=$(grep -E '^\| qwen' "$log" | tail -1)
  ts=$(sed -E 's/.*\| +([0-9.]+) ± +([0-9.]+) \|.*/\1/' <<<"$line")
  sd=$(sed -E 's/.*\| +([0-9.]+) ± +([0-9.]+) \|.*/\2/' <<<"$line")
  say "$label pp2048 d=$d${dev:+ [$dev]}  ${ts:-MISSING} ± ${sd:-?} t/s  (log $(basename "$log"))"
  echo "${ts:-0} ${sd:-0} 5" >"$OUT/pp-$1.txt"
}

say "== 16K pp2048 (interleaved: dual, single, dual, single per backend) =="
if [ "$PP" = 1 ]; then
  # round 1 runs dual first, round 2 runs single first, so a monotone clock
  # ramp cancels in the mean of the two paired differences.
  pp "vk-dual-r1"    "$DUAL" Vulkan0 16384 900
  pp "vk-single-r1"  "$VK"   ""      16384 900
  pp "hip-dual-r1"   "$DUAL" ROCm0   16384 900
  pp "hip-single-r1" "$HIP"  ""      16384 900
  pp "vk-single-r2"  "$VK"   ""      16384 900
  pp "vk-dual-r2"    "$DUAL" Vulkan0 16384 900
  pp "hip-single-r2" "$HIP"  ""      16384 900
  pp "hip-dual-r2"   "$DUAL" ROCm0   16384 900
fi

if [ "$SKIP_64K" != 1 ] && [ "$PP" = 1 ]; then
  say "== 64K pp2048 (record only) =="
  pp dual-vk64  "$DUAL" Vulkan0 65536 1200
  pp dual-hip64 "$DUAL" ROCm0   65536 1200
fi

# --- 4. FLASH_ATTN_EXT backend ops -----------------------------------------
ops() { # $1=label $2=bin $3=device(optional)
  local label=$1 bin=$2 dev=${3:-} log=$LOGD/ops-$1.log
  local dir; dir=$(dirname "$bin")/test-backend-ops
  if [ ! -x "$dir" ]; then say "$label ops: NO test-backend-ops"; return 1; fi
  gate || return 1
  local args=(-o FLASH_ATTN_EXT)
  [ -n "$dev" ] && args+=(-b "$dev")
  bounded 3600 "$dir" "${args[@]}" >"$log" 2>&1
  local line; line=$(grep -E 'tests passed' "$log" | tail -1)
  local fails; fails=$(grep -c '^FAIL' "$log")
  say "$label ops: ${line:-NO SUMMARY} fails=$fails  (log $(basename "$log"))"
  echo "${line:-MISSING}" >"$OUT/ops-$1.txt"
}

if [ "$OPS" = 1 ]; then
  say "== FLASH_ATTN_EXT =="
  ops dual-vk  "$DUAL" Vulkan0
  ops dual-hip "$DUAL" ROCm0
  ops vk-only  "$VK"
  ops hip-only "$HIP"
fi

# --- 5. 8K PPL --------------------------------------------------------------
ppl() { # $1=label $2=bin $3=device(optional)
  local label=$1 bin=$2 dev=${3:-} log=$LOGD/ppl-$1.log
  local dir; dir=$(dirname "$bin")/llama-perplexity
  if [ ! -x "$dir" ]; then say "$label ppl: NO llama-perplexity"; return 1; fi
  gate || return 1
  local args=("${COMMON[@]}" -f "$ROOT/results/ppl-sample.txt" -c 8192 --chunks 1 -t 7)
  [ -n "$dev" ] && args+=(--device "$dev")
  bounded 1200 "$dir" "${args[@]}" >"$log" 2>&1
  local v; v=$(grep -E 'Final estimate: PPL' "$log" | tail -1 | sed -E 's/.*PPL = ([0-9.]+).*/\1/')
  say "$label 8K PPL: ${v:-MISSING}  (log $(basename "$log"))"
  echo "${v:-0}" >"$OUT/ppl-$1.txt"
}

if [ "$PPL" = 1 ]; then
  say "== 8K PPL =="
  ppl dual-vk  "$DUAL" Vulkan0
  ppl dual-hip "$DUAL" ROCm0
  ppl vk-only  "$VK"
  ppl hip-only "$HIP"
fi

# --- verdict ----------------------------------------------------------------
python3 - "$OUT" "$SUM" <<'PY'
import pathlib, sys
out = pathlib.Path(sys.argv[1])
def rd(name):
    f = out / name
    try: return float(f.read_text().strip())
    except Exception: return 0.0
import math
def val(name):
    try: return float((out / name).read_text().split()[0])
    except Exception: return 0.0
lines = []
ok = True
# Arms are interleaved (dual, single, dual, single) so drift hits both equally.
# The test is the mean of the two paired differences; a real dual-build cost is
# negative (dual slower). A positive mean means the arms drifted, not a cost.
for dev in ("vk", "hip"):
    d1, d2 = val(f"pp-{dev}-dual-r1.txt"), val(f"pp-{dev}-dual-r2.txt")
    s1, s2 = val(f"pp-{dev}-single-r1.txt"), val(f"pp-{dev}-single-r2.txt")
    name = f"16K pp2048 {dev}"
    if not (d1 and d2 and s1 and s2):
        lines.append(f"{name}: MISSING"); ok = False; continue
    p1 = (d1 / s1 - 1) * 100
    p2 = (d2 / s2 - 1) * 100
    mean_pct = ((d1 + d2) / 2 / ((s1 + s2) / 2) - 1) * 100
    spread = abs(p1 - p2)
    # 3 % is the measured same-binary spread on this box (2.3-3.4 % at 64K),
    # and dual-vs-single deltas flip sign with arm order. Below that nothing is
    # resolvable; do not tighten this to 1 %.
    verdict = "PASS" if mean_pct > -3.0 else "FAIL"
    if verdict != "PASS": ok = False
    note = "drift-dominated" if spread > 2.0 else "stable"
    lines.append(f"{name:22s} dual {d1:7.2f}/{d2:7.2f}  single {s1:7.2f}/{s2:7.2f}  "
                 f"rounds {p1:+5.2f}%/{p2:+5.2f}%  mean {mean_pct:+5.2f}%  ({note}) -> {verdict}")
for name in ("dual-vk", "dual-hip"):
    f = out / f"ppl-{name}.txt"
    v = rd(f"ppl-{name}.txt")
    single = rd(f"ppl-{'vk-only' if 'vk' in name else 'hip-only'}.txt")
    if v and single:
        pct = abs(v / single - 1) * 100
        vv = "PASS" if pct < 0.005 else "FAIL"
        ok = ok and vv == "PASS"
        lines.append(f"8K PPL {name:15s} dual {v:.4f}  single {single:.4f}  {pct:+.3f}% -> {vv}")
    else:
        lines.append(f"8K PPL {name:15s} MISSING")
for name in ("dual-vk", "dual-hip", "vk-only", "hip-only"):
    f = out / f"ops-{name}.txt"
    txt = f.read_text().strip() if f.exists() else ""
    import re
    m = re.search(r"(\d+)/(\d+) tests passed", txt)
    good = bool(m) and m.group(1) == m.group(2)
    ok = ok and good
    lines.append(f"ops {name:14s} {txt or 'MISSING'} -> {'PASS' if good else 'FAIL'}")
lines.append("VERDICT: " + ("PASS" if ok else "FAIL"))
with open(out / "verdict.txt", "w") as fh:
    fh.write("\n".join(lines) + "\n")
print("\n".join(lines))
PY

say "== verdict =="
cat "$OUT/verdict.txt" | tee -a "$SUM"
