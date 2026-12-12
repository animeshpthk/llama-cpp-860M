#!/usr/bin/env bash
# Runs INSIDE the steambox container (ROCm 10.2, native gfx1152).
#
# Notes:
#  - Builds from master 98c7da373, not our aa16847d7 base, because master gains
#    #34076 "CUDA/HIP: support gdn prolog fusion on non-warp32" (Qwen4 GDN is on
#    RDNA here) and it does not apply to the older tree.
#  - hipMemGetInfo on this APU is blind to real GTT use (verified: reports
#    22.35/22.35 free while 21.6 GiB is in use), so --fit must never be used on
#    ROCm here. This script always passes an explicit --ctx.
set -u
ROOT=/var/home/fine/llama-swap/bench/direct
SRC=$ROOT/src/llama-master
BUILD=$SRC/build-hip
LOG=$ROOT/results/hip-inner.log
SUMMARY=$ROOT/results/hip-summary.txt
MASTER=98c7da373
cd "$ROOT"
exec >>"$LOG" 2>&1

export PATH=/opt/rocm/bin:$PATH
export LLAMA_HEALTH_TIMEOUT=420

SRV_RE='[l]lama-server.*--port 18080'
stuck_state() {
  local p=$1
  awk '/^State:/{print $2, $3}' "/proc/$p/status" 2>/dev/null
  echo "wchan=$(cat /proc/$p/wchan 2>/dev/null)"
}

cleanup_gpu() {
  pkill -f "$SRV_RE" >/dev/null 2>&1 || true
  sleep 3
  local p
  for p in $(pgrep -f "$SRV_RE" 2>/dev/null); do
    echo "!! server alive after TERM: pid=$p state=$(stuck_state "$p")"
    pkill -9 -f "$SRV_RE" >/dev/null 2>&1 || true
    sleep 5
    if kill -0 "$p" 2>/dev/null; then
      echo "!! pid $p survived SIGKILL (state=$(stuck_state "$p"))"
      echo "!! aborting HIP stage to protect the machine"
      (dmesg 2>/dev/null || journalctl -k --no-pager 2>/dev/null) \
        | grep -iE 'amdgpu|ttm|kfd|out of memory|oom' | tail -30
      exit 9
    fi
  done
}

echo
echo "=== HIP inner start $(date -Is) ==="
hipcc --version 2>&1 | head -2

# --- allocation accounting probe ---
echo "--- hipMemGetInfo vs sysfs ---"
{
  if hipcc -O2 "$ROOT/hiptest_meminfo.cpp" -o /tmp/hiptest_meminfo >>"$LOG" 2>&1; then
    /tmp/hiptest_meminfo
  fi
  for f in mem_info_gtt_used mem_info_gtt_total mem_info_vram_used mem_info_vram_total; do
    v=$(cat "/sys/class/drm/card0/device/$f" 2>/dev/null || echo 0)
    awk -v n="$f" -v v="$v" 'BEGIN{printf "%s=%.2f GiB\n", n, v/1073741824}'
  done
} | tee "$ROOT/results/hip-meminfo.txt"
echo "--- overalloc probe ---"
if hipcc -O2 "$ROOT/hiptest_overalloc.cpp" -o /tmp/hiptest_overalloc >>"$LOG" 2>&1; then
  /tmp/hiptest_overalloc >"$ROOT/results/hip-overalloc.txt" 2>&1 &
  probe=$!
  for _ in $(seq 1 30); do kill -0 "$probe" 2>/dev/null || break; sleep 3; done
  if kill -0 "$probe" 2>/dev/null; then
    echo "!! overalloc probe running after 90s: state=$(stuck_state "$probe")"
    kill -9 "$probe" 2>/dev/null || true
    sleep 3
    if kill -0 "$probe" 2>/dev/null; then
      echo "!! probe UNKILLABLE -> aborting before model load"; exit 8
    fi
  fi
  cat "$ROOT/results/hip-overalloc.txt"
fi
cleanup_gpu

# --- source ---
if [ ! -d "$SRC/src" ]; then
  echo "--- fetching master $MASTER ---"
  rm -rf "$SRC"
  mkdir -p "$SRC"
  curl -fsSL --retry 3 -o /tmp/llama-master.tar.gz \
    "https://github.com/ggml-org/llama.cpp/archive/$MASTER.tar.gz" || { echo "FETCH FAIL"; exit 1; }
  tar -xzf /tmp/llama-master.tar.gz -C "$SRC" --strip-components=1 || { echo "EXTRACT FAIL"; exit 1; }
fi

if ! cmake -S "$SRC" -B "$BUILD" \
    -DCMAKE_BUILD_TYPE=Release \
    -DGGML_HIP=ON \
    -DGGML_VULKAN=OFF \
    -DAMDGPU_TARGETS=gfx1152 \
    -DGPU_TARGETS=gfx1152 \
    -DLLAMA_BUILD_SERVER=ON \
    -DLLAMA_CURL=OFF >>"$LOG" 2>&1; then
  echo "HIP CMAKE FAIL"; exit 1
fi
if ! cmake --build "$BUILD" -j16 >>"$LOG" 2>&1; then
  echo "HIP BUILD FAIL"; exit 1
fi
BIN=$BUILD/bin/llama-server
if [ ! -x "$BIN" ]; then echo "HIP NO BIN"; exit 1; fi
echo "=== HIP binary $BIN ==="
"$BIN" --list-devices 2>&1 | tail -5

bench() {
  local label=$1; shift
  echo; echo "### bench $label $(date -Is)"
  cleanup_gpu
  LLAMA_SERVER_BIN="$BIN" python3 prefill_ab.py --label "$label" "$@" \
    || echo "ARM FAIL: $label"
  cleanup_gpu
}

# Small first, then the shape directly comparable to Vulkan stock,
# then q4, then the largest footprint last.
bench rocm-smoke-32k --ctx 32768 --ckpt 8 --cache-ram 512 --no-warmup \
  --depth 4096 --cold 0 --reps 1 --cold-reps 0 --ctk q8_0 --ctv q8_0
bench rocm-q8-64k --ctx 131072 --ckpt 8 --cache-ram 512 --no-warmup \
  --depth 65536 --cold 67000 --reps 2 --cold-reps 1 --ctk q8_0 --ctv q8_0
bench rocm-q4-64k --ctx 262144 --ckpt 8 --cache-ram 512 --no-warmup \
  --depth 65536 --cold 67000 --reps 2 --cold-reps 1 --ctk q4_0 --ctv q4_0
bench rocm-q8-128k --ctx 178688 --ckpt 8 --cache-ram 512 --no-warmup \
  --depth 131072 --cold 131072 --reps 2 --cold-reps 1 --ctk q8_0 --ctv q8_0

# Only bother with the tuning PRs if stock HIP is in the same league as Vulkan.
BEST=$(python3 - <<'PY'
import json
best = 0.0
try:
    for line in open("/var/home/fine/llama-swap/bench/direct/results/runs.jsonl"):
        r = json.loads(line)
        if r.get("label") == "rocm-q8-64k" and str(r.get("kind", "")).startswith("append"):
            best = max(best, float(r.get("pp", 0)))
except Exception:
    pass
print(f"{best:.1f}")
PY
)
echo "=== rocm-q8-64k best append pp = $BEST (Vulkan stock 203.9) ==="

# Push HIP as far as it goes: stack every RDNA3/3.5-shaped HIP tuning PR that
# applies. The point is the ceiling, not attribution; bisect later if it wins.
for n in 31746 33167 33992 31761 31751 32741 33482 33582 31234; do
  [ -s "$ROOT/patches/p$n.diff" ] || \
    curl -fsSL -o "$ROOT/patches/p$n.diff" \
      "https://github.com/ggml-org/llama.cpp/pull/$n.diff" 2>/dev/null || true
done

if awk -v b="$BEST" 'BEGIN{exit !(b > 0)}'; then
  echo "--- stock HIP works ($BEST t/s); stacking RDNA3.5 tuning PRs ---"
  cd "$SRC"
  for n in 31746 33167 33992 31761 31751 32741 33482 33582 31234; do
    p=$ROOT/patches/p$n.diff
    if [ -s "$p" ] && patch -p1 --dry-run --batch --forward < "$p" >/dev/null 2>&1; then
      patch -p1 --batch --forward < "$p" >>"$LOG" 2>&1 \
        && echo "applied p$n" || echo "APPLY FAIL p$n"
    else
      echo "SKIP p$n (does not apply to master $MASTER)"
    fi
  done
  find . -name '*.orig' -delete; find . -name '*.rej' -delete
  if cmake --build "$BUILD" -j16 >>"$LOG" 2>&1; then
    bench rocm-tuned-q8-64k --ctx 131072 --ckpt 8 --cache-ram 512 --no-warmup \
      --depth 65536 --cold 67000 --reps 2 --cold-reps 1 --ctk q8_0 --ctv q8_0
    bench rocm-tuned-q4-64k --ctx 262144 --ckpt 8 --cache-ram 512 --no-warmup \
      --depth 65536 --cold 67000 --reps 2 --cold-reps 1 --ctk q4_0 --ctv q4_0
    bench rocm-tuned-q8-128k --ctx 178688 --ckpt 8 --cache-ram 512 --no-warmup \
      --depth 131072 --cold 131072 --reps 2 --cold-reps 1 --ctk q8_0 --ctv q8_0
  else
    echo "TUNED BUILD FAIL"
  fi
else
  echo "--- stock HIP produced no result; skipping the tuning stack ---"
fi

{
  echo "=== HIP summary $(date -Is) ==="
  echo "bin: $BIN"
  echo
  echo "== overalloc probe =="
  cat "$ROOT/results/hip-overalloc.txt" 2>/dev/null
  echo
  python3 analyze.py --base final-64k \
    | grep -E 'rocm|final-64k|q4fast|patch-stock-64k' || true
} >"$SUMMARY" 2>&1

echo "=== HIP done $(date -Is) ==="
