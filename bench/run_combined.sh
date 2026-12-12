#!/usr/bin/env bash
# After individual patch tests: try to build one combined binary.
# Patches that no longer apply cleanly are skipped and recorded.
set -u
ROOT=/var/home/fine/llama-swap/bench/direct
SRC=$ROOT/src
PATCHES=$ROOT/patches
LOG=$ROOT/results/combined.log
APPLIED=$ROOT/results/combined-applied.txt
SUMMARY=$ROOT/results/combined-summary.txt
cd "$ROOT"
exec >>"$LOG" 2>&1

export PATH="/home/linuxbrew/.linuxbrew/bin:$PATH"
CMAKE_ARGS=(
  -G Ninja
  -DCMAKE_BUILD_TYPE=Release
  -DGGML_VULKAN=ON
  -DGGML_NATIVE=ON
  -DLLAMA_BUILD_SERVER=ON
  -DLLAMA_CURL=OFF
  -DVulkan_INCLUDE_DIR=/home/linuxbrew/.linuxbrew/include
  -DVulkan_LIBRARY=/usr/lib64/libvulkan.so.1
  -DVulkan_GLSLC_EXECUTABLE=/home/linuxbrew/.linuxbrew/bin/glslc
)

echo
echo "=== combined start $(date -Is) profile=$(cat /sys/firmware/acpi/platform_profile) ==="

wait_for_overnight() {
  while pgrep -f '[r]un_overnight.sh' >/dev/null 2>&1; do sleep 60; done
  while pgrep -f '[p]refill_ab.py --label' >/dev/null 2>&1 || \
        pgrep -f '[l]lama-server.*--port 18080' >/dev/null 2>&1; do
    sleep 10
  done
  for _ in $(seq 1 120); do
    gtt=$(awk '{print $1}' /sys/class/drm/card0/device/mem_info_gtt_used 2>/dev/null || echo 0)
    if [ "${gtt:-0}" -lt 2147483648 ]; then break; fi
    sleep 5
  done
}

cleanup_gpu() {
  pkill -f '[l]lama-server.*--port 18080' >/dev/null 2>&1 || true
  sleep 2
}

try_build() {
  local name=$1
  shift
  local dir=$SRC/llama-$name
  local applied=()
  local failed=()
  local p

  echo
  echo "### combined attempt $name $(date -Is)"
  rm -rf "$dir"
  mkdir -p "$dir"
  tar -C "$SRC/llama-13085" --exclude='./build-*' -cf - . | tar -C "$dir" -xf -
  cd "$dir"

  for p in "$@"; do
    if patch -p1 --dry-run --batch --forward < "$PATCHES/$p" >/dev/null 2>&1; then
      patch -p1 --batch --forward < "$PATCHES/$p" >>"$LOG" 2>&1
      applied+=("$p")
    else
      echo "SKIP $name $p (does not apply)"
      failed+=("$p")
    fi
  done

  echo "applied: ${applied[*]:-none}"
  echo "failed:  ${failed[*]:-none}"

  if ! cmake -S . -B "build-$name" "${CMAKE_ARGS[@]}" >>"$LOG" 2>&1; then
    echo "CMAKE FAIL $name"
    cd "$ROOT"
    return 1
  fi
  if ! cmake --build "build-$name" -j16 >>"$LOG" 2>&1; then
    echo "BUILD FAIL $name"
    cd "$ROOT"
    return 1
  fi
  local bin=$dir/build-$name/bin/llama-server
  if [ ! -x "$bin" ]; then
    echo "NO BIN $name"
    cd "$ROOT"
    return 1
  fi
  if ! "$bin" --list-devices 2>/dev/null | grep -q 'Vulkan0'; then
    echo "DEVICE FAIL $name"
    cd "$ROOT"
    return 1
  fi

  {
    echo "=== $name $(date -Is) ==="
    echo "applied: ${applied[*]:-none}"
    echo "failed:  ${failed[*]:-none}"
    echo "bin: $bin"
  } >"$APPLIED"

  BUILT_NAME=$name
  BUILT_BIN=$bin
  cd "$ROOT"
  return 0
}

bench() {
  local label=$1 bin=$2
  shift 2
  echo
  echo "### bench $label $(date -Is)"
  cleanup_gpu
  LLAMA_SERVER_BIN="$bin" python3 prefill_ab.py --label "$label" "$@" \
    || echo "ARM FAIL: $label"
  cleanup_gpu
}

wait_for_overnight
echo "=== GPU free $(date -Is) ==="

FULL=(
  sparse-prefill.patch
  p33651.diff
  p33976.diff
  p34015.diff
  p34092.diff
  p33170.diff
  p34011.diff
  p32585.diff
  p33288.diff
  p33710.diff
  p33912.diff
  p33745.diff
)
MID=(
  sparse-prefill.patch
  p33651.diff
  p33976.diff
  p34015.diff
  p34092.diff
  p33170.diff
  p34011.diff
  p32585.diff
  p33288.diff
  p33710.diff
)
CORE=(
  sparse-prefill.patch
  p33651.diff
  p33976.diff
  p34015.diff
  p34092.diff
  p33170.diff
)

BUILT_NAME=""
BUILT_BIN=""
if ! try_build combined "${FULL[@]}"; then
  if ! try_build combined-mid "${MID[@]}"; then
    try_build combined-core "${CORE[@]}" || true
  fi
fi

if [ -n "${BUILT_BIN:-}" ] && [ -x "$BUILT_BIN" ]; then
  echo "=== combined binary: $BUILT_NAME $BUILT_BIN ==="
  bench "combined-64k" "$BUILT_BIN" --ctx 131072 --ckpt 8 --cache-ram 512 --no-warmup \
    --depth 65536 --cold 67000 --reps 3 --cold-reps 1 --ctk q8_0 --ctv q8_0
  bench "combined-128k" "$BUILT_BIN" --ctx 178688 --ckpt 8 --cache-ram 512 --no-warmup \
    --depth 131072 --cold 131072 --reps 2 --cold-reps 1 --ctk q8_0 --ctv q8_0
  bench "combined-q4-64k" "$BUILT_BIN" --ctx 343552 --ckpt 8 --cache-ram 512 --no-warmup \
    --depth 65536 --cold 67000 --reps 2 --cold-reps 1 --ctk q4_0 --ctv q4_0
else
  echo "=== no combined binary built ==="
fi

{
  echo "=== combined summary $(date -Is) ==="
  cat "$APPLIED" 2>/dev/null
  echo
  echo "== 64K, baseline patch-stock-64k =="
  python3 analyze.py --base patch-stock-64k
  echo
  echo "== 128K, baseline patch-stock-128k =="
  python3 analyze.py --base patch-stock-128k
} >"$SUMMARY" 2>&1

echo "=== combined done $(date -Is) ==="
