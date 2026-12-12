#!/usr/bin/env bash
# Overnight: build each viable patch, then A/B it against the stock source build.
set -u
ROOT=/var/home/fine/llama-swap/bench/direct
SRC=$ROOT/src
PATCHES=$ROOT/patches
LOG=$ROOT/results/overnight.log
BUILDLOG=$ROOT/results/overnight-build.log
SUMMARY=$ROOT/results/overnight-summary.txt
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

BUILT=()
BUILD_STATUS=()

echo
echo "=== overnight start $(date -Is) profile=$(cat /sys/firmware/acpi/platform_profile) tuned=$(tuned-adm active 2>/dev/null) ==="

wait_for_existing() {
  while pgrep -f '[r]un_patch_ab.sh' >/dev/null 2>&1 || \
        pgrep -f '[r]un_patch_q4.sh' >/dev/null 2>&1; do
    sleep 30
  done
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

build_variant() {
  local name=$1
  shift
  local dir=$SRC/llama-$name
  echo
  echo "### build $name $(date -Is)"
  rm -rf "$dir"
  mkdir -p "$dir"
  tar -C "$SRC/llama-13085" --exclude='./build-*' -cf - . | tar -C "$dir" -xf -
  cd "$dir"
  local p
  for p in "$@"; do
    echo "  patch $p"
    if ! patch -p1 --batch --forward < "$PATCHES/$p" >>"$BUILDLOG" 2>&1; then
      echo "PATCH FAIL $name $p"
      BUILD_STATUS+=("$name: PATCH FAIL ($p)")
      cd "$ROOT"
      return 1
    fi
  done
  if ! cmake -S . -B "build-$name" "${CMAKE_ARGS[@]}" >>"$BUILDLOG" 2>&1; then
    echo "CMAKE FAIL $name"
    BUILD_STATUS+=("$name: CMAKE FAIL")
    cd "$ROOT"
    return 1
  fi
  if ! cmake --build "build-$name" -j16 >>"$BUILDLOG" 2>&1; then
    echo "BUILD FAIL $name"
    BUILD_STATUS+=("$name: BUILD FAIL")
    cd "$ROOT"
    return 1
  fi
  local bin=$dir/build-$name/bin/llama-server
  if [ ! -x "$bin" ]; then
    echo "NO BIN $name"
    BUILD_STATUS+=("$name: NO BIN")
    cd "$ROOT"
    return 1
  fi
  if ! "$bin" --list-devices 2>/dev/null | grep -q 'Vulkan0'; then
    echo "DEVICE FAIL $name"
    BUILD_STATUS+=("$name: DEVICE FAIL")
    cd "$ROOT"
    return 1
  fi
  echo "OK $name -> $bin"
  BUILD_STATUS+=("$name: OK")
  BUILT+=("$name")
  cd "$ROOT"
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

bench64() {
  local label=$1 bin=$2
  shift 2
  bench "$label" "$bin" --ctx 131072 --ckpt 8 --cache-ram 512 --no-warmup \
    --depth 65536 --cold 67000 --reps 2 --cold-reps 1 "$@"
}

bench128() {
  local label=$1 bin=$2
  shift 2
  bench "$label" "$bin" --ctx 178688 --ckpt 8 --cache-ram 512 --no-warmup \
    --depth 131072 --cold 131072 --reps 2 --cold-reps 1 "$@"
}

wait_for_existing
echo "=== GPU free $(date -Is) ==="

# Build list. #33745/#33412/#33007 conflict with this commit; excluded.
build_variant cm1      p33651.diff
build_variant ple      p33976.diff p34015.diff
build_variant fusion   p34092.diff
build_variant topk     p33170.diff
build_variant cmd      p34011.diff
build_variant swa      p32585.diff
build_variant q4fuse   p33710.diff
build_variant matfuse  p33288.diff
build_variant fp8      p33912.diff

echo
echo "=== builds done $(date -Is) built=${BUILT[*]:-none} ==="

# 64K A/B for every built variant.
for name in "${BUILT[@]}"; do
  bin=$SRC/llama-$name/build-$name/bin/llama-server
  if [ "$name" = "fp8" ]; then
    bench64 "ov-$name-64k" "$bin" --ctk f8_e4m3 --ctv f8_e4m3
  else
    bench64 "ov-$name-64k" "$bin" --ctk q8_0 --ctv q8_0
  fi
done

# 128K for the highest-value candidates.
for name in cm1 ple fusion topk; do
  bin=$SRC/llama-$name/build-$name/bin/llama-server
  if [ -x "$bin" ]; then
    bench128 "ov-$name-128k" "$bin" --ctk q8_0 --ctv q8_0
  fi
done

echo
echo "=== benches done $(date -Is) ==="

{
  echo "=== overnight summary $(date -Is) ==="
  echo "profile: $(cat /sys/firmware/acpi/platform_profile)"
  echo
  echo "== build status =="
  printf '%s\n' "${BUILD_STATUS[@]}"
  echo
  echo "== 64K, baseline patch-stock-64k =="
  python3 analyze.py --base patch-stock-64k
  echo
  echo "== 128K, baseline patch-stock-128k =="
  python3 analyze.py --base patch-stock-128k
} >"$SUMMARY" 2>&1

echo "=== overnight done $(date -Is) ==="
