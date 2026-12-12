#!/usr/bin/env bash
# Build the igpu release: one binary with both Vulkan and HIP (gfx1152).
# Mirrors .github/workflows/build-igpu.yml; this script is the authoritative build.
set -euo pipefail
cd "$(dirname "$0")/.."

SRC=${SRC:?set SRC to a llama.cpp source worktree (main has no source)}
BUILD=${BUILD:-build-igpu}
TARGET=${AMDGPU_TARGETS:-gfx1152}
JOBS=${JOBS:-$(nproc)}

cmake -S "$SRC" -B "$BUILD" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_NATIVE=ON \
  -DGGML_VULKAN=ON \
  -DGGML_HIP=ON \
  -DAMDGPU_TARGETS="$TARGET" \
  -DGPU_TARGETS="$TARGET" \
  -DLLAMA_BUILD_SERVER=ON \
  -DLLAMA_CURL=OFF

cmake --build "$BUILD" -j"$JOBS"

# Both backends must be linked, or this is not a dual-backend release.
test -f "$BUILD/bin/libggml-vulkan.so"
test -f "$BUILD/bin/libggml-hip.so"
"$BUILD/bin/llama-bench" --version

if [ "${SKIP_DEVICE_CHECK:-0}" != 1 ]; then
  devs=$("$BUILD/bin/llama-bench" --list-devices 2>&1 || true)
  echo "$devs"
  grep -qi vulkan <<<"$devs" || { echo "FAIL: no Vulkan device" >&2; exit 1; }
  grep -qi 'rocm\|hip\|gfx1152' <<<"$devs" || { echo "FAIL: no ROCm device" >&2; exit 1; }
fi

out=${OUT:-dist}
mkdir -p "$out"
cp -a "$BUILD/bin" "$out/bin"
echo "packaged: $out/bin"
