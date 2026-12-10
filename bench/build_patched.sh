#!/usr/bin/env bash
# Build stock + sparse-prefill binaries from the same commit (aa16847d7).
set -euo pipefail
export PATH="/home/linuxbrew/.linuxbrew/bin:$PATH"
ROOT=/var/home/fine/llama-swap/bench/direct
SRC=$ROOT/src
PATCHES=$ROOT/patches
LOG=$ROOT/results/build.log
exec >>"$LOG" 2>&1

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
echo "=== build start $(date -Is) ==="

cd "$SRC/llama-13085"
echo "### stock configure/build $(date -Is)"
cmake -S . -B build-stock "${CMAKE_ARGS[@]}"
cmake --build build-stock -j16

echo "### sparse source copy $(date -Is)"
rm -rf "$SRC/llama-sparse"
mkdir -p "$SRC/llama-sparse"
tar -C "$SRC/llama-13085" --exclude=build-stock -cf - . | tar -C "$SRC/llama-sparse" -xf -
cd "$SRC/llama-sparse"
patch -p1 --batch --forward < "$PATCHES/sparse-prefill.patch"

echo "### sparse configure/build $(date -Is)"
cmake -S . -B build-sparse "${CMAKE_ARGS[@]}"
cmake --build build-sparse -j16

echo "### binaries"
ls -l "$SRC/llama-13085/build-stock/bin/llama-server" "$SRC/llama-sparse/build-sparse/bin/llama-server"
echo "=== build done $(date -Is) ==="
