#!/usr/bin/env bash
# Final release build: combined patch set minus #33912 (FP8 KV, crashes on Vulkan).
# Then benchmark + quality-check against the stock source build.
set -u
ROOT=/var/home/fine/llama-swap/bench/direct
SRC=$ROOT/src
PATCHES=$ROOT/patches
LOG=$ROOT/results/final.log
APPLIED=$ROOT/results/final-applied.txt
SUMMARY=$ROOT/results/final-summary.txt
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

PATCHSET=(
  sparse-prefill.patch
  p33651.diff
  p33976.diff
  p34015.diff
  p34092.diff
  p33170.diff
  p34011.diff
  p32585.diff
  p33288.diff
)

STOCK=$SRC/llama-13085/build-stock/bin/llama-server
NAME=final
DIR=$SRC/llama-$NAME

echo
echo "=== final build start $(date -Is) profile=$(cat /sys/firmware/acpi/platform_profile) ==="

# Wait for any earlier combined run to release the GPU.
while pgrep -f '[r]un_combined.sh' >/dev/null 2>&1; do sleep 20; done
while pgrep -f '[p]refill_ab.py --label' >/dev/null 2>&1 || \
      pgrep -f '[l]lama-server.*--port 18080' >/dev/null 2>&1; do
  sleep 10
done
for _ in $(seq 1 120); do
  gtt=$(awk '{print $1}' /sys/class/drm/card0/device/mem_info_gtt_used 2>/dev/null || echo 0)
  if [ "${gtt:-0}" -lt 2147483648 ]; then break; fi
  sleep 5
done
echo "=== GPU free $(date -Is) gtt=$gtt ==="

rm -rf "$DIR"; mkdir -p "$DIR"
tar -C "$SRC/llama-13085" --exclude='./build-*' -cf - . | tar -C "$DIR" -xf -
cd "$DIR"

APPLIED_LIST=()
FAILED_LIST=()
for p in "${PATCHSET[@]}"; do
  if patch -p1 --dry-run --batch --forward < "$PATCHES/$p" >/dev/null 2>&1; then
    patch -p1 --batch --forward < "$PATCHES/$p" >>"$LOG" 2>&1
    APPLIED_LIST+=("$p")
  else
    echo "SKIP $NAME $p"
    FAILED_LIST+=("$p")
  fi
done
echo "applied: ${APPLIED_LIST[*]:-none}"
echo "failed:  ${FAILED_LIST[*]:-none}"

{
  echo "=== final $(date -Is) ==="
  echo "applied: ${APPLIED_LIST[*]:-none}"
  echo "failed:  ${FAILED_LIST[*]:-none}"
} >"$APPLIED"

if ! cmake -S . -B "build-$NAME" "${CMAKE_ARGS[@]}" >>"$LOG" 2>&1; then
  echo "CMAKE FAIL $NAME"; exit 1
fi
if ! cmake --build "build-$NAME" -j16 >>"$LOG" 2>&1; then
  echo "BUILD FAIL $NAME"; exit 1
fi
BIN=$DIR/build-$NAME/bin/llama-server
if [ ! -x "$BIN" ] || ! "$BIN" --list-devices 2>/dev/null | grep -q 'Vulkan0'; then
  echo "DEVICE FAIL $NAME"; exit 1
fi
echo "=== final binary $BIN ===" >>"$APPLIED"
cd "$ROOT"

cleanup_gpu() {
  pkill -f '[l]lama-server.*--port 18080' >/dev/null 2>&1 || true
  sleep 2
}

bench() {
  local label=$1
  shift
  echo
  echo "### bench $label $(date -Is)"
  cleanup_gpu
  LLAMA_SERVER_BIN="$BIN" python3 prefill_ab.py --label "$label" "$@" \
    || echo "ARM FAIL: $label"
  cleanup_gpu
}

bench final-64k --ctx 131072 --ckpt 8 --cache-ram 512 --no-warmup \
  --depth 65536 --cold 67000 --reps 3 --cold-reps 1 --ctk q8_0 --ctv q8_0
bench final-128k --ctx 178688 --ckpt 8 --cache-ram 512 --no-warmup \
  --depth 131072 --cold 131072 --reps 2 --cold-reps 1 --ctk q8_0 --ctv q8_0
bench final-q4-64k --ctx 343552 --ckpt 8 --cache-ram 512 --no-warmup \
  --depth 65536 --cold 67000 --reps 2 --cold-reps 1 --ctk q4_0 --ctv q4_0

echo
echo "### quality: stock vs final, q8_0, depth 16K $(date -Is)"
cleanup_gpu
python3 patch_kld.py --bin-a "$STOCK" --bin-b "$BIN" \
  --depth 16384 --ctx 131072 --gen 64 --n-probs 20 --tag final 2>&1 \
  | tee results/final-kld.txt || echo "KLD FAILED"
cleanup_gpu

{
  echo "=== final summary $(date -Is) ==="
  cat "$APPLIED" 2>/dev/null
  echo
  echo "== 64K, baseline patch-stock-64k =="
  python3 analyze.py --base patch-stock-64k | grep -E 'final|patch-stock-64k|combined' || true
  echo
  echo "== 128K, baseline patch-stock-128k =="
  python3 analyze.py --base patch-stock-128k | grep -E 'final|patch-stock-128k|combined' || true
  echo
  echo "== KLD stock vs final @16K =="
  cat results/final-kld.txt 2>/dev/null
} >"$SUMMARY" 2>&1

echo "=== final done $(date -Is) ==="
