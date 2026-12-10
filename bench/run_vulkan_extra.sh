#!/usr/bin/env bash
# Vulkan extras after q4fast: build the keeper (final + #30738, no #33710),
# verify it, and test whether iq4_nl / q5_1 KV can beat q4_0 at the same size.
set -u
ROOT=/var/home/fine/llama-swap/bench/direct
SRC=$ROOT/src
PATCHES=$ROOT/patches
LOG=$ROOT/results/vulkan-extra.log
APPLIED=$ROOT/results/keeper-applied.txt
SUMMARY=$ROOT/results/vulkan-extra-summary.txt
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
  sparse-prefill.patch p33651.diff p33976.diff p34015.diff p34092.diff
  p33170.diff p34011.diff p32585.diff p33288.diff p30738.diff
)

NAME=keeper
DIR=$SRC/llama-$NAME
echo
echo "=== vulkan extra start $(date -Is) ==="

while pgrep -f '[r]un_q4fast.sh' >/dev/null 2>&1; do sleep 30; done
while pgrep -f '[p]refill_ab.py --label' >/dev/null 2>&1 || \
      pgrep -f '[l]lama-server.*--port 18080' >/dev/null 2>&1; do
  sleep 10
done

rm -rf "$DIR"; mkdir -p "$DIR"
tar -C "$SRC/llama-13085" --exclude='./build-*' -cf - . | tar -C "$DIR" -xf -
cd "$DIR"
APPLIED_LIST=()
for p in "${PATCHSET[@]}"; do
  if patch -p1 --dry-run --batch --forward < "$PATCHES/$p" >/dev/null 2>&1; then
    patch -p1 --batch --forward < "$PATCHES/$p" >>"$LOG" 2>&1
    APPLIED_LIST+=("$p")
  else
    echo "SKIP $p"
  fi
done
find . -name '*.orig' -delete; find . -name '*.rej' -delete
echo "applied: ${APPLIED_LIST[*]:-none}"
{
  echo "=== keeper $(date -Is) ==="
  echo "applied: ${APPLIED_LIST[*]:-none}"
} >"$APPLIED"

if ! cmake -S . -B "build-$NAME" "${CMAKE_ARGS[@]}" >>"$LOG" 2>&1; then
  echo "CMAKE FAIL"; exit 1
fi
if ! cmake --build "build-$NAME" -j16 >>"$LOG" 2>&1; then
  echo "BUILD FAIL"; exit 1
fi
BIN=$DIR/build-$NAME/bin/llama-server
[ -x "$BIN" ] || { echo "NO BIN"; exit 1; }
echo "bin: $BIN" >>"$APPLIED"
cd "$ROOT"

cleanup_gpu() {
  pkill -f '[l]lama-server.*--port 18080' >/dev/null 2>&1 || true
  sleep 3
}
bench() {
  local label=$1; shift
  echo; echo "### bench $label $(date -Is)"
  cleanup_gpu
  LLAMA_SERVER_BIN="$BIN" python3 prefill_ab.py --label "$label" "$@" \
    || echo "ARM FAIL: $label"
  cleanup_gpu
}

# Keeper must reproduce q4fast/final.
bench keeper-64k --ctx 131072 --ckpt 8 --cache-ram 512 --no-warmup \
  --depth 65536 --cold 67000 --reps 2 --cold-reps 1 --ctk q8_0 --ctv q8_0
bench keeper-q4-256k-64k --ctx 262144 --ckpt 8 --cache-ram 512 --no-warmup \
  --depth 65536 --cold 67000 --reps 2 --cold-reps 1 --ctk q4_0 --ctv q4_0
bench keeper-iq4nl-256k-64k --ctx 262144 --ckpt 8 --cache-ram 512 --no-warmup \
  --depth 65536 --cold 67000 --reps 2 --cold-reps 1 --ctk iq4_nl --ctv iq4_nl
bench keeper-q5_1-256k-64k --ctx 262144 --ckpt 8 --cache-ram 512 --no-warmup \
  --depth 65536 --cold 67000 --reps 2 --cold-reps 1 --ctk q5_1 --ctv q5_1

# #32529: cm1 int8 MMQ "shader compiler gap" part 2 (32-bit A loads). Applies
# cleanly on top of the keeper, same RADV int8 path #33651 already improved.
K2=$SRC/llama-keeper-cm1
echo; echo "### building keeper-cm1 (+#32529) $(date -Is)"
rm -rf "$K2"; mkdir -p "$K2"
tar -C "$DIR" --exclude='./build-*' -cf - . | tar -C "$K2" -xf -
cd "$K2"
if patch -p1 --dry-run --batch --forward < "$PATCHES/p32529.diff" >/dev/null 2>&1; then
  patch -p1 --batch --forward < "$PATCHES/p32529.diff" >>"$LOG" 2>&1
  find . -name '*.orig' -delete; find . -name '*.rej' -delete
  if cmake -S . -B build-cm1 "${CMAKE_ARGS[@]}" >>"$LOG" 2>&1 \
     && cmake --build build-cm1 -j16 >>"$LOG" 2>&1; then
    CM1BIN=$K2/build-cm1/bin/llama-server
  fi
else
  echo "SKIP p32529"
fi
cd "$ROOT"
if [ -n "${CM1BIN:-}" ] && [ -x "$CM1BIN" ]; then
  OLD_BIN=$BIN
  BIN=$CM1BIN
  bench keeper-cm1p2-64k --ctx 131072 --ckpt 8 --cache-ram 512 --no-warmup \
    --depth 65536 --cold 67000 --reps 2 --cold-reps 1 --ctk q8_0 --ctv q8_0
  BIN=$OLD_BIN
fi

# Minimal keeper: only the three patches with measured value (sparse prefill,
# cm1 bias, q4_0 dequant path). If this matches the full keeper, the seven
# neutral patches can be retired and maintenance cost drops a lot.
KMIN=$SRC/llama-keeper-min
echo; echo "### building keeper-min (3 patches) $(date -Is)"
rm -rf "$KMIN"; mkdir -p "$KMIN"
tar -C "$SRC/llama-13085" --exclude='./build-*' -cf - . | tar -C "$KMIN" -xf -
cd "$KMIN"
MIN_APPLIED=()
for p in sparse-prefill.patch p33651.diff p30738.diff; do
  if patch -p1 --dry-run --batch --forward < "$PATCHES/$p" >/dev/null 2>&1; then
    patch -p1 --batch --forward < "$PATCHES/$p" >>"$LOG" 2>&1
    MIN_APPLIED+=("$p")
  else
    echo "SKIP min $p"
  fi
done
find . -name '*.orig' -delete; find . -name '*.rej' -delete
echo "keeper-min applied: ${MIN_APPLIED[*]:-none}"
if cmake -S . -B build-min "${CMAKE_ARGS[@]}" >>"$LOG" 2>&1 \
   && cmake --build build-min -j16 >>"$LOG" 2>&1; then
  MINBIN=$KMIN/build-min/bin/llama-server
fi
cd "$ROOT"
if [ -n "${MINBIN:-}" ] && [ -x "$MINBIN" ]; then
  OLD_BIN=$BIN
  BIN=$MINBIN
  bench keeper-min-64k --ctx 131072 --ckpt 8 --cache-ram 512 --no-warmup \
    --depth 65536 --cold 67000 --reps 2 --cold-reps 1 --ctk q8_0 --ctv q8_0
  bench keeper-min-q4-256k-64k --ctx 262144 --ckpt 8 --cache-ram 512 --no-warmup \
    --depth 65536 --cold 67000 --reps 2 --cold-reps 1 --ctk q4_0 --ctv q4_0
  BIN=$OLD_BIN
fi

{
  echo "=== vulkan extra summary $(date -Is) ==="
  cat "$APPLIED" 2>/dev/null
  echo
  python3 analyze.py --base final-64k \
    | grep -E 'keeper|final-64k|q4fast' || true
} >"$SUMMARY" 2>&1

echo "=== vulkan extra done $(date -Is) ==="
