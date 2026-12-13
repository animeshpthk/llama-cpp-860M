#!/usr/bin/env bash
# Rebase base: build clean stock at the new upstream master, then keeper on top.
set -u
ROOT=/var/home/fine/llama-swap/bench/direct
SRC=$ROOT/src
CLONE=/var/home/fine/gitclones/llama-cpp-860M
SHA=${1:-5e01c729d}
LOG=$ROOT/results/rebase.log
cd "$ROOT"
exec >>"$LOG" 2>&1

export PATH="/home/linuxbrew/.linuxbrew/bin:$PATH"
CMAKE_ARGS=(
  -G Ninja -DCMAKE_BUILD_TYPE=Release
  -DGGML_VULKAN=ON -DGGML_NATIVE=ON -DLLAMA_BUILD_SERVER=ON -DLLAMA_CURL=OFF
  -DVulkan_INCLUDE_DIR=/home/linuxbrew/.linuxbrew/include
  -DVulkan_LIBRARY=/usr/lib64/libvulkan.so.1
  -DVulkan_GLSLC_EXECUTABLE=/home/linuxbrew/.linuxbrew/bin/glslc
)

echo
echo "=== rebase build start $(date -Is) sha=$SHA ==="
echo "$SHA" > "$ROOT/results/rebase-base.txt"

# --- clean stock at the new SHA ---------------------------------------------
BASE=$SRC/llama-base-new
rm -rf "$BASE"; mkdir -p "$BASE"
git -C "$CLONE" archive "$SHA" | tar -x -C "$BASE"
echo "extracted $(git -C "$CLONE" log --oneline -1 "$SHA")"

if cmake -S "$BASE" -B "$BASE/build-base" "${CMAKE_ARGS[@]}" \
   && cmake --build "$BASE/build-base" -j16; then
  echo "=== base build OK $(date -Is) ==="
  touch "$ROOT/results/rebase-base.DONE"
else
  echo "=== BASE BUILD FAILED $(date -Is) ==="
  exit 1
fi

# --- keeper: 9 patches on the new base --------------------------------------
KEEP=$SRC/llama-keeper-new
rm -rf "$KEEP"; mkdir -p "$KEEP"
git -C "$CLONE" archive "$SHA" | tar -x -C "$KEEP"
cd "$KEEP"
APPLIED=()
for p in p33651.diff p30738.diff sparse-prefill.patch p33976.diff p34015.diff \
         p34092.diff p33170.diff p34011.diff p32585.diff p33288.diff; do
  if patch -p1 --dry-run --batch --forward < "$ROOT/patches/$p" >/dev/null 2>&1; then
    patch -p1 --batch --forward < "$ROOT/patches/$p" >>"$LOG" 2>&1
    APPLIED+=("$p")
    echo "  applied $p"
  else
    echo "  FAILED  $p"
  fi
done
find . -name '*.orig' -delete; find . -name '*.rej' -delete
printf '%s\n' "${APPLIED[@]}" > "$ROOT/results/keeper-new-applied.txt"
echo "applied: ${APPLIED[*]:-none}"

cd "$ROOT"
if cmake -S "$KEEP" -B "$KEEP/build-keeper" "${CMAKE_ARGS[@]}" \
   && cmake --build "$KEEP/build-keeper" -j16; then
  echo "=== keeper-new build OK $(date -Is) ==="
  touch "$ROOT/results/rebase-keeper.DONE"
else
  echo "=== KEEPER-NEW BUILD FAILED $(date -Is) ==="
  exit 1
fi
echo "=== rebase build done $(date -Is) ==="