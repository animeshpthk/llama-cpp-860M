#!/usr/bin/env bash
# PR #30738: dequant+transpose fast path for Q4_0 KV in Vulkan FA.
# Built on top of the final2 patch set. Tests whether q4_0 KV stops being
# ~35% slower than q8_0, which is what makes a long-context AgentLong profile
# viable at all.
set -u
ROOT=/var/home/fine/llama-swap/bench/direct
SRC=$ROOT/src
PATCHES=$ROOT/patches
LOG=$ROOT/results/q4fast.log
APPLIED=$ROOT/results/q4fast-applied.txt
SUMMARY=$ROOT/results/q4fast-summary.txt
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
  p33710.diff
  p30738.diff
)

NAME=q4fast
DIR=$SRC/llama-$NAME
echo
echo "=== q4fast start $(date -Is) ==="

while pgrep -f '[r]un_final2.sh' >/dev/null 2>&1; do sleep 20; done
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
for p in "${PATCHSET[@]}"; do
  patch -p1 --batch --forward < "$PATCHES/$p" >>"$LOG" 2>&1
  rc=$?
  if [ "$rc" -ne 0 ] && [ "$p" != "p33710.diff" ]; then
    echo "APPLY PROBLEM $p (rc=$rc)"
  else
    APPLIED_LIST+=("$p")
  fi
done
if [ -f ggml/src/ggml-vulkan/ggml-vulkan.cpp.rej ]; then
  python3 - <<'PY'
import sys
p = "ggml/src/ggml-vulkan/ggml-vulkan.cpp"
s = open(p).read()
old = "                match_pattern(hc_post_gate_pattern, j)) {"
new = ("                match_pattern(hc_post_gate_pattern, j) ||\n"
       "                match_pattern(hc_post_sigmoid_gate_pattern, j)) {")
if s.count(old) != 1:
    sys.exit(f"manual hunk: expected 1 match, got {s.count(old)}")
open(p, "w").write(s.replace(old, new))
print("manual hunk applied")
PY
  rm -f ggml/src/ggml-vulkan/ggml-vulkan.cpp.rej
fi
find . -name '*.orig' -delete
echo "applied: ${APPLIED_LIST[*]:-none}"
{
  echo "=== q4fast $(date -Is) ==="
  echo "applied: ${APPLIED_LIST[*]:-none}"
  echo "manual:  p33710 match_pattern hunk"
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
echo "bin: $BIN" >>"$APPLIED"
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

# 8K ctx headroom over the old 178K q8 ceiling. The f16 scratch for the
# dequant path costs ~2 bytes/elem/token/layer, so 256K is the safe target.
bench q4fast-q4-256k-64k --ctx 262144 --ckpt 8 --cache-ram 512 --no-warmup \
  --depth 65536 --cold 67000 --reps 3 --cold-reps 1 --ctk q4_0 --ctv q4_0
bench q4fast-q4-256k-128k --ctx 262144 --ckpt 8 --cache-ram 512 --no-warmup \
  --depth 131072 --cold 131072 --reps 2 --cold-reps 1 --ctk q4_0 --ctv q4_0

# Safety control: same binary, q8_0/q8_0, must not regress vs final-64k.
bench q4fast-q8-131k-64k --ctx 131072 --ckpt 8 --cache-ram 512 --no-warmup \
  --depth 65536 --cold 67000 --reps 2 --cold-reps 1 --ctk q8_0 --ctv q8_0

# Stretch: the old 343K q4 point. May OOM on the f16 scratch; failure is data.
bench q4fast-q4-343k-64k --ctx 343552 --ckpt 8 --cache-ram 512 --no-warmup \
  --depth 65536 --cold 67000 --reps 2 --cold-reps 1 --ctk q4_0 --ctv q4_0

{
  echo "=== q4fast summary $(date -Is) ==="
  cat "$APPLIED" 2>/dev/null
  echo
  echo "== vs stock q4 baseline (patch-stock-q4-64k / -128k) =="
  python3 analyze.py --base patch-stock-q4-64k \
    | grep -E 'q4fast|patch-stock-q4|patch-sparse-q4|final' || true
  echo
  echo "== vs final (q8) =="
  python3 analyze.py --base final-64k \
    | grep -E 'q4fast|final-64k' || true
} >"$SUMMARY" 2>&1

echo "=== q4fast done $(date -Is) ==="
