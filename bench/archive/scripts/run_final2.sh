#!/usr/bin/env bash
# final2 = final + #33710 (qwen4exp SIGMOID->SCALE->hc_post fusion).
# #33710 and #33288 edit the same match_pattern list; resolved by hand below.
set -u
ROOT=/var/home/fine/llama-swap/bench/direct
SRC=$ROOT/src
PATCHES=$ROOT/patches
LOG=$ROOT/results/final2.log
APPLIED=$ROOT/results/final2-applied.txt
SUMMARY=$ROOT/results/final2-summary.txt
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
)

NAME=final2
DIR=$SRC/llama-$NAME
echo
echo "=== final2 start $(date -Is) ==="

while pgrep -f '[r]un_final.sh' >/dev/null 2>&1; do sleep 20; done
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
# #33710's last hunk no longer matches after #33288 added its own pattern to
# the same OR-chain. Patch left a .rej; apply that one hunk by hand.
if [ -f ggml/src/ggml-vulkan/ggml-vulkan.cpp.rej ]; then
  python3 - <<'PY'
import io, sys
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
  echo "=== final2 $(date -Is) ==="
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

bench final2-64k --ctx 131072 --ckpt 8 --cache-ram 512 --no-warmup \
  --depth 65536 --cold 67000 --reps 3 --cold-reps 1 --ctk q8_0 --ctv q8_0
bench final2-128k --ctx 178688 --ckpt 8 --cache-ram 512 --no-warmup \
  --depth 131072 --cold 131072 --reps 2 --cold-reps 1 --ctk q8_0 --ctv q8_0

{
  echo "=== final2 summary $(date -Is) ==="
  cat "$APPLIED" 2>/dev/null
  echo
  python3 analyze.py --base patch-stock-64k \
    | grep -E 'final2|final-64k|combined-64k|patch-stock-64k' || true
  echo
  python3 analyze.py --base patch-stock-128k \
    | grep -E 'final2|final-128k|combined-128k|patch-stock-128k' || true
} >"$SUMMARY" 2>&1

echo "=== final2 done $(date -Is) ==="
