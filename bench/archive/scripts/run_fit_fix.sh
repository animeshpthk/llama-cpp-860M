#!/usr/bin/env bash
# Fit accuracy after #34080: quantify the residual, and test the loud-failure fix.
#
# #34080 is not adopted: on RADV/UMA it subtracts page-cache mmaps and the
# already-counted Vulkan host allocations from the device budget, so every
# target collapses to the minimum context while reporting success.
#
# This script does two things:
#   1. sweeps --fit-target on the upstream fit to measure how far it misses
#      its own target (the accuracy question, i.e. can it be improved at all);
#   2. builds keeper + "silent clamp -> hard error" and checks that a budget
#      which cannot fit now fails loudly instead of handing back 4096 tokens.
set -u
ROOT=/var/home/fine/llama-swap/bench/direct
SRC=$ROOT/src
LOG=$ROOT/results/fit-fix.log
SUMMARY=$ROOT/results/fit-fix-summary.txt
NAME=fitfix
DIR=$SRC/llama-$NAME
cd "$ROOT"
exec >>"$LOG" 2>&1

export PATH="/home/linuxbrew/.linuxbrew/bin:$PATH"
CMAKE_ARGS=(
  -G Ninja
  -DCMAKE_BUILD_TYPE=Release
  -DGGML_VULKAN=ON -DGGML_NATIVE=ON
  -DLLAMA_BUILD_SERVER=ON -DLLAMA_CURL=OFF
  -DVulkan_INCLUDE_DIR=/home/linuxbrew/.linuxbrew/include
  -DVulkan_LIBRARY=/usr/lib64/libvulkan.so.1
  -DVulkan_GLSLC_EXECUTABLE=/home/linuxbrew/.linuxbrew/bin/glslc
)

echo
echo "=== fit fix start $(date -Is) ==="
while pgrep -f '[p]refill_ab.py --label' >/dev/null 2>&1 || \
      pgrep -f '[l]lama-server.*--port 18080' >/dev/null 2>&1; do
  sleep 20
done

KEEPER=$SRC/llama-keeper/build-keeper/bin/llama-server
[ -x "$KEEPER" ] || { echo "keeper missing"; exit 1; }

cleanup_gpu() {
  pkill -f '[l]lama-server.*--port 18080' >/dev/null 2>&1 || true
  sleep 3
}
run() {
  local label=$1 bin=$2
  shift 2
  echo; echo "### $label $(date -Is)"
  cleanup_gpu
  LLAMA_SERVER_BIN="$bin" python3 prefill_ab.py --label "$label" "$@" \
    || echo "ARM FAIL: $label"
  cleanup_gpu
}

# --- 1. how close is upstream to its own target? ------------------------------
for t in 512 1024 2048 3072; do
  run "fitsweep-$t" "$KEEPER" --fit-auto --fit-target "$t" --ctx 4096 --probe-only
done

# --- 2. build keeper + loud failure -----------------------------------------
echo; echo "### building $NAME $(date -Is)"
rm -rf "$DIR"; mkdir -p "$DIR"
tar -C "$SRC/llama-keeper" --exclude='./build-*' -cf - . | tar -C "$DIR" -xf -
cd "$DIR"
python3 "$ROOT/apply_fit_fix.py" "$DIR" || { echo "fit-fix patch failed"; exit 1; }
FIXBIN=""
if cmake -S . -B build-$NAME "${CMAKE_ARGS[@]}" >>"$LOG" 2>&1 \
   && cmake --build build-$NAME -j16 >>"$LOG" 2>&1; then
  FIXBIN=$DIR/build-$NAME/bin/llama-server
fi
cd "$ROOT"

if [ -n "$FIXBIN" ] && [ -x "$FIXBIN" ]; then
  # Same budget as the broken arm: must abort, not return 4096.
  run fitfix-1024 "$FIXBIN" --fit-auto --fit-target 1024 --ctx 4096 --probe-only
  run fitfix-2048 "$FIXBIN" --fit-auto --fit-target 2048 --ctx 4096 --probe-only
  # And a real arm at 64K, to prove the fit that does succeed is usable.
  run fitfix-64k "$FIXBIN" --fit-auto --fit-target 1024 --ctx 4096 \
    --depth 65536 --cold 0 --reps 1 --cold-reps 0 --ckpt 8 --cache-ram 512 \
    --no-warmup --ctk q8_0 --ctv q8_0
else
  echo "FITFIX BUILD FAILED"
fi

{
  echo "=== fit fix summary $(date -Is) ==="
  python3 - <<'PY'
import json
path = "/var/home/fine/llama-swap/bench/direct/results/probes.jsonl"
rows = []
for line in open(path):
    r = json.loads(line)
    if str(r.get("label", "")).startswith(("fitsweep-", "fitfix-", "fitbase-")):
        rows.append(r)
print(f"{'arm':18s} {'target':>7s} {'ctx':>8s} {'gtt':>7s} {'headroom':>9s} {'avail':>7s}")
for r in rows[-14:]:
    gtt = r.get("gtt_gib") or 0
    print(f"{r['label']:18s} {str(r.get('fit_target')):>7s} "
          f"{str(r.get('server_ctx')):>8s} {gtt:>7.2f} {22.35 - gtt:>9.2f} "
          f"{(r.get('mem_avail_mib') or 0):>7.0f}")
PY
} | tee -a "$SUMMARY"

echo "=== fit fix done $(date -Is) ==="