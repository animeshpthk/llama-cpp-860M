#!/usr/bin/env bash
# Decode-side scan: keeper vs keeper + #33286 (unary/mul scheduling) + #33488
# (mul_mat_vecq uniform trip count). Both claim tg gains with pp neutral.
set -u
ROOT=/var/home/fine/llama-swap/bench/direct
SRC=$ROOT/src
PATCHES=$ROOT/patches
LOG=$ROOT/results/decode-extra.log
SUMMARY=$ROOT/results/decode-extra-summary.txt
cd "$ROOT"
exec >>"$LOG" 2>&1

export PATH="/home/linuxbrew/.linuxbrew/bin:$PATH"
CMAKE_ARGS=(
  -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_VULKAN=ON -DGGML_NATIVE=ON
  -DLLAMA_BUILD_SERVER=ON -DLLAMA_CURL=OFF
  -DVulkan_INCLUDE_DIR=/home/linuxbrew/.linuxbrew/include
  -DVulkan_LIBRARY=/usr/lib64/libvulkan.so.1
  -DVulkan_GLSLC_EXECUTABLE=/home/linuxbrew/.linuxbrew/bin/glslc
)

echo
echo "=== decode extra start $(date -Is) ==="
KEEPER=$SRC/llama-keeper/build-keeper/bin/llama-server
[ -x "$KEEPER" ] || { echo "keeper missing"; exit 1; }

cleanup_gpu() {
  pkill -f '[l]lama-server.*--port 18080' >/dev/null 2>&1 || true
  sleep 3
}
decode() {
  local label=$1 bin=$2
  shift 2
  echo; echo "### decode $label $(date -Is)"
  cleanup_gpu
  python3 decode_bench.py --label "$label" --bin "$bin" "$@" || echo "ARM FAIL: $label"
  cleanup_gpu
}

# Baseline tg at a short and a long depth.
decode dec-keeper-4k   "$KEEPER" --ctx 65536  --depth 4096  --gen 128
decode dec-keeper-64k  "$KEEPER" --ctx 131072 --depth 65536 --gen 128

# Build the decode-patched variant on top of the keeper tree.
for p in p33286 p33488; do
  curl -fsSL -o "$PATCHES/$p.diff" "https://github.com/ggml-org/llama.cpp/pull/${p#p}.diff" 2>/dev/null || true
done
K2=$SRC/llama-keeper2
rm -rf "$K2"; mkdir -p "$K2"
tar -C "$SRC/llama-keeper" --exclude='./build-*' -cf - . | tar -C "$K2" -xf -
cd "$K2"
APPLIED=()
for p in p33286 p33488; do
  if [ -s "$PATCHES/$p.diff" ] && patch -p1 --dry-run --batch --forward < "$PATCHES/$p.diff" >/dev/null 2>&1; then
    patch -p1 --batch --forward < "$PATCHES/$p.diff" >>"$LOG" 2>&1
    APPLIED+=("$p")
  else
    echo "SKIP $p"
  fi
done
find . -name '*.orig' -delete; find . -name '*.rej' -delete
echo "keeper2 applied: ${APPLIED[*]:-none}"

if cmake -S . -B build-keeper2 "${CMAKE_ARGS[@]}" >>"$LOG" 2>&1 \
   && cmake --build build-keeper2 -j16 >>"$LOG" 2>&1; then
  K2BIN=$K2/build-keeper2/bin/llama-server
  if [ -x "$K2BIN" ]; then
    cd "$ROOT"
    decode dec-keeper2-4k  "$K2BIN" --ctx 65536  --depth 4096  --gen 128
    decode dec-keeper2-64k "$K2BIN" --ctx 131072 --depth 65536 --gen 128
  fi
else
  echo "keeper2 build failed"
fi

{
  echo "=== decode extra summary $(date -Is) ==="
  echo "keeper:  $KEEPER"
  echo "keeper2: ${K2BIN:-none} (applied ${APPLIED[*]:-none})"
  python3 - <<'PY'
import json
rows = [json.loads(l) for l in open("/var/home/fine/llama-swap/bench/direct/results/decode.jsonl")]
for r in rows:
    if str(r.get("label", "")).startswith("dec-"):
        print(f"{r['label']:18s} depth={r['depth']:6d} pp={r.get('pp') or 0:7.1f} tg={r.get('tg') or 0:6.2f}")
PY
} >"$SUMMARY" 2>&1

echo "=== decode extra done $(date -Is) ==="
