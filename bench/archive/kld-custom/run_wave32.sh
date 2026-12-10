#!/usr/bin/env bash
# #34153 shader-only experiment on UMA.
#
# Why only the shader part:
#  - the wave32 tuning block in #34153 requires n_rows>=64 and hsk in {64,128},
#    and is gated to !uma. We never hit it: prefill uses coopmat1 FA at hsk=256,
#    and the scalar path is the decode path, which already asks for subgroup 32
#    (`n_rows < 4 ? 32 : ...`).
#  - the same PR also rewrites the scalar shader around exp2 instead of exp,
#    which is gated only on LOGIT_SOFTCAP==0. That DOES apply to us.
# So: measure exp2 on the decode path, and check it does not change numerics.
set -u
ROOT=/var/home/fine/llama-swap/bench/direct
SRC=$ROOT/src
PATCHES=$ROOT/patches
LOG=$ROOT/results/wave32.log
SUMMARY=$ROOT/results/wave32-summary.txt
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
echo "=== wave32/exp2 experiment start $(date -Is) ==="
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

EXP=$SRC/llama-keeper-exp2
echo; echo "### building keeper-exp2 $(date -Is)"
rm -rf "$EXP"; mkdir -p "$EXP"
tar -C "$SRC/llama-keeper" --exclude='./build-*' -cf - . | tar -C "$EXP" -xf -
cd "$EXP"
if patch -p1 --dry-run --batch --forward < "$PATCHES/p34153-shader.diff" >/dev/null 2>&1; then
  patch -p1 --batch --forward < "$PATCHES/p34153-shader.diff" >>"$LOG" 2>&1
  find . -name '*.orig' -delete; find . -name '*.rej' -delete
  if cmake -S . -B build-exp2 "${CMAKE_ARGS[@]}" >>"$LOG" 2>&1 \
     && cmake --build build-exp2 -j16 >>"$LOG" 2>&1; then
    EXPBIN=$EXP/build-exp2/bin/llama-server
  fi
else
  echo "SKIP p34153-shader"
fi
cd "$ROOT"

if [ -n "${EXPBIN:-}" ] && [ -x "$EXPBIN" ]; then
  # Same-session baseline and variant.
  decode dec-keeper-4k-b  "$KEEPER" --ctx 65536  --depth 4096  --gen 128
  decode dec-exp2-4k      "$EXPBIN" --ctx 65536  --depth 4096  --gen 128
  decode dec-keeper-64k-b "$KEEPER" --ctx 131072 --depth 65536 --gen 128
  decode dec-exp2-64k     "$EXPBIN" --ctx 131072 --depth 65536 --gen 128

  echo; echo "### KLD keeper vs exp2 (q8_0 both) $(date -Is)"
  cleanup_gpu
  python3 kld_corpus.py --tag exp2-vs-keeper \
    --bin-a "$KEEPER" --bin-b "$EXPBIN" \
    --a-ctk q8_0 --a-ctv q8_0 --b-ctk q8_0 --b-ctv q8_0 \
    --depth 16384 --ctx 65536 --offset 0 2>&1 | tee -a "$SUMMARY"
  cleanup_gpu
else
  echo "exp2 build failed"
fi

{
  echo "=== wave32/exp2 summary $(date -Is) ==="
  python3 - <<'PY'
import json
rows = [json.loads(l) for l in open("/var/home/fine/llama-swap/bench/direct/results/decode.jsonl")]
for r in rows:
    lab = str(r.get("label", ""))
    if lab.startswith("dec-keeper") or lab.startswith("dec-exp2"):
        print(f"{lab:18s} depth={r['depth']:6d} pp={r.get('pp') or 0:7.1f} tg={r.get('tg') or 0:6.2f}")
PY
} >"$SUMMARY" 2>&1

echo "=== wave32/exp2 experiment done $(date -Is) ==="
