#!/usr/bin/env bash
# KV-type sweep with sparse prefill ON.
#
# The kvgen run measured the six KV types on a tree *without* the sparse-prefill
# patch (dense, ~208-212 t/s at 64K). This one uses `src/llama-keeper-kv`:
# keeper (7 patches, sparse on by default) + the q4_1/q5_0/q5_1/iq4_nl
# dequant+transpose extension. That gives the missing row of the matrix:
# KV type x sparse-on at 64K.
#
# Runs only after bench-night3 has exited, and only if there is time to finish
# before the 06:20 GPU stop. Build first, then one arm per KV type, 2 reps.
set -u
ROOT=/var/home/fine/llama-swap/bench/direct
T=${KV_TREE:-$ROOT/src/llama-keeper-kv}
B=${KV_BUILD:-$T/build-kvsparse}/bin
REPS=${KV_REPS:-2}
TAG=${KV_TAG:-kvsparse}
LOG=$ROOT/results/kvsparse.log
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
cleanup() { pkill -f 'llama-server.*--port 18080' >/dev/null 2>&1 || true; sleep 3; }
past() { [ "$(date +%H%M)" \> "$1" ]; }

echo
echo "=== kvsparse start $(date -Is) ==="
# defensive: never overlap the night queue
while systemctl --user is-active bench-night3 >/dev/null 2>&1; do sleep 30; done
if past 0540 && [ "${KVSPARSE_FORCE:-0}" != "1" ]; then
  echo "=== kvsparse SKIP: past 05:40 start cutoff $(date -Is) (set KVSPARSE_FORCE=1 to override) ==="
  exit 0
fi

echo "--- build $(date -Is)"
if ! cmake -S "$T" -B "$T/build-kvsparse" "${CMAKE_ARGS[@]}" >>"$LOG" 2>&1 \
   || ! cmake --build "$T/build-kvsparse" -j16 >>"$LOG" 2>&1; then
  echo "BUILD FAILED"; exit 1
fi
echo "build OK"
grep -q 'FA_SPARSE_PREFILL' "$T/ggml/src/ggml-vulkan/ggml-vulkan.cpp" \
  && echo "sparse prefill patch present" || echo "WARN: sparse prefill NOT present"

echo; echo "--- prefill 64K by KV type, sparse ON $(date -Is)"
for kv in q8_0 q4_0 iq4_nl q5_1 q4_1 q5_0; do
  if past 0620 && [ "${KVSPARSE_FORCE:-0}" != "1" ]; then echo "### skip $kv (past 06:20)"; continue; fi
  cleanup
  unset GGML_VK_FA_SPARSE_PREFILL_DISABLE GGML_VK_FA_SPARSE_PREFILL_RATIO
  echo "### kvsparse $kv"
  LLAMA_SERVER_BIN="$B/llama-server" timeout 900 python3 prefill_ab.py \
    --label "$TAG-$kv-64k" --ctx 131072 --ckpt 8 --cache-ram 512 \
    --no-warmup --depth 65536 --reps "$REPS" --cold-reps 0 --ctk "$kv" --ctv "$kv" \
    || echo "ARM FAIL: $kv"
done
cleanup

{
  echo
  echo "=== kvsparse summary $(date -Is) ==="
  python3 - <<'PY'
import json, os, statistics as st
tag = os.environ.get("KV_TAG", "kvsparse") + "-"
rows = [json.loads(l) for l in open("/var/home/fine/llama-swap/bench/direct/results/runs.jsonl")]
rows = [r for r in rows if str(r.get("label", "")).startswith(tag)]
by = {}
for r in rows:
    by.setdefault(r["ctk"], []).append(r["pp"])
for kv, v in by.items():
    print(f"  {kv:8s} n={len(v)} pp={st.median(v):6.1f}")
PY
} | tee -a "$ROOT/results/kvsparse-summary.txt"

echo "=== kvsparse done $(date -Is) ==="
