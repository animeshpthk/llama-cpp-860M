#!/usr/bin/env bash
# KV transpose generalisation: #30738's q4_0 dequant+transpose extended to
# q4_1 / q5_0 / q5_1 / iq4_nl.
#
# Before: iq4_nl and q5_1 KV run at the old direct-quant speed (~138/142 t/s vs
# q4_0's 238) because no transposed pipeline exists for them. If this works they
# should reach q4_0-class speed, which makes iq4_nl (same 18 B/block, better
# quality) a free upgrade for the long-context arm.
set -u
ROOT=/var/home/fine/llama-swap/bench/direct
T=$ROOT/src/llama-kvgen
B=$T/build-kvgen/bin
LOG=$ROOT/results/kvgen.log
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

echo
echo "=== kvgen start $(date -Is) ==="
while systemctl --user is-active bench-sparsepr2 >/dev/null 2>&1 || \
      systemctl --user is-active bench-after >/dev/null 2>&1 || \
      pgrep -f '[p]refill_ab.py --label' >/dev/null 2>&1; do sleep 20; done

echo "--- build $(date -Is)"
if ! cmake -S "$T" -B "$T/build-kvgen" "${CMAKE_ARGS[@]}" >>"$LOG" 2>&1 \
   || ! cmake --build "$T/build-kvgen" -j16 >>"$LOG" 2>&1; then
  echo "BUILD FAILED"; exit 1
fi
echo "build OK"

echo; echo "--- test-backend-ops FA (new types) $(date -Is)"
timeout 2400 "$B/test-backend-ops" -o FLASH_ATTN_EXT -b Vulkan0 2>&1 | tail -10

echo; echo "--- prefill 64K by KV type $(date -Is)"
for kv in q8_0 q4_0 iq4_nl q5_1 q4_1 q5_0; do
  cleanup
  echo "### kv=$kv"
  LLAMA_SERVER_BIN="$B/llama-server" python3 prefill_ab.py --label "kvgen-$kv-64k" \
    --ctx 131072 --ckpt 8 --cache-ram 512 --no-warmup \
    --depth 65536 --reps 2 --cold-reps 0 --ctk "$kv" --ctv "$kv" \
    || echo "ARM FAIL: $kv"
done
cleanup

{
  echo
  echo "=== kvgen summary $(date -Is) ==="
  python3 - <<'PY'
import json, statistics as st
rows = [json.loads(l) for l in open("/var/home/fine/llama-swap/bench/direct/results/runs.jsonl")]
rows = [r for r in rows if str(r.get("label", "")).startswith("kvgen-")]
by = {}
for r in rows:
    by.setdefault(r["ctk"], []).append(r["pp"])
for kv, v in by.items():
    print(f"  {kv:8s} n={len(v)} pp={st.median(v):6.1f}")
PY
} | tee -a "$ROOT/results/kvgen-summary.txt"

echo "=== kvgen done $(date -Is) ==="