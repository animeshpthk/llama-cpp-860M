#!/usr/bin/env bash
# Tuning #1: force subgroup 32 on the FA coopmat1 pipeline.
#
# RADV reports subgroup 64 on gfx1152, so FA is built wave64 while MMQ runs
# wave32 (subgroup_min_size<=32 -> 32). On a wave32-native part ACO has to split
# every 16x16x16 WMMA across two waves.
#
# The patch is env-gated (GGML_VK_FA_SG32=1), so both arms are the SAME binary:
# no cross-build noise. The env reaches the server through the harness because
# prefill_ab/kld_upstream spawn it as a child.
set -u
ROOT=/var/home/fine/llama-swap/bench/direct
SRC=$ROOT/src
NEW=$SRC/llama-keeper-new/build-keeper/bin/llama-server
FA=$SRC/llama-fasg
BIN=$FA/build-fasg/bin/llama-server
BIN_PPL=$(dirname "$BIN")/llama-perplexity
cd "$ROOT"

export PATH="/home/linuxbrew/.linuxbrew/bin:$PATH"
CMAKE_ARGS=(
  -G Ninja -DCMAKE_BUILD_TYPE=Release
  -DGGML_VULKAN=ON -DGGML_NATIVE=ON -DLLAMA_BUILD_SERVER=ON -DLLAMA_CURL=OFF
  -DVulkan_INCLUDE_DIR=/home/linuxbrew/.linuxbrew/include
  -DVulkan_LIBRARY=/usr/lib64/libvulkan.so.1
  -DVulkan_GLSLC_EXECUTABLE=/home/linuxbrew/.linuxbrew/bin/glslc
)

cleanup() { pkill -f 'llama-server.*--port 18080' >/dev/null 2>&1 || true; sleep 3; }

echo "=== fa-sg32 start $(date -Is) ==="
# Wait on the unit, not on pgrep: between benchmark arms there is a window with
# no prefill_ab process, and a build started there would compete with the next
# arm and corrupt it.
while systemctl --user is-active bench-rebase-check >/dev/null 2>&1 || \
      systemctl --user is-active bench-rebase-check2 >/dev/null 2>&1; do
  sleep 20
done
while pgrep -f '[p]refill_ab.py --label' >/dev/null 2>&1 || \
      pgrep -f '[d]ecode_bench.py' >/dev/null 2>&1 || \
      pgrep -f 'llama-server.*--port 18080' >/dev/null 2>&1; do
  sleep 20
done

# --- build -------------------------------------------------------------------
rm -rf "$FA"; mkdir -p "$FA"
tar -C "$SRC/llama-keeper-new" --exclude='./build-*' -cf - . | tar -C "$FA" -xf -
python3 "$ROOT/apply_fa_sg32.py" "$FA" || exit 1
if ! cmake -S "$FA" -B "$FA/build-fasg" "${CMAKE_ARGS[@]}" \
     || ! cmake --build "$FA/build-fasg" -j16; then
  echo "=== fa-sg32 BUILD FAILED $(date -Is) ==="
  exit 1
fi
echo "=== fa-sg32 build OK $(date -Is) ==="

pf() {
  local label=$1 ctx=$2 depth=$3 reps=$4
  echo; echo "### $label $(date -Is)"
  cleanup
  LLAMA_SERVER_BIN="$BIN" python3 prefill_ab.py --label "$label" \
    --ctx "$ctx" --ckpt 8 --cache-ram 512 --no-warmup \
    --depth "$depth" --reps "$reps" --cold-reps 0 --ctk q8_0 --ctv q8_0 \
    || echo "ARM FAIL: $label"
  cleanup
}

# --- prefill 64K, balanced (off/on/on/off) -----------------------------------
unset GGML_VK_FA_SG32
pf sg32-off-1 131072 65536 2
export GGML_VK_FA_SG32=1
pf sg32-on-1  131072 65536 2
pf sg32-on-2  131072 65536 2
unset GGML_VK_FA_SG32
pf sg32-off-2 131072 65536 2

# --- prefill 128K, one arm each ---------------------------------------------
pf sg32-off-128k 178688 131072 1
export GGML_VK_FA_SG32=1
pf sg32-on-128k  178688 131072 1
unset GGML_VK_FA_SG32

# --- quality: same binary, env off vs on ------------------------------------
echo; echo "### kld gate sg32 $(date -Is)"
cleanup
bash "$ROOT/kld_upstream.sh" --base "$BIN_PPL" --test "$BIN_PPL" \
  --env-test "GGML_VK_FA_SG32=1" --tag sg32 --ctx 512 --chunks 4 --force \
  || echo "KLD FAILED"
cleanup

{
  echo
  echo "=== fa-sg32 summary $(date -Is) ==="
  python3 - <<'PY'
import json, statistics as st
rows = []
for line in open("/var/home/fine/llama-swap/bench/direct/results/runs.jsonl"):
    r = json.loads(line)
    if str(r.get("label", "")).startswith("sg32-"):
        rows.append(r)
for r in rows:
    print(f"  {r['label']:18s} {r['kind']:12s} pp={r['pp']:6.1f} temp={r.get('temp_c')}")
for depth in (65536, 131072):
    off = [r["pp"] for r in rows if "off" in r["label"] and r["depth"] == depth]
    on  = [r["pp"] for r in rows if "-on-" in r["label"] and r["depth"] == depth]
    if off and on:
        print(f"  depth {depth:6d}: off {st.median(off):.1f} (n={len(off)})  "
              f"on {st.median(on):.1f} (n={len(on)})  "
              f"delta {100*(st.median(on)/st.median(off)-1):+.2f}%")
PY
} | tee -a "$ROOT/results/fa-sg32.txt"

echo "=== fa-sg32 done $(date -Is) ==="