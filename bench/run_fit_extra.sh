#!/usr/bin/env bash
# --fit on UMA: compare keeper vs keeper + #34080 (host buffers counted against
# iGPU free memory). Probe what ctx fit picks, then bench at 64K depth.
set -u
ROOT=/var/home/fine/llama-swap/bench/direct
SRC=$ROOT/src
PATCHES=$ROOT/patches
LOG=$ROOT/results/fit-extra.log
SUMMARY=$ROOT/results/fit-extra-summary.txt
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
echo "=== fit extra start $(date -Is) ==="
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

# Baseline fit behaviour.
run fitbase-1024 "$KEEPER" --fit-auto --fit-target 1024 --ctx 4096 --probe-only
run fitbase-2048 "$KEEPER" --fit-auto --fit-target 2048 --ctx 4096 --probe-only

FIX=$SRC/llama-keeper-fit
echo; echo "### building keeper-fit (+#34080) $(date -Is)"
rm -rf "$FIX"; mkdir -p "$FIX"
tar -C "$SRC/llama-keeper" --exclude='./build-*' -cf - . | tar -C "$FIX" -xf -
cd "$FIX"
if patch -p1 --dry-run --batch --forward < "$PATCHES/p34080.diff" >/dev/null 2>&1; then
  patch -p1 --batch --forward < "$PATCHES/p34080.diff" >>"$LOG" 2>&1
  find . -name '*.orig' -delete; find . -name '*.rej' -delete
  if cmake -S . -B build-fit "${CMAKE_ARGS[@]}" >>"$LOG" 2>&1 \
     && cmake --build build-fit -j16 >>"$LOG" 2>&1; then
    FITBIN=$FIX/build-fit/bin/llama-server
  fi
else
  echo "SKIP p34080"
fi
cd "$ROOT"

if [ -n "${FITBIN:-}" ] && [ -x "$FITBIN" ]; then
  run fit34080-1024 "$FITBIN" --fit-auto --fit-target 1024 --ctx 4096 --probe-only
  run fit34080-2048 "$FITBIN" --fit-auto --fit-target 2048 --ctx 4096 --probe-only
  run fit34080-64k  "$FITBIN" --fit-auto --fit-target 1024 --ctx 4096 \
    --depth 65536 --cold 0 --reps 1 --cold-reps 0 --ckpt 8 --cache-ram 512 \
    --no-warmup --ctk q8_0 --ctv q8_0
  run fitbase-64k "$KEEPER" --fit-auto --fit-target 1024 --ctx 4096 \
    --depth 65536 --cold 0 --reps 1 --cold-reps 0 --ckpt 8 --cache-ram 512 \
    --no-warmup --ctk q8_0 --ctv q8_0
else
  echo "keeper-fit build failed"
fi

{
  echo "=== fit extra summary $(date -Is) ==="
  python3 - <<'PY'
import json
for f in ("probes.jsonl", "runs.jsonl"):
    p = "/var/home/fine/llama-swap/bench/direct/results/" + f
    try:
        rows = [json.loads(l) for l in open(p)]
    except FileNotFoundError:
        continue
    for r in rows:
        lab = str(r.get("label", ""))
        if lab.startswith("fitbase") or lab.startswith("fit34080"):
            if f == "probes.jsonl":
                print(f"{lab:16s} fit={r.get('fit_target')} n_ctx={r.get('server_ctx')} "
                      f"gtt={r.get('gtt_gib')} mem_avail={r.get('mem_avail_mib')}")
            elif str(r.get("kind", "")).startswith("append"):
                print(f"{lab:16s} {r.get('kind'):12s} pp={r.get('pp', 0):7.1f} "
                      f"ctx={r.get('ctx')} gtt={r.get('gtt_gib')}")
PY
} >"$SUMMARY" 2>&1

echo "=== fit extra done $(date -Is) ==="
