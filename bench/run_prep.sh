#!/usr/bin/env bash
# 14:30 pre-build: fetch master and compile the ROCm/HIP server ahead of the
# 15:30 benchmark window. CPU only, no GPU allocation, no LLM turn.
set -u
ROOT=/var/home/fine/llama-swap/bench/direct
SRC=$ROOT/src/llama-master
BUILD=$SRC/build-hip
LOG=$ROOT/results/hip-prep.log
DONE=$ROOT/results/hip-prep.DONE
MASTER=98c7da373
cd "$ROOT"
exec >>"$LOG" 2>&1

echo
echo "=== hip prep start $(date -Is) profile=$(cat /sys/firmware/acpi/platform_profile 2>/dev/null) ==="
rm -f "$DONE"

exec 9>"$ROOT/results/hip-prep.lock"
if ! flock -n 9; then
  echo "prep already running; exiting"
  exit 0
fi

# Don't touch the GPU: if anything is still running, wait it out.
while pgrep -f '[l]lama-server.*--port 18080' >/dev/null 2>&1 \
   || pgrep -f '[p]refill_ab.py --label' >/dev/null 2>&1; do
  sleep 60
done

if [ ! -d "$SRC/src" ]; then
  echo "--- fetching master $MASTER ---"
  rm -rf "$SRC"; mkdir -p "$SRC"
  for attempt in 1 2 3; do
    if curl -fsSL --retry 2 -o /tmp/llama-master.tar.gz \
        "https://github.com/ggml-org/llama.cpp/archive/$MASTER.tar.gz"; then
      break
    fi
    echo "fetch attempt $attempt failed"; sleep 30
  done
  tar -xzf /tmp/llama-master.tar.gz -C "$SRC" --strip-components=1 || { echo "EXTRACT FAIL"; exit 1; }
fi

chmod +x "$ROOT/run_hip_inner.sh" 2>/dev/null || true

# Build inside steambox (ROCm 10.2). nice so an active desktop stays responsive.
timeout 5400 distrobox enter steambox -- bash -lc "
  cd '$ROOT'
  export PATH=/opt/rocm/bin:\$PATH
  nice -n 5 cmake -S '$SRC' -B '$BUILD' \
    -DCMAKE_BUILD_TYPE=Release -DGGML_HIP=ON -DGGML_VULKAN=OFF \
    -DAMDGPU_TARGETS=gfx1152 -DGPU_TARGETS=gfx1152 \
    -DLLAMA_BUILD_SERVER=ON -DLLAMA_CURL=OFF >'$LOG' 2>&1 || exit 1
  nice -n 5 cmake --build '$BUILD' -j12 >>'$LOG' 2>&1 || exit 1
  test -x '$BUILD/bin/llama-server'
"
rc=$?
if [ "$rc" -eq 0 ]; then
  echo "=== hip prep OK $(date -Is) ==="
  date -Is >"$DONE"
else
  echo "=== hip prep FAIL rc=$rc $(date -Is) ==="
fi
