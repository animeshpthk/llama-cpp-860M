#!/usr/bin/env bash
# Build the cold/warm HIP op microbenchmark against a ggml-hip build.
# Usage: [LLAMA_ROOT=...] [BIN_DIR=...] [OUT=...] bench/tools/build_op_sweep.sh
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/../.." && pwd)
if [ -z "${LLAMA_ROOT:-}" ]; then
    LLAMA_ROOT=$(python3 -c "import sys; sys.path.insert(0,'$REPO/bench'); import benv; print(benv.get_path('BENCH_SRC')/'llama-igpu')")
fi
BIN_DIR=${BIN_DIR:-$LLAMA_ROOT/build/bin}
OUT=${OUT:-$HERE/op_sweep_hip}
if [ ! -x /opt/rocm/bin/hipcc ]; then
    exec distrobox enter "${BENCH_CONTAINER:-steambox}" -- bash -lc \
        "export PATH=/opt/rocm/bin:\$PATH; LLAMA_ROOT='$LLAMA_ROOT' BIN_DIR='$BIN_DIR' OUT='$OUT' bash '$0'"
fi
export PATH=/opt/rocm/bin:$PATH
hipcc -O2 -std=gnu++17 --offload-arch="${AMDGPU_TARGETS:-gfx1152}" \
    -DGGML_USE_HIP -D__HIP_PLATFORM_AMD__=1 -D__HIP_ROCclr__=1 -DGGML_USE_HIPBLAS \
    -I"$LLAMA_ROOT/ggml/include" -I"$LLAMA_ROOT/ggml/src" -I"$LLAMA_ROOT/ggml/src/ggml-cuda" \
    "$HERE/op_sweep_hip.cpp" \
    -L"$BIN_DIR" -Wl,-rpath,"$BIN_DIR" -lggml-hip -lggml -lggml-base \
    -L/opt/rocm/lib -lamdhip64 -o "$OUT"
echo "built $OUT"
