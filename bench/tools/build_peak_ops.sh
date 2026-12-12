#!/usr/bin/env bash
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
BACKEND=${BACKEND:-vulkan}
if [ "$BACKEND" = hip ]; then
    ROOT=${LLAMA_ROOT:-/var/home/fine/llama-swap/bench/direct/src/llama-hip}
    OUT=${1:-$HERE/peak_ops_hip}
    DEF=-DPEAK_HIP
    LIBS="-lggml-hip -lggml -lggml-base"
else
    ROOT=${LLAMA_ROOT:-/var/home/fine/llama-swap/bench/direct/src/llama-igpu}
    OUT=${1:-$HERE/peak_ops}
    DEF=
    LIBS="-lggml-vulkan -lggml -lggml-base -lggml-cpu"
fi
BIN=${BIN_DIR:-$ROOT/build/bin}
${CXX:-g++} -O2 -std=c++17 $DEF -I "$ROOT/ggml/include" "$HERE/peak_ops.cpp" \
    -L "$BIN" -Wl,-rpath,"$BIN" \
    $LIBS -lm -pthread -o "$OUT"
echo "built $OUT"
