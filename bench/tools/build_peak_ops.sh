#!/usr/bin/env bash
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=${LLAMA_ROOT:-/var/home/fine/llama-swap/bench/direct/src/llama-igpu}
OUT=${1:-$HERE/peak_ops}
g++ -O2 -std=c++17 -I "$ROOT/ggml/include" "$HERE/peak_ops.cpp" \
    -L "$ROOT/build/bin" -Wl,-rpath,"$ROOT/build/bin" \
    -lggml-vulkan -lggml -lggml-base -lggml-cpu -lm -pthread -o "$OUT"
echo "built $OUT"
