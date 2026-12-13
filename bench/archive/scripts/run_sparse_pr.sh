#!/usr/bin/env bash
# Everything the sparse PR needs, on the PR branch's own tree.
#
#  1. build llama-server / llama-bench / llama-perplexity / test-backend-ops
#  2. test-backend-ops FA (includes the three new sparse cases)
#  3. llama-bench sparse on/off across depth (upstream's tool; it has no --ple,
#     so this also tests whether Qwen4 loads without the engram shard)
#
# NOTE: every arm must pass `-lm mmap -lzm on`. The Vulkan backend reports
# mmap_support=false on this iGPU (ggml-vulkan.cpp:17746), so llama-bench's
# default `-lm auto` silently falls back to no-mmap and reads the 20 GB model
# plus the 21.7 GB engram into anonymous RAM -> OOM-killed in ~20 s. The server
# path survives only because prefill_ab.py passes `-lzm on`.
#  4. llama-perplexity 4 chunks (16K tokens) sparse on/off
#  5. full-vocab JSD, same binary, env-toggled
set -u
ROOT=/var/home/fine/llama-swap/bench/direct
T=$ROOT/src/llama-sparse-pr
B=$T/build-pr/bin
LOG=$ROOT/results/sparse-pr.log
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
MODEL=/var/home/fine/gitclones/llama.cpp/models/Qwen4-35B-A3B-IQ4_XS.gguf
PLE=/var/home/fine/gitclones/llama.cpp/models/Qwen4-35B-A3B-engram-Q8_0.gguf

cleanup() { pkill -f 'llama-server.*--port 18080' >/dev/null 2>&1 || true; sleep 3; }

echo
echo "=== sparse-pr validation start $(date -Is) ==="
while systemctl --user is-active bench-after >/dev/null 2>&1 || \
      systemctl --user is-active bench-niah >/dev/null 2>&1 || \
      pgrep -f '[p]refill_ab.py --label' >/dev/null 2>&1; do sleep 20; done

echo "--- build $(date -Is)"
if ! cmake -S "$T" -B "$T/build-pr" "${CMAKE_ARGS[@]}" >>"$LOG" 2>&1 \
   || ! cmake --build "$T/build-pr" -j16 >>"$LOG" 2>&1; then
  echo "BUILD FAILED"; exit 1
fi
echo "build OK"

# --- 2. operator tests -------------------------------------------------------
echo; echo "--- test-backend-ops FA $(date -Is)"
timeout 1800 "$B/test-backend-ops" -o FLASH_ATTN_EXT -b Vulkan0 2>&1 | tail -12

# --- 3a. llama-bench, sparse on/off across depth (ub 2048, as in the issue) ---
echo; echo "--- llama-bench on/off by depth $(date -Is)"
for d in 8192 16384 32768 65536; do
  for arm in off on; do
    cleanup
    if [ "$arm" = on ]; then unset GGML_VK_FA_SPARSE_PREFILL_DISABLE; else export GGML_VK_FA_SPARSE_PREFILL_DISABLE=1; fi
    echo "### bench $arm depth=$d"
    timeout 600 "$B/llama-bench" -m "$MODEL" --ple "$PLE" -ngl 999 -fa 1 -r 2 \
      -p 2048 -n 0 -ub 2048 -d "$d" -lm mmap -lzm on \
      -ot per_layer_token_embd=CPU -o md 2>&1 | tail -4
  done
done
unset GGML_VK_FA_SPARSE_PREFILL_DISABLE

# --- 3b. break-even curve: force sparse below its default threshold ----------
# GGML_VK_FA_SPARSE_PREFILL_RATIO=0 makes the gate KV >= max(4096, 0) = 4096,
# so sparse can be forced from 4k upward. This is the data the issue asks for:
# whether the 6x factor should be per device class.
echo; echo "--- break-even curve (forced sparse vs dense) $(date -Is)"
for d in 4096 6144 8192 12288 18432; do
  for arm in dense forced; do
    cleanup
    if [ "$arm" = forced ]; then
      unset GGML_VK_FA_SPARSE_PREFILL_DISABLE
      export GGML_VK_FA_SPARSE_PREFILL_RATIO=0
    else
      export GGML_VK_FA_SPARSE_PREFILL_DISABLE=1
      unset GGML_VK_FA_SPARSE_PREFILL_RATIO
    fi
    echo "### breakeven $arm depth=$d"
    timeout 600 "$B/llama-bench" -m "$MODEL" --ple "$PLE" -ngl 999 -fa 1 -r 2 \
      -p 2048 -n 0 -ub 2048 -d "$d" -lm mmap -lzm on \
      -ot per_layer_token_embd=CPU -o md 2>&1 | tail -4
  done
done
unset GGML_VK_FA_SPARSE_PREFILL_DISABLE GGML_VK_FA_SPARSE_PREFILL_RATIO

# --- 4. perplexity, 4 chunks -------------------------------------------------
echo; echo "--- perplexity 4 chunks $(date -Is)"
for arm in off on; do
  cleanup
  if [ "$arm" = on ]; then unset GGML_VK_FA_SPARSE_PREFILL_DISABLE; else export GGML_VK_FA_SPARSE_PREFILL_DISABLE=1; fi
  echo "### ppl $arm"
  timeout 900 "$B/llama-perplexity" -m "$MODEL" --ple "$PLE" \
    -f "$ROOT/results/ppl-sample.txt" -c 4096 --chunks 4 -fa on -ngl 999 -t 7 \
    -ctk q8_0 -ctv q8_0 -lm mmap -lzm on \
    -ot per_layer_token_embd=CPU 2>&1 | grep -E 'Final estimate|error' | tail -2
done
unset GGML_VK_FA_SPARSE_PREFILL_DISABLE

# --- 5. upstream KLD (sparse on vs off) --------------------------------------
echo; echo "--- upstream KLD (sparse on vs off) $(date -Is)"
cleanup
bash "$ROOT/kld_upstream.sh" --base "$B/llama-perplexity" --test "$B/llama-perplexity" \
  --env-test "GGML_VK_FA_SPARSE_PREFILL_DISABLE=1" --tag sparse-pr \
  --ctx 512 --chunks 4 --force || echo "KLD FAILED"
cleanup

echo "=== sparse-pr validation done $(date -Is) ==="