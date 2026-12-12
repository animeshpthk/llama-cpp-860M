#!/usr/bin/env bash
# NIAH at depth, sparse on vs off, same binary. The numeric gate cannot see
# long-context damage on this model (q4-vs-q8 KV is itself at the noise floor),
# so this is the only real check that sparse keeps the context.
set -u
ROOT=/var/home/fine/llama-swap/bench/direct; cd "$ROOT"
BIN=$ROOT/src/llama-keeper-new/build-keeper/bin/llama-server
echo "=== niah start $(date -Is) ==="
while systemctl --user is-active bench-fasg >/dev/null 2>&1 || \
      systemctl --user is-active bench-after >/dev/null 2>&1; do sleep 20; done
pkill -f 'llama-server.*--port 18080' >/dev/null 2>&1 || true; sleep 3

echo "--- sparse ON $(date -Is)"
python3 quality_tasks.py --label niah-sparse-on --bin "$BIN" \
  --only niah --scale lite --ctx 131072 2>&1 | tail -12
pkill -f 'llama-server.*--port 18080' >/dev/null 2>&1 || true; sleep 3

echo "--- sparse OFF $(date -Is)"
export GGML_VK_FA_SPARSE_PREFILL_DISABLE=1
python3 quality_tasks.py --label niah-sparse-off --bin "$BIN" \
  --only niah --scale lite --ctx 131072 2>&1 | tail -12
unset GGML_VK_FA_SPARSE_PREFILL_DISABLE
pkill -f 'llama-server.*--port 18080' >/dev/null 2>&1 || true

echo "=== niah done $(date -Is) ==="
