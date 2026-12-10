#!/usr/bin/env bash
# The base prefill arm aborted: the stray fa-sg32 build (16 threads) pushed
# MemAvailable under the 900 MiB watchdog floor. Re-run it clean, then hand over
# to the FA subgroup test.
set -u
ROOT=/var/home/fine/llama-swap/bench/direct; cd "$ROOT"
BASE=$ROOT/src/llama-base-new/build-base/bin/llama-server
echo "=== after-rebase start $(date -Is) ==="
while systemctl --user is-active bench-rebase-check >/dev/null 2>&1; do sleep 20; done
pkill -f 'llama-server.*--port 18080' >/dev/null 2>&1 || true; sleep 3
echo "--- clean base arm $(date -Is)"
LLAMA_SERVER_BIN="$BASE" python3 prefill_ab.py --label rebase-base-64k-clean \
  --ctx 131072 --ckpt 8 --cache-ram 512 --no-warmup \
  --depth 65536 --reps 2 --cold-reps 1 --ctk q8_0 --ctv q8_0 || echo "ARM FAIL base-clean"
pkill -f 'llama-server.*--port 18080' >/dev/null 2>&1 || true; sleep 3
exec "$ROOT/run_fa_sg32.sh"
