#!/usr/bin/env bash
# Build test-backend-ops with the sparse test cases and run the FA tests.
set -u
ROOT=/var/home/fine/llama-swap/bench/direct
T=$ROOT/src/llama-keeper-new
export PATH="/home/linuxbrew/.linuxbrew/bin:$PATH"
cd "$ROOT"
echo "=== backend-ops start $(date -Is) ==="
while systemctl --user is-active bench-fasg >/dev/null 2>&1 || \
      systemctl --user is-active bench-niah >/dev/null 2>&1 || \
      pgrep -f '[p]refill_ab.py --label' >/dev/null 2>&1; do sleep 20; done
pkill -f 'llama-server.*--port 18080' >/dev/null 2>&1 || true; sleep 3
cmake --build "$T/build-keeper" -j16 --target test-backend-ops 2>&1 | tail -3
BIN=$T/build-keeper/bin/test-backend-ops
[ -x "$BIN" ] || { echo "no test-backend-ops"; exit 1; }
echo "--- run FA tests $(date -Is)"
timeout 1800 "$BIN" -o FLASH_ATTN_EXT 2>&1 | tail -25
echo "=== backend-ops done $(date -Is) ==="
