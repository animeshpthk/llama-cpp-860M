#!/usr/bin/env bash
# Wait for the deep positive control, then run the standard-scale measurement.
set -u
while pgrep -f 'pos-control-deep' >/dev/null 2>&1; do sleep 20; done
sleep 5
exec /var/home/fine/llama-swap/bench/direct/run_kld_std.sh
