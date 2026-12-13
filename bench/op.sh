#!/usr/bin/env bash
# Canonical op-level runner (test-backend-ops perf). Fastest signal we have:
# a single kernel, deterministic shape, no model, no depth.
#
#   op.sh TAG BIN OP [--case "head_count=32,head_size=128,n_seq_tokens=512"] [--env K=V]...
#
# Use it before any e2e run; it resolves 5-10 % effects that e2e cannot see.

source "$(dirname "$0")/benchlib.sh"

tag=${1:-}; bin=${2:-}; op=${3:-}
[ -n "$op" ] || { sed -n '2,8p' "$0"; exit 2; }
shift 3 2>/dev/null || true
extra_env=(); case_sel=""
while [ $# -gt 0 ]; do
    case "$1" in --case) case_sel=$2; shift 2;; --env) extra_env+=("$2"); shift 2;;
        *) echo "unknown option $1" >&2; exit 2;; esac
done
[ -f "$bin" ] || die "no such binary: $bin"
dir=$(run_dir "$tag")
log=$dir/op-${op}$( [ -n "$case_sel" ] && echo "-$(echo "$case_sel" | tr ',=' '__')" ).log
args=(-o "$op" -b "$DEV")
[ -n "$case_sel" ] && args+=(-p "$case_sel")
run_guarded "$log" distrobox enter steambox -- env \
    LD_LIBRARY_PATH=/opt/rocm/lib PATH=/opt/rocm/bin:/usr/local/bin:/usr/bin:/bin \
    "${GUARD[@]}" env "${BASE_ENV[@]}" "${extra_env[@]}" timeout 600 \
    "$bin" perf "${args[@]}"
line=$(grep -m1 -E "$op\(" "$log" | sed -E 's/^ *//')
ms=$(echo "$line" | grep -oE '[0-9]+\.[0-9]+ us/run' | head -1)
echo "$tag $op ${case_sel:-default} sclk=$(sclk) -> ${ms:-FAIL}"
append_summary "$dir" "$tag" op "${op}${case_sel:+:$case_sel}" "$DEV" 1 "${ms:-0}" "-" \
    "$(basename "$bin")" "$(bin_sha "$bin")" "$(sclk)" ""
