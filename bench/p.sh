#!/usr/bin/env bash
# Canonical profiled runner: rocprofv3 kernel trace + ubatch binning.
#
#   p.sh TAG BIN DEPTH [--pp N] [--qsa N] [--tokens N]
#
# Refuses any depth > 16384: a 64K trace hard-crashed this host on 2026-12-12.
# Attribution at depth therefore comes from e2e subtraction, not from here.
# The analysis is bench/tools/trace_bins.py (bins by ubatch, so one run yields
# 36 depths with no cross-run drift -- do not window a trace by time instead).

source "$(dirname "$0")/benchlib.sh"

tag=${1:-}; bin=${2:-}; depth=${3:-$DEPTH_DEFAULT}
[ -n "$tag" ] && [ -n "$bin" ] || { sed -n '2,11p' "$0"; exit 2; }
shift 3 2>/dev/null || true
pp=$PP; qsa=11; tokens=512
while [ $# -gt 0 ]; do
    case "$1" in
        --pp) pp=$2; shift 2;; --qsa) qsa=$2; shift 2;; --tokens) tokens=$2; shift 2;;
        *) echo "unknown option $1" >&2; exit 2;;
    esac
done
[ -f "$bin" ] || die "no such binary: $bin"
if [ "$depth" -gt 16384 ]; then
    die "REFUSING a trace at d=$depth: >16384 crashed the host on 2026-12-12"
fi

dir=$(run_dir "$tag")
pref=$dir/trace-pp${pp}@d${depth}
rm -f "${pref}"*.csv
run_guarded "$dir/trace-pp${pp}@d${depth}.log" distrobox enter steambox -- env \
    LD_LIBRARY_PATH=/opt/rocm/lib PATH=/opt/rocm/bin:/usr/local/bin:/usr/bin:/bin \
    "${GUARD[@]}" env "${BASE_ENV[@]}" \
    timeout --signal=INT --kill-after=120s 900 rocprofv3 --kernel-trace -f csv -o "$pref" -- \
    "$bin" -m "$MODEL" $(lb_flags "$depth" "$pp" 0 "$DEV" 1) || die "trace failed"

csv=$(ls "${pref}"*.csv 2>/dev/null | head -1)
[ -n "$csv" ] || die "no csv produced under $pref"
{ meta_line; echo "# $(basename "$bin") sha=$(bin_sha "$bin") depth=$depth pp=$pp qsa=$qsa"; } \
    >"$dir/trace-pp${pp}@d${depth}.txt"
python3 "$ROOT/../../../llama-cpp-860M/bench/tools/trace_bins.py" "$csv" \
    --qsa "$qsa" --tokens "$tokens" >>"$dir/trace-pp${pp}@d${depth}.txt" 2>/dev/null \
    || python3 "$(dirname "$0")/tools/trace_bins.py" "$csv" --qsa "$qsa" --tokens "$tokens" \
        >>"$dir/trace-pp${pp}@d${depth}.txt"
cat "$dir/trace-pp${pp}@d${depth}.txt"
append_summary "$dir" "$tag" trace "pp${pp}@d${depth}" "$DEV" 1 "$(basename "$csv")" "-" \
    "$(basename "$bin")" "$(bin_sha "$bin")" "$(sclk)" ""
