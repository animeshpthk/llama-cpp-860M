#!/usr/bin/env bash
# Canonical unprofiled llama-bench runner.
#
#   b.sh abs  TAG BIN DEPTH [--pp N] [--tg N] [--dev D] [--reps N] [--env K=V]... [--note S] [--host]
#   b.sh pair TAG BIN_A BIN_B DEPTH [same options]
#
# --host runs the binary directly instead of through `distrobox enter steambox`:
# use it for a host build (the stock upstream reference), which must not see the
# container's environment.
#
# abs  : one absolute number for one binary (this is the number that goes in
#        BENCHMARKS.md; always record sclk with it).
# pair : A B B A order-reversed pair, the only shape that resolves a small delta
#        on this box (~3 % floor). Prints both paired deltas and the mean.
#
# Everything lands in results/runs/TAG/ and one row per run in
# results/runs/TAG/summary.tsv, so runs stay comparable across sessions.

source "$(dirname "$0")/benchlib.sh"

mode=${1:-}; tag=${2:-}; bin_a=${3:-}; bin_b_or_depth=${4:-}; depth=${5:-}
[ -n "$mode" ] && [ -n "$tag" ] || { sed -n '2,16p' "$0"; exit 2; }

extra_env=(); note=""; pp=$PP; tg=$TG; dev=$DEV; reps=$REPS; host=0
if [ "$mode" = "abs" ]; then
    bin_b=""; depth=${4:-$DEPTH_DEFAULT}; shift 4
else
    bin_b=${4:-}; depth=${5:-$DEPTH_DEFAULT}; shift 5
    [ -n "$bin_b" ] || { echo "pair needs two binaries"; exit 2; }
fi
while [ $# -gt 0 ]; do
    case "$1" in
        --pp) pp=$2; shift 2;; --tg) tg=$2; shift 2;; --dev) dev=$2; shift 2;;
        --reps) reps=$2; shift 2;; --note) note=$2; shift 2;; --host) host=1; shift;;
        --env) extra_env+=("$2"); shift 2;;
        *) echo "unknown option $1" >&2; exit 2;;
    esac
done
[ -f "$bin_a" ] || die "no such binary: $bin_a"
[ "$mode" = "abs" ] || [ -f "$bin_b" ] || die "no such binary: $bin_b"

dir=$(run_dir "$tag")
shape="pp${pp}$([ "$tg" != 0 ] && echo "-tg${tg}")@d${depth}"

one() { # bin label run  ->  echoes "value sd", returns non-zero if the run failed
    local bin=$1 lab=$2 run=$3
    local log=$dir/$lab-$shape-$run.log
    clk_probe_start
    # shellcheck disable=SC2086
    if [ "$host" = 1 ]; then
        run_guarded "$log" "${GUARD[@]}" env "${BASE_ENV[@]}" "${extra_env[@]}" \
            timeout --signal=INT --kill-after=180s 1800 "$bin" -m "$MODEL" $(lb_flags "$depth" "$pp" "$tg" "$dev" "$reps")
    else
        run_guarded "$log" distrobox enter steambox -- env \
            LD_LIBRARY_PATH=/opt/rocm/lib PATH=/opt/rocm/bin:/usr/local/bin:/usr/bin:/bin \
            "${GUARD[@]}" env "${BASE_ENV[@]}" "${extra_env[@]}" \
            timeout --signal=INT --kill-after=180s 1800 "$bin" -m "$MODEL" $(lb_flags "$depth" "$pp" "$tg" "$dev" "$reps")
    fi
    local r=$?; clk_probe_stop
    local v; v=$(lb_parse "$log")
    [ $r -eq 0 ] && [ -n "$v" ] || return 1      # do not record a failed run in the summary
    echo "$lab $v" >"$dir/.$lab-$run"
    echo "$v"
}

if [ "$mode" = "abs" ]; then
    one "$bin_a" abs a || die "run failed, see $dir/abs-$shape-a.log"
    read -r v sd <"$dir/.abs-a"
    echo "$tag $shape $dev reps=$reps $CLK_STAT -> ${v:-FAIL} ± ${sd:-}"
    append_summary "$dir" "$tag" abs "$shape" "$dev" "$reps" "${v:-0}" "${sd:-0}" \
        "$(basename "$bin_a")" "$(bin_sha "$bin_a")" "$CLK_STAT" "$note"
else
    one "$bin_a" A 1 >/dev/null || die "A run 1 failed"
    one "$bin_b" B 1 >/dev/null || die "B run 1 failed"
    one "$bin_b" B 2 >/dev/null || die "B run 2 failed"
    one "$bin_a" A 2 >/dev/null || die "A run 2 failed"
    read -r _ a1 <"$dir/.A-1"; read -r _ b1 <"$dir/.B-1"
    read -r _ b2 <"$dir/.B-2"; read -r _ a2 <"$dir/.A-2"
    python3 - "$tag" "$shape" "$a1" "$b1" "$b2" "$a2" <<'PY'
import sys
tag, shape, a1, b1, b2, a2 = sys.argv[1:7]
a1, b1, b2, a2 = map(float, (a1, b1, b2, a2))
d1 = 100*(b1/a1 - 1); d2 = 100*(b2/a2 - 1)
print(f"{tag} {shape}: A {a1:.2f}/{a2:.2f}  B {b1:.2f}/{b2:.2f}  "
      f"paired {d1:+.2f}% / {d2:+.2f}%  mean {(d1+d2)/2:+.2f}%")
PY
    append_summary "$dir" "$tag" pair "$shape" "$dev" "$reps" \
        "A=$a1,$a2" "B=$b1,$b2" "$(basename "$bin_a")/$(basename "$bin_b")" \
        "$(bin_sha "$bin_a")$( [ "$(bin_sha "$bin_a")" != "$(bin_sha "$bin_b")" ] && echo "/$(bin_sha "$bin_b")")" \
        "$CLK_STAT" "$note"
fi
rm -f "$dir"/.A-* "$dir"/.B-* "$dir"/.rc
