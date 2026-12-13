#!/usr/bin/env bash
# Shared plumbing for the canonical benchmark runners (b.sh / p.sh / op.sh / k.sh).
# Source it, do not run it.
#
# Why this exists: every ad-hoc invocation reintroduced flag drift (KV type, lazy
# mode, reps, device, memory guard) and lost the metadata that makes runs
# comparable later (clock state, binary sha, model mtime). The four runners are
# the only sanctioned ways to measure; they share the flags below.

set -u

ROOT=${ROOT:-/var/home/fine/llama-swap/bench/direct}
MODEL=${MODEL:-/var/home/fine/gitclones/llama.cpp/models/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf}
CORPUS=${CORPUS:-$ROOT/results/corpus-large.txt}
RESULTS=$ROOT/results/runs

# fixed shape matrix: prefill and decode are separate because the flag sets differ
PP=${PP:-2048}
TG=${TG:-0}
DEPTH_DEFAULT=${DEPTH_DEFAULT:-16384}
REPS=${REPS:-3}
DEV=${DEV:-ROCm0}

# one GPU owner, one memory guard, unified memory off on an APU
GUARD=(systemd-run --user --scope -q -p MemoryMax=27G -p MemorySwapMax=0 --)
BASE_ENV=(GGML_CUDA_ENABLE_UNIFIED_MEMORY=0)

# llama-bench flags: identical for every unprofiled run in this repo
lb_flags() {
    local depth=$1 pp=$2 tg=$3 dev=$4 reps=$5
    echo "-p $pp -n $tg -d $depth -r $reps -fa on -ngl 999 -t 7 -lm mmap -lzm on" \
         "-ot per_layer_token_embd=CPU -ctk q8_0 -ctv q8_0 --device $dev"
}

die() { echo "error: $*" >&2; exit 2; }

sclk() { cat /sys/class/drm/card0/device/pp_dpm_sclk 2>/dev/null | grep '\*' | tail -1 | grep -oE '[0-9]+Mhz' || echo "-"; }

# Sampling sclk *after* a run reports the idle clock (2.0 GHz here, vs 2.6-2.7
# under load), which is useless for comparability. Sample during the run and
# record the mean: a throttled run then shows up as a low mean instead of as an
# unexplained 5 % drop in t/s.
CLK_STAT="sclk -/-"
# a failed/aborted run must not leave the sampler subprocess behind
trap '[ -n "${CLK_PID:-}" ] && kill "$CLK_PID" 2>/dev/null' EXIT
clk_probe_start() {
    CLK_FILE=$(mktemp)
    ( while :; do
        cat /sys/class/drm/card0/device/pp_dpm_sclk 2>/dev/null | grep '\*' | tail -1 | grep -oE '[0-9]+'
        sleep 0.5
      done ) >>"$CLK_FILE" 2>/dev/null &
    CLK_PID=$!
}
clk_probe_stop() {
    if [ -n "${CLK_PID:-}" ]; then kill "$CLK_PID" 2>/dev/null; wait "$CLK_PID" 2>/dev/null; fi
    if [ -s "$CLK_FILE" ]; then
        CLK_STAT=$(awk '{ s += $1; if ($1 > m) m = $1; n++ } END {
            if (n > 0) printf "sclk %.0f/%d MHz", s/n, m; else printf "sclk 0/0 MHz" }' "$CLK_FILE")
    fi
    rm -f "$CLK_FILE"
}
gtt()  { awk '{printf "%.1f", $1/1e9}' /sys/class/drm/card0/device/mem_info_gtt_used 2>/dev/null || echo "-"; }

# the tree a binary was built in: <worktree>/build/bin/<bin>
bin_sha() {
    local bin=$1 d
    d=$(cd "$(dirname "$bin")" 2>/dev/null && pwd) || { echo "-"; return; }
    while [ "$d" != "/" ] && [ ! -d "$d/.git" ] && [ ! -f "$d/.git" ]; do d=$(dirname "$d"); done
    if [ -d "$d/.git" ] || [ -f "$d/.git" ]; then
        git -C "$d" rev-parse --short=12 HEAD 2>/dev/null || echo "-"
    else
        echo "-"
    fi
}

# run a command under the guard, log it, and refuse to continue if the GPU is busy
run_guarded() {
    local log=$1; shift
    if pgrep -x llama-bench >/dev/null || pgrep -x llama-perplexity >/dev/null; then
        die "another benchmark is running (one GPU owner); wait or kill it first"
    fi
    mkdir -p "$(dirname "$log")"
    "$@" >"$log" 2>&1
    local rc=$?
    [ $rc -eq 0 ] || { echo "--- failed rc=$rc, tail of $log:" >&2; tail -6 "$log" >&2; }
    return $rc
}

# results/runs/<tag>/ + a single summary.tsv so old runs stay comparable
run_dir() {
    local tag=$1
    [ -n "$tag" ] || die "a tag is required (e.g. gdn-w4, sparse, 20261213)"
    local d=$RESULTS/$tag
    mkdir -p "$d"
    echo "$d"
}

# columns: date tag kind shape device reps value sd bin sha sclk note
append_summary() {
    local dir=$1; shift
    local f=$dir/summary.tsv
    [ -f "$f" ] || echo -e "#date\ttag\tkind\tshape\tdevice\treps\tvalue\tsd\tbin\tsha\tsclk\tnote" >"$f"
    echo -e "$(date -Is)\t$*" >>"$f"
}

# llama-bench prints one data row per shape; pull the value/sd out of it
lb_parse() {
    local log=$1
    grep -E '^\| qwen' "$log" | tail -1 | sed -E 's/.*(pp[0-9]+|tg[0-9]+)( @ d[0-9]+)? *\| *([0-9.]+) ± ([0-9.]+).*/\3 \4/'
}

meta_line() {
    echo "# $(date -Is) sclk=$(sclk) gtt=$(gtt)GB"
}
