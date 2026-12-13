#!/usr/bin/env bash
# Canonical quality runner: perplexity + KLD against the same-binary control.
#
#   k.sh TAG BASE_BIN TEST_BIN [--env-base K=V] [--env-test K=V] [--ctx 512] [--chunks 4]
#
# Thin wrapper over bench/kld_upstream.sh (the canonical gate) with this repo's
# model/corpus defaults, because that script's own defaults point at files that
# were removed. Accept at the same-binary re-batching floor; record mean/max KLD
# and same-top-p in the summary.

source "$(dirname "$0")/benchlib.sh"

tag=${1:-}; base=${2:-}; test=${3:-}
[ -n "$test" ] || { sed -n '2,10p' "$0"; exit 2; }
shift 3 2>/dev/null || true
env_base=""; env_test=""; ctx=512; chunks=4
while [ $# -gt 0 ]; do
    case "$1" in --env-base) env_base=$2; shift 2;; --env-test) env_test=$2; shift 2;;
        --ctx) ctx=$2; shift 2;; --chunks) chunks=$2; shift 2;;
        *) echo "unknown option $1" >&2; exit 2;; esac
done
dir=$(run_dir "$tag")
"$(dirname "$0")/kld_upstream.sh" --base "$base" --test "$test" --tag "$tag" \
    --model "$MODEL" --corpus "$CORPUS" --ctx "$ctx" --chunks "$chunks" \
    ${env_base:+--env-base "$env_base"} ${env_test:+--env-test "$env_test"} \
    ${CKLD_EXTRA:-}
rc=$?
sum=$ROOT/results/kld-$tag-summary.txt
[ -f "$sum" ] && { mkdir -p "$dir"; cp "$sum" "$dir/kld-summary.txt"; cat "$sum"; }
append_summary "$dir" "$tag" kld "ctx${ctx}-chunks${chunks}" "GPU" "$chunks" \
    "$(grep -m1 'Mean *KLD' "$sum" 2>/dev/null | sed -E 's/.*: *//' || echo FAIL)" "-" \
    "$(basename "$base")/$(basename "$test")" "$(bin_sha "$test")" "$(sclk)" \
    "base=${env_base:-none} test=${env_test:-none}"
exit $rc
