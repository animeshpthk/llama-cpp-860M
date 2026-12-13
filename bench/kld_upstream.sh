#!/usr/bin/env bash
# Canonical KLD gate: upstream llama-perplexity --kl-divergence.
#
#   kld_upstream.sh --base BIN --test BIN --tag NAME [options]
#
#   --base BIN        llama-perplexity of the reference build
#   --test BIN        llama-perplexity of the build under test
#   --tag NAME        output prefix (required)
#   --corpus FILE     default results/ppl-sample.txt
#   --ctx N           default 512
#   --chunks N        default 4
#   --ub-base N       default 512 (also used for the floor's reference)
#   --ub-test N       default 512
#   --env-base STR    K=V;K2=V2 for the base-logit run
#   --env-test STR    K=V;K2=V2 for the test run
#   --model FILE      default Qwen4 IQ4_XS
#   --ple FILE        default the matching engram
#   --force           regenerate the base logits
#   --floor           also measure ub-base vs ub-test on the same binary
#
# Outputs:
#   results/kld-base-<tag>.kld        reference logits (large; kept for reuse)
#   results/kld-<tag>.txt             full stats block
#   results/kld-<tag>-summary.txt     key lines only
set -u
ROOT=/var/home/fine/llama-swap/bench/direct
# defaults point at what this host actually has (the old single-file model and
# the engram sidecar are gone); k.sh passes them explicitly as well
MODEL_DEFAULT=/var/home/fine/gitclones/llama.cpp/models/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
PLE_DEFAULT=""
CORPUS_DEFAULT=$ROOT/results/corpus-large.txt
CORPUS=$CORPUS_DEFAULT
CTX=512
CHUNKS=4
UB_BASE=512
UB_TEST=512
CTK_BASE=""; CTV_BASE=""
CTK_TEST=""; CTV_TEST=""
ENV_BASE=""
ENV_TEST=""
MODEL=$MODEL_DEFAULT
PLE=$PLE_DEFAULT
FORCE=0
FLOOR=0
BASE=""
TEST=""
TAG=""

die() { echo "kld_upstream: $*" >&2; exit 2; }
while [ $# -gt 0 ]; do
  case "$1" in
    --base) BASE=$2; shift 2;;
    --test) TEST=$2; shift 2;;
    --tag) TAG=$2; shift 2;;
    --corpus) CORPUS=$2; shift 2;;
    --ctx) CTX=$2; shift 2;;
    --chunks) CHUNKS=$2; shift 2;;
    --ub-base) UB_BASE=$2; shift 2;;
    --ub-test) UB_TEST=$2; shift 2;;
    --ctk-base) CTK_BASE=$2; shift 2;;
    --ctv-base) CTV_BASE=$2; shift 2;;
    --ctk-test) CTK_TEST=$2; shift 2;;
    --ctv-test) CTV_TEST=$2; shift 2;;
    --env-base) ENV_BASE=$2; shift 2;;
    --env-test) ENV_TEST=$2; shift 2;;
    --model) MODEL=$2; shift 2;;
    --ple) PLE=$2; shift 2;;
    --force) FORCE=1; shift;;
    --floor) FLOOR=1; shift;;
    *) die "unknown argument: $1";;
  esac
done
[ -n "$BASE" ] && [ -n "$TEST" ] && [ -n "$TAG" ] || die "--base, --test and --tag are required"
# accept llama-server paths too; the KLD tool is llama-perplexity
if [ "$(basename "$BASE")" = "llama-server" ]; then
  _cand="$(dirname "$BASE")/llama-perplexity"; [ -x "$_cand" ] && BASE=$_cand
fi
if [ "$(basename "$TEST")" = "llama-server" ]; then
  _cand="$(dirname "$TEST")/llama-perplexity"; [ -x "$_cand" ] && TEST=$_cand
fi
[ -x "$BASE" ] || die "not executable: $BASE"
[ -x "$TEST" ] || die "not executable: $TEST"
[ -f "$CORPUS" ] || die "missing corpus: $CORPUS"
CORPUS=${CORPUS:-$CORPUS_DEFAULT}

envarray() {  # "K=V;K2=V2" -> bash array
  local s=$1
  [ -z "$s" ] && { echo ""; return; }
  echo "$s" | tr ';' '\n'
}

COMMON=(-m "$MODEL" -f "$CORPUS" -c "$CTX" --chunks "$CHUNKS" \
        -fa on -ngl 999 -t 7 -lm mmap -lzm on -ot per_layer_token_embd=CPU)
[ -n "$PLE" ] && COMMON+=(--ple "$PLE")
C_BASE=("${COMMON[@]}")
[ -n "$CTK_BASE" ] && C_BASE+=(-ctk "$CTK_BASE" -ctv "$CTV_BASE")
C_TEST=("${COMMON[@]}")
[ -n "$CTK_TEST" ] && C_TEST+=(-ctk "$CTK_TEST" -ctv "$CTV_TEST")

KLD=$ROOT/results/kld-base-$TAG.kld
OUT=$ROOT/results/kld-$TAG.txt
SUM=$ROOT/results/kld-$TAG-summary.txt
mkdir -p "$ROOT/results"

mapfile -t EB < <(envarray "$ENV_BASE" | grep -v '^$' || true)
mapfile -t ET < <(envarray "$ENV_TEST" | grep -v '^$' || true)

if [ "$FORCE" = 1 ] || [ ! -f "$KLD" ]; then
  echo "=== save base logits ($TAG) $(date -Is)"
  env "${EB[@]}" "$BASE" "${C_BASE[@]}" -ub "$UB_BASE" --save-all-logits "$KLD" \
    >"$ROOT/results/kld-$TAG-base.log" 2>&1 \
    || { echo "BASE LOGITS FAILED"; tail -20 "$ROOT/results/kld-$TAG-base.log"; exit 1; }
fi

echo "=== KLD $TAG: $(basename "$TEST") vs $(basename "$BASE") $(date -Is)"
env "${ET[@]}" "$TEST" "${C_TEST[@]}" -ub "$UB_TEST" \
  --kl-divergence --kl-divergence-base "$KLD" >"$OUT" 2>&1
rc=$?
if [ "$rc" -ne 0 ]; then
  echo "KLD FAILED rc=$rc"; tail -20 "$OUT"; exit "$rc"
fi
grep -E 'Mean +KLD|Median +KLD|Maximum KLD|99\.9% +KLD|Mean PPL|Same top p|PPL\(Q\)/PPL\(base\)' "$OUT" | tee "$SUM"
echo "full output: $OUT"

if [ "$FLOOR" = 1 ]; then
  FLOOR_KLD=$ROOT/results/kld-base-$TAG-floor.kld
  echo "=== floor: ub $UB_BASE vs $UB_TEST ($TAG) $(date -Is)"
  env "${EB[@]}" "$BASE" "${C_BASE[@]}" -ub "$UB_BASE" \
    --save-all-logits "$FLOOR_KLD" >"$ROOT/results/kld-$TAG-floor-base.log" 2>&1
  env "${EB[@]}" "$BASE" "${C_BASE[@]}" -ub "$UB_TEST" \
    --kl-divergence --kl-divergence-base "$FLOOR_KLD" >"$ROOT/results/kld-$TAG-floor.txt" 2>&1
  grep -E 'Mean +KLD|Median +KLD|Maximum KLD|99\.9% +KLD|Mean PPL|Same top p' \
    "$ROOT/results/kld-$TAG-floor.txt" | sed 's/^/floor: /' | tee -a "$SUM"
fi
