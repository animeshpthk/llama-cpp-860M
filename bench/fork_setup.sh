#!/usr/bin/env bash
# Build the private mirror repo from the current benchmark state.
# Idempotent: refuses to run if the destination already exists.
#
#   ./fork_setup.sh [repo-name]
#
# Requires: gh (authenticated), git. Creates a PRIVATE repo, no fork relationship.
set -u
ROOT=/var/home/fine/llama-swap/bench/direct
REPO=${1:-llama-cpp-860M}
DEST=${DEST:-/var/home/fine/gitclones/$REPO}
UPSTREAM=https://github.com/ggml-org/llama.cpp
PIN=aa16847d7

CORE=(p33651.diff p30738.diff)   # sparse parked: KLD 0.669 at 16K, not exact
FULL=(
  p33651.diff p33976.diff p34015.diff p34092.diff
  p33170.diff p34011.diff p32585.diff p33288.diff p30738.diff
)
HIP=(p31746.diff p33167.diff p33992.diff p31761.diff p31751.diff p32741.diff p33482.diff p33582.diff p31234.diff)

die() { echo "error: $*" >&2; exit 1; }

command -v gh >/dev/null || die "gh not found"
command -v git >/dev/null || die "git not found"
[ -e "$DEST" ] && die "$DEST already exists (refusing to clobber)"
gh auth status >/dev/null 2>&1 || die "gh not authenticated"

echo "=== mirror setup $(date -Is) ==="
echo "dest: $DEST"
echo "pin:  $PIN"

git clone --quiet "$UPSTREAM" "$DEST" || die "clone failed"
cd "$DEST" || die "cd failed"
git remote rename origin upstream
git checkout --quiet "$PIN" 2>/dev/null || die "pin $PIN not found"
git checkout --quiet -B main
# this machine signs commits with an SSH key that needs a passphrase; there is no
# agent in a non-interactive shell, so every commit would fail
git config commit.gpgsign false
git config user.name  "$(gh api user --jq .login)"
git config user.email "$(gh api user --jq '.id')+$(gh api user --jq .login)@users.noreply.github.com"
echo "base: $(git rev-parse --short HEAD)"

# PR authors for attribution; fall back to the manifest ref.
author_for() {
  local ref=$1 pr=${1#issue:}
  local login
  login=$(gh api "repos/ggml-org/llama.cpp/pulls/$pr" --jq '.user.login' 2>/dev/null || true)
  [ -n "${login:-}" ] || login=$(gh api "repos/ggml-org/llama.cpp/issues/$pr" --jq '.user.login' 2>/dev/null || true)
  [ -n "${login:-}" ] || login="unknown"
  echo "$login <$login@users.noreply.github.com>"
}

apply_branch() {
  local branch=$1; shift
  echo
  echo "--- branch $branch"
  git checkout --quiet -B "$branch" main
  local p ref role why who title
  for p in "$@"; do
    [ -f "$ROOT/patches/$p" ] || { echo "  skip $p (missing)"; continue; }
    ref=$(awk -F'\t' -v f="$p" '$2==f{print $3}' "$ROOT/patches/manifest.tsv")
    role=$(awk -F'\t' -v f="$p" '$2==f{print $1}' "$ROOT/patches/manifest.tsv")
    why=$(awk -F'\t' -v f="$p" '$2==f{print $4}' "$ROOT/patches/manifest.tsv")
    who=$(author_for "${ref:-0}")
    title="${ref:-local}"
    if git apply --index "$ROOT/patches/$p" 2>/dev/null; then
      git commit --quiet --author="$who" \
        -m "patch(${role:-?}): $p ($title)" -m "$why" \
        && echo "  applied $p ($title)"
    else
      echo "  FAILED to apply $p on $branch"
      git reset --quiet --hard
    fi
  done
}

apply_branch igpu/core "${CORE[@]}"
apply_branch igpu/full "${FULL[@]}"
apply_branch hip/tuned "${HIP[@]}"

# bench + docs live on main so they do not fight the patch branches
git checkout --quiet main
mkdir -p bench/results patches docs
for f in prefill_ab.py decode_bench.py kv_kld.py analyze.py \
         ppl_pairs.py quality_tasks.py sample_corpus.py agentic_toy.py \
         run_1530.sh run_vulkan_extra.sh run_sparse_q4.sh run_fit_extra.sh run_decode_extra.sh \
         run_kvsweep.sh run_quality_ref.sh run_quality_tasks.sh kld_upstream.sh quality_tasks.py run_hip.sh run_hip_inner.sh \
         run_agentic.sh run_prep.sh run_hiptune.sh run_overnight.sh run_combined.sh sync_upstream.sh \
         ppl_multi.py apply_kv_transpose.py apply_fit_fix.py \
         run_fit_fix.sh run_qminab.sh \
         run_ppl_multi.sh ppl_probe.sh run_post.sh run_resume.sh run_resume2.sh run_sparse_q4.sh; do
  [ -f "$ROOT/$f" ] && cp "$ROOT/$f" bench/
done
cp "$ROOT"/patches/*.diff "$ROOT/patches/manifest.tsv" patches/ 2>/dev/null || true
cp "$ROOT"/patches/sparse-prefill.patch patches/ 2>/dev/null || true
for d in FORK-PLAN.md PR-SCAN.md HANDOVER.md; do
  [ -f "$ROOT/$d" ] && cp "$ROOT/$d" docs/
done
[ -f "$ROOT/AGENTS.md" ] && cp "$ROOT/AGENTS.md" AGENTS.md
[ -f "$ROOT/results/corpus-large.txt" ] && cp "$ROOT/results/corpus-large.txt" bench/
[ -f "$ROOT/results/corpus-wikitext.txt" ] && cp "$ROOT/results/corpus-wikitext.txt" bench/
cp "$ROOT"/results/*-summary.txt bench/results/ 2>/dev/null || true
cp "$ROOT"/results/runs.jsonl "$ROOT"/results/decode.jsonl "$ROOT"/results/probes.jsonl bench/results/ 2>/dev/null || true
cp "$ROOT"/results/agentic.jsonl "$ROOT"/results/ppl-pairs.txt "$ROOT"/results/ppl-pairs-wiki.txt bench/results/ 2>/dev/null || true
cp "$ROOT"/results/quality-seed.txt "$ROOT"/results/quality-gate.txt bench/results/ 2>/dev/null || true

cat > .gitignore <<'EOF'
build-*/
*.orig
*.rej
EOF
git add bench patches docs .gitignore
git commit --quiet -m "bench: Qwen4 / gfx1152 harness, results and patch manifest" \
  && echo "bench commit on main"

echo
echo "--- publishing to a private repo $REPO"
gh auth setup-git >/dev/null 2>&1 || true
LOGIN=$(gh api user --jq .login)
if gh repo view "$LOGIN/$REPO" >/dev/null 2>&1; then
  echo "repo exists, reusing it"
  git remote remove origin 2>/dev/null || true
  git remote add origin "https://github.com/$LOGIN/$REPO.git"
  git push --quiet -u origin main || die "push main failed"
else
  gh repo create "$REPO" --private --source . --remote origin --push \
    || die "gh repo create failed"
fi
for b in igpu/core igpu/full hip/tuned; do
  git push --quiet -u origin "$b" && echo "pushed $b"
done

echo
echo "=== done $(date -Is) ==="
echo "repo: $(gh repo view --json url --jq .url 2>/dev/null || echo "$REPO")"
echo "branches: main, igpu/core, igpu/full, hip/tuned"
