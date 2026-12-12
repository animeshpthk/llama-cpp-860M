#!/usr/bin/env bash
# Rebuild the fork's branches on the current upstream/master.
#
#   master  pristine upstream (never touched here)
#   main    base + harness, patches, docs (default)
#   core    base + the patches that carry the numbers
#   full    base + all carried patches
#
# p33651 and p33170 are now upstream, p33288 no longer applies.
set -u
ROOT=/var/home/fine/llama-swap/bench/direct
CLONE=/var/home/fine/gitclones/llama-cpp-860M
BASE=upstream/master
cd "$CLONE"
git config commit.gpgsign false

CORE=(p30738.diff sparse-prefill.patch)
FULL=(p30738.diff sparse-prefill.patch p33976.diff p34015.diff p34092.diff p34011.diff p32585.diff)

echo "=== repo rebase onto $(git rev-parse --short $BASE) $(date -Is) ==="

copy_docs() {
  mkdir -p docs bench patches
  cp "$ROOT"/*.py bench/ 2>/dev/null || true
  cp "$ROOT"/*.sh bench/ 2>/dev/null || true
  cp "$ROOT"/patches/*.diff "$ROOT"/patches/*.patch "$ROOT"/patches/manifest.tsv patches/ 2>/dev/null || true
  cp "$ROOT"/HANDOVER.md "$ROOT"/FORK-PLAN.md "$ROOT"/PR-SCAN.md docs/ 2>/dev/null || true
  cp "$ROOT"/AGENTS.md AGENTS.md 2>/dev/null || true
  cp "$ROOT"/README-860M.md README.md
  cp -r "$ROOT"/archive bench/ 2>/dev/null || true
  cp "$ROOT"/results/noise-floor.txt "$ROOT"/results/compact-table.txt \
     "$ROOT"/results/attribution.txt "$ROOT"/results/kvsparse-summary.txt \
     bench/results/ 2>/dev/null || true
  cp "$ROOT"/results/controls.log bench/results/controls.txt 2>/dev/null || true
  if ! grep -q 'ISSUE-\*-COMMENT' .gitignore 2>/dev/null; then
    printf '\n# drafts stay out of the repo\n/docs/ISSUE-*-COMMENT.md\n/docs/PR-sparse-prefill.md\n' >> .gitignore
  fi
  mkdir -p .github/workflows
  cp "$ROOT"/sync-master.yml .github/workflows/sync-master.yml
}

# --- main --------------------------------------------------------------------
git checkout -q -B main "$BASE"
git reset -q --hard "$BASE"
copy_docs
mkdir -p bench/results
cp "$ROOT"/results/*-summary.txt bench/results/ 2>/dev/null || true
cp "$ROOT"/results/runs.jsonl "$ROOT"/results/decode.jsonl "$ROOT"/results/kld.jsonl bench/results/ 2>/dev/null || true
cp "$ROOT"/results/corpus-large.txt "$ROOT"/results/corpus-wikitext.txt bench/results/ 2>/dev/null || true
git add -A bench patches docs AGENTS.md README.md .github
git commit -qm "bench: harness, patch manifest and results at base $(git rev-parse --short $BASE)"
git push -q -f origin main && echo "main rebuilt"

# --- core / full -------------------------------------------------------------
apply_branch() {
  local branch=$1; shift
  git checkout -q -B "$branch" "$BASE"
  git reset -q --hard "$BASE"
  local p
  for p in "$@"; do
    if git apply "$ROOT/patches/$p" 2>/dev/null; then
      git add -A; git commit -qm "patch: $p"
      echo "  $branch: $p"
    else
      echo "  $branch: FAILED $p"
    fi
  done
  cp "$ROOT/README-860M.md" README.md
  git add README.md
  git commit -qm "readme: llama-cpp-860M (base $(git rev-parse --short $BASE))"
  git push -q -f origin "$branch" && echo "  $branch pushed"
}

echo "--- core"
apply_branch igpu/core "${CORE[@]}"
echo "--- full"
apply_branch igpu/full "${FULL[@]}"

git checkout -q main
echo "=== repo rebase done $(date -Is) ==="