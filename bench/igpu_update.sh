#!/usr/bin/env bash
# Rebuild the igpu autobuild branch:
#   upstream/master + patches/series (in order) -> verify build -> force-push igpu -> tag.
#
# The branch is rolling: every upstream bump rebuilds it. Anything that needs a
# stable base pins the tag (igpu-YYYYMMDD), never the branch.
#
# The candidate is built in a scratch worktree, so this checkout (and bench/)
# is never disturbed — the base commit does not carry patches/.
#
# Usage:
#   bench/igpu_update.sh              # apply + build-check, no push (dry run)
#   bench/igpu_update.sh --push       # also force-push igpu and tag
#   BASE=upstream/master|origin/master|<sha>
#   SKIP_BUILD=1                      # patch-application check only
#   KEEP=1                            # keep the worktree (conflict debugging)
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT=$PWD

PUSH=0
[ "${1:-}" = "--push" ] && PUSH=1

BASE=${BASE:-upstream/master}
WORK=${WORK:-"$ROOT/../igpu-build"}
BRANCH=${BRANCH:-igpu-next}
DATE=$(date +%Y%m%d)
TAG="igpu-$DATE"
TAG_NOTE=${TAG_NOTE:-}

# Network calls go through host-spawn when running inside a distrobox: the
# container's DNS is flaky on this host, and a release must not die after a
# successful build. Everything else stays in the container so hipcc is found.
if [ -n "${CONTAINER_ID:-}" ] && command -v host-spawn >/dev/null 2>&1; then
  net_git() { local d=$1; shift; host-spawn git -C "$d" "$@"; }
else
  net_git() { local d=$1; shift; git -C "$d" "$@"; }
fi

# Read the series before touching any checkout.
mapfile -t PATCHES < <(grep -v '^\s*#' patches/series | grep -v '^\s*$')
[ "${#PATCHES[@]}" -gt 0 ] || { echo "empty patches/series" >&2; exit 1; }

if ! net_git "$ROOT" fetch -q upstream --prune; then
  echo "WARNING: git fetch upstream failed; using the local $BASE ref" >&2
fi
base_sha=$(git rev-parse --short=10 "$BASE")
echo "base: $BASE ($base_sha), ${#PATCHES[@]} patches"

# Scratch worktree; --force replaces a previous failed attempt's branch.
git worktree remove --force "$WORK" 2>/dev/null || true
git worktree prune
git worktree add -q -f -B "$BRANCH" "$WORK" "$BASE"

for p in "${PATCHES[@]}"; do
  [ -f "patches/$p" ] || { echo "missing patches/$p" >&2; exit 1; }
  echo "apply: $p"
  if ! git -C "$WORK" am -q --3way "$ROOT/patches/$p"; then
    echo "FAIL: $p does not apply on $BASE ($base_sha)" >&2
    echo "igpu is unchanged. Worktree kept at $WORK for resolution." >&2
    exit 1
  fi
done

# The release branch must carry its own build workflow: GitHub only runs a
# workflow that exists on the pushed ref, and the base is upstream master.
# Copy it from this checkout (main) so `igpu` keeps a working CI gate.
WF=.github/workflows/build-igpu.yml
if [ ! -f "$ROOT/$WF" ]; then
  echo "FAIL: $WF is missing from main; the igpu release branch must carry its CI workflow" >&2
  exit 1
fi
if ! cmp -s "$ROOT/$WF" "$WORK/$WF"; then
  mkdir -p "$WORK/$(dirname "$WF")"
  cp "$ROOT/$WF" "$WORK/$WF"
  git -C "$WORK" add "$WF"
  git -C "$WORK" commit -q -m "ci: dual-backend (Vulkan + HIP gfx1152) build for the igpu release"
  echo "ci: added $WF"
fi

echo "series applies: $(git -C "$WORK" rev-list --count "$BASE"..HEAD) commits"

if [ "${SKIP_BUILD:-0}" != 1 ]; then
  SRC="$WORK" BUILD="$ROOT/build-igpu" JOBS=${JOBS:-$(nproc)} bash bench/build_igpu.sh
fi

if [ "$PUSH" = 1 ]; then
  old=$(git rev-parse origin/igpu)
  net_git "$WORK" push --force-with-lease="igpu:$old" origin "$BRANCH:igpu"
  git tag -f -a "$TAG" -m "igpu autobuild $TAG
base $BASE $base_sha
series: ${PATCHES[*]}${TAG_NOTE:+
$TAG_NOTE}" "$(git -C "$WORK" rev-parse HEAD)"
  net_git "$ROOT" push -f origin "$TAG"
  echo "igpu -> $(git -C "$WORK" rev-parse --short=10 HEAD) tagged $TAG"
  echo "next: check out src/llama-igpu at $TAG and rebuild it"
else
  echo "dry run: re-run with --push to move igpu"
fi

if [ "${KEEP:-0}" != 1 ] && [ "$PUSH" = 1 ]; then
  git worktree remove --force "$WORK"
fi
