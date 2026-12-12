#!/usr/bin/env bash
# Rebuild the igpu autobuild branch:
#   upstream/master + patches/series (in order) -> verify build -> force-push igpu -> tag.
#
# The branch is rolling: every upstream bump rebuilds it. Anything that needs a
# stable base pins the tag (igpu-YYYYMMDD), never the branch.
#
# Usage:
#   bench/igpu_update.sh              # resolve + apply + build-check, no push (dry run)
#   bench/igpu_update.sh --push       # also force-push igpu and tag
#   BASE=upstream/master|origin/master|a48159cd9
#   SKIP_BUILD=1                      # patch-application check only
set -euo pipefail
cd "$(dirname "$0")/.."

PUSH=0
[ "${1:-}" = "--push" ] && PUSH=1

BASE=${BASE:-upstream/master}
SERIES=${SERIES:-patches/series}
DATE=$(date +%Y%m%d)
TAG="igpu-$DATE"
WORK=igpu-next

git fetch -q upstream --prune
base_sha=$(git rev-parse --short=10 "$BASE")
echo "base: $BASE ($base_sha)"

# Build the candidate on a scratch branch. Nothing touches igpu until the checks pass.
git checkout -q -B "$WORK" "$BASE"
git reset -q --hard "$BASE"

while read -r p; do
  case "$p" in ''|\#*) continue;; esac
  [ -f "patches/$p" ] || { echo "missing patches/$p" >&2; exit 1; }
  echo "apply: $p"
  git am -q --3way "patches/$p" || {
    echo "FAIL: $p does not apply on $BASE ($base_sha)" >&2
    echo "igpu is unchanged; resolve the conflict on $WORK and re-run." >&2
    exit 1
  }
done < "$SERIES"

echo "series applies: $(git rev-list --count "$BASE"..HEAD) commits"

if [ "${SKIP_BUILD:-0}" != 1 ]; then
  BUILD=${BUILD:-build-igpu} JOBS=${JOBS:-$(nproc)} bash bench/build_igpu.sh
fi

if [ "$PUSH" = 1 ]; then
  old=$(git rev-parse origin/igpu)
  git push --force-with-lease="igpu:$old" origin "$WORK:igpu"
  git tag -f -a "$TAG" -m "igpu autobuild $TAG
base $BASE $base_sha
series: $(tr '\n' ' ' < "$SERIES")"
  git push -f origin "$TAG"
  echo "igpu -> $(git rev-parse --short=10 HEAD) tagged $TAG"
else
  echo "dry run: re-run with --push to move igpu (and rebuild the llama-igpu worktree)"
fi
