#!/usr/bin/env bash
# Does patches/sparse-prefill.patch still apply to upstream/master?
#
# The old `sparse-prefill` branch was deleted (2026-12-10) after the PR was
# declined in favour of a comment on issue #33836. The patch file is the
# artifact that matters; this checks it against the current tip in a temp tree.
set -u
ROOT=/var/home/fine/llama-swap/bench/direct
CLONE=/var/home/fine/gitclones/llama-cpp-860M
PATCH=$ROOT/patches/sparse-prefill.patch
cd "$CLONE"
git config commit.gpgsign false

git fetch -q upstream master
TIP=$(git rev-parse --short upstream/master)
echo "upstream/master : $TIP"
echo "patch           : $PATCH"

TMP=$(mktemp -d)
git archive upstream/master | tar -x -C "$TMP"
git -C "$TMP" init -q .
git -C "$TMP" -c user.email=a@b -c user.name=a add -A >/dev/null 2>&1
git -C "$TMP" -c user.email=a@b -c user.name=a commit -qm base >/dev/null 2>&1

if git -C "$TMP" apply --check "$PATCH" 2>/dev/null; then
  echo "patch applies to the current tip: YES"
  rc=0
else
  echo "patch applies to the current tip: NO (refresh the patch against the tip)"
  rc=1
fi
rm -rf "$TMP"
exit "$rc"
