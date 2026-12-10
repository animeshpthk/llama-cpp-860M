#!/usr/bin/env bash
# Keep the patch set honest: check every manifest entry against upstream and
# tell us which patches merged, changed, or vanished.
#
#   ./sync_upstream.sh            report
#   ./sync_upstream.sh --refresh  report + re-download diffs whose PR head moved
#
# Exit status: 0 normally, 1 if anything needs manual attention (merged or missing).
set -u
ROOT=/var/home/fine/llama-swap/bench/direct
MAN=$ROOT/patches/manifest.tsv
CACHE=$ROOT/results/upstream-state.tsv
REFRESH=0
[ "${1:-}" = "--refresh" ] && REFRESH=1

REPO=ggml-org/llama.cpp
ATTN=0
TMP=$(mktemp)
mkdir -p "$(dirname "$CACHE")"

echo "=== upstream sync $(date -Is) ==="
echo "repo: $REPO   manifest: $MAN"
echo

while IFS=$'\t' read -r role file ref note; do
  case "${role:-}" in ''|\#*) continue ;; esac

  if [ "${ref#issue:}" != "$ref" ]; then
    num=${ref#issue:}
    st=$(gh api "repos/$REPO/issues/$num" --jq '"\(.state)"' 2>/dev/null || echo "missing")
    printf '%s\t%s\t%s\t%s\n' "$role" "$file" "$ref" "$st" >>"$TMP"
    printf '%-9s %-22s #%-6s issue %s\n' "$role" "$file" "$num" "$st"
    continue
  fi

  num=$ref
  j=$(gh api "repos/$REPO/pulls/$num" \
        --jq '"\(.state) \(.merged_at // "-") \(.head.sha[0:9])"' 2>/dev/null)
  if [ -z "${j:-}" ]; then
    printf '%-9s %-22s #%-6s MISSING (404)\n' "$role" "$file" "$num"
    ATTN=1
    continue
  fi
  state=$(echo "$j" | cut -d' ' -f1)
  merged=$(echo "$j" | cut -d' ' -f2)
  sha=$(echo "$j" | cut -d' ' -f3)
  prev=$(awk -F'\t' -v f="$file" '$2==f{print $4}' "$CACHE" 2>/dev/null | tail -1)

  if [ "$state" = "closed" ] && [ "$merged" != "-" ]; then
    printf '%-9s %-22s #%-6s MERGED %s  -> retire, use master\n' "$role" "$file" "$num" "$merged"
    ATTN=1
  elif [ -n "$prev" ] && [ "$prev" != "$sha" ]; then
    printf '%-9s %-22s #%-6s CHANGED %s -> %s\n' "$role" "$file" "$num" "$prev" "$sha"
    if [ "$REFRESH" = 1 ]; then
      if curl -fsSL -o "$ROOT/patches/$file" "https://github.com/$REPO/pull/$num.diff"; then
        echo "          refreshed $file"
      else
        echo "          REFRESH FAILED $file"
        ATTN=1
      fi
    else
      ATTN=1
    fi
  elif [ -z "$prev" ]; then
    printf '%-9s %-22s #%-6s new (tracking %s)\n' "$role" "$file" "$num" "$sha"
  else
    printf '%-9s %-22s #%-6s same (%s)\n' "$role" "$file" "$num" "$sha"
  fi
  printf '%s\t%s\t%s\t%s\n' "$role" "$file" "$ref" "$sha" >>"$TMP"
done <"$MAN"

mv "$TMP" "$CACHE"

echo
echo "state cached in $CACHE"
if [ "$ATTN" = 1 ]; then
  echo "ATTENTION: something merged, changed or disappeared; see lines above."
  exit 1
fi
echo "all patches still apply to the same PR heads."
