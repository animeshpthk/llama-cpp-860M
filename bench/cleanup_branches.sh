#!/usr/bin/env bash
# Keep only: master (pure upstream), main (ours, default), igpu/core, igpu/full.
# Everything else came with the fork and is upstream contributor noise.
set -u
REPO=animeshpthk/llama-cpp-860M
CLONE=/var/home/fine/gitclones/llama-cpp-860M
KEEP=" master main igpu/core igpu/full "

cd "$CLONE"

echo "=== before: $(gh api "repos/$REPO/branches?per_page=100" --paginate --jq '.[].name' | wc -l) branches"

gh api "repos/$REPO/branches?per_page=100" --paginate --jq '.[].name' > /tmp/opencode/branches.txt

deleted=0
batch=()
flush() {
  if [ ${#batch[@]} -gt 0 ]; then
    git push -q origin --delete "${batch[@]}" >/dev/null 2>&1 || \
      echo "  batch had a failure (some refs may already be gone)"
    deleted=$((deleted + ${#batch[@]}))
    batch=()
  fi
}

while IFS= read -r b; do
  case "$KEEP" in
    *" $b "*) continue ;;
  esac
  batch+=("$b")
  if [ ${#batch[@]} -ge 40 ]; then flush; fi
done < /tmp/opencode/branches.txt
flush

echo "=== delete requests sent for ~$deleted branches"
sleep 5
echo "=== after: $(gh api "repos/$REPO/branches?per_page=100" --paginate --jq '.[].name' | wc -l) branches"
gh api "repos/$REPO/branches?per_page=100" --paginate --jq '.[].name'