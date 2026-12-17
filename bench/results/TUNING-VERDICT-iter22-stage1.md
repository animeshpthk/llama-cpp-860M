# TUNING-VERDICT — iter22 (Stage 1)

**Verdict: accept** — Stage-1 isolation candidate A is `3bbb570ad9` with patch 8
(`hip-fa-sparse-quant-kv`) reverted only; no blocking findings.

## Scope checked

- Worktree/branch: `/var/home/fine/gitclones/llama-iter22`,
  `iter22-fa-q8-bisect`; branch created from tag `igpu-20261217` (`3bbb570ad9`)
  with one commit on top: `f3802f4d9f43ec52bc113b545b55b9b96e8c84b3`
  `revert: Revert "HIP: read q8_0 K/V in the sparse tile on RDNA3.5 (decode)"`.
- Revert fidelity matches patch 8 of the series (5 files; patch header blob
  pre-images restored; no patch-8 post-image blobs remain in the worktree
  index). Other patches 1–7 and 9 plus CI remain present.
- No conflict markers, merge/revert state, or accidental edits.
- Build check at review snapshot was still compiling; reviewer confirmed no
  patch-8 sparse-quant symbols in `fattn-tile.cu.o` / `fattn.cu.o`.

## Findings

- No blocking or should-fix findings.
- Informational: wait for normal build exit `rc=0` and
  `/tmp/opencode/iter22-dist-bisect/bin/llama-bench` before running the tester.

## Next

Tester runs approved Stage-1 q8_0 pairs from `TUNING-PLAN-iter22.md`
(64K and 128K, `tg128`, `--pp 0`, ROCm0, `-r 5`, both orders).
On expected q8_0 gap removal, Stage 2 proceeds; if gap remains, follow the
plan's *Next if it fails* (patch 4 combine-results isolation).
