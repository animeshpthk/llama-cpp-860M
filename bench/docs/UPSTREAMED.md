# UPSTREAMED — what of ours is in upstream llama.cpp

**The record of contributions that landed**, not a plan. One entry per merged PR
or accepted non-code contribution, with the merge commit, who merged it, our role,
what it was worth, and what changed in this tree because of it.

Why it exists: a merged patch must never linger as a carried file, and a number we
quote must not silently mean "ours vs an upstream that now contains ours". When an
entry is added here, the patch and the manifest row are already gone — this file is
the durable trace of what happened and when.

For the *current* stack and its per-patch provenance, see `STACK.md`; for pending
work see `CHECKLIST.md`.

## Merged code

| # | PR | title | merge commit | merged | our role |
|---:|---|---|---|---|---|
| 1 | [#34371](https://github.com/ggml-org/llama.cpp/pull/34371) | `vulkan: add dequant+transpose fast path for Q5_1/Q5_0/Q4_1/IQ4_NL KV cache` | **`51071835c`** | 2026-12-14 14:39Z, by jeffbolznv | author |

## 1. #34371 — Vulkan FA KV dequant+transpose (merged `51071835c`)

- **What it does**: the Vulkan FA path needs K/V transposed for `v_trans`;
  upstream dequantized and transposed in two passes. This replaces both with one
  shared `dequant_transpose.comp` that dequantizes **and** writes transposed, plus
  an f16 store clamp, covering Q5_1/Q5_0/Q4_1/IQ4_NL. Six files, +129/−68.
- **Our measured effect** (gfx1152, Radeon 860M): **+64–72 %**
  prefill at 64K, `test-backend-ops` 6155/6155, PPL identical.
- **Review path**: opened 2026-12-11; jeffbolznv asked whether the logic could live
  in one shader driven by the dequantize callbacks instead of being patched into
  every dequant shader; revised on 2026-12-12 into the single
  `dequant_transpose.comp` (2 commits total); approved by jeffbolznv (12-12) and
  0cc4m (12-14); 32/32 CI checks green; merged by jeffbolznv.
- **What changed in this tree**: `patches/vulkan-fa-kv-dequant-transpose.patch`
  deleted, its `manifest.tsv` row deleted, `patches/series` went **8 → 7** patches,
  `STACK.md` §1 marked merged, `HISTORY.md` entry added.
- **Consequence to remember when reading numbers**: the Vulkan prefill rows in
  `BENCHMARKS.md` (`+32.6 %` at 64K, `+46.9 %` at 128K versus upstream) were partly
  *this patch*. After the next rebase upstream contains it, so those deltas shrink
  **by construction**. A smaller delta there is not a regression.

## Accepted non-code contributions

| # | where | what | when |
|---:|---|---|---|
| 1 | [issue #33836](https://github.com/ggml-org/llama.cpp/issues/33836) | gfx1152 (Radeon 860M) measurement table validating f0ld's sparse-prefill gate: q8_0 ub2048 **+0.5 / +5.6 / +6.1 / +13.7 %** at 8K/16K/32K/64K, break-even ≈12.5K KV, KLD identical | 2026-12-10 |

That one is the model for the rest: the patch is f0ld's, our contribution is the
device data that lets a maintainer judge it. We do not open a PR over someone
else's gist, and we do not comment on in-flight PRs without asking.

## Adding an entry

When something of ours merges:

1. Record it here: PR, title, merge commit, who merged and when, our role, the
   effect we measured, and — if the review changed the design — what changed.
2. Delete the patch file and its `manifest.tsv` row; drop it from `patches/series`
   (git history is the archive, not a `patches/retired/` directory).
3. Update `STACK.md` with the merge commit and mark the row merged.
4. Add a `HISTORY.md` entry, including any number in this repo that the merge
   invalidates (see the Vulkan prefill consequence above).
5. `bench/sync_upstream.sh` is the check that a row is genuinely merged.
