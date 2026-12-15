# UPSTREAMED — merged PRs that carry our patch

| PR | title | merge commit | merged | by | our role | effect measured here | removed from this tree |
|---|---|---|---|---|---|---|---|
| #34371 | `vulkan: add dequant+transpose fast path for Q5_1/Q5_0/Q4_1/IQ4_NL KV cache` | `51071835c` | 2026-12-14 14:39Z | jeffbolznv | author, 2 commits, +129/−68 | +64–72 % prefill @64K (gfx1152); PPL identical (test totals differ by backend) | patch deleted, manifest row removed; series was 8 → 7 at merge, now 9 after later patches |

Benchmark deltas quoted elsewhere as "versus upstream" shrink by construction once upstream contains a given patch; those rows are listed in the column above.
