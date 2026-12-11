# Results

Per-iteration evidence. The current iteration stays at the top level; older
iterations move to `archive/`; PR and issue drafts live in `drafts/` and are not
committed to the fork.

## Current: iter4 (FA sparse direct gather)

- `TUNING-PLAN-iter4.md` — plan and accept criteria.
- `TUNING-VERDICT-iter4.md` — review/re-review verdict.
- `TUNING-EVIDENCE-iter4.md` — tester evidence.
- `tuning-evidence-iter4.log`, `logs/` — raw logs.
- `kld-iter4*`, `vulkan-attribution-ev-iter4-*`, `vulkan-timings-ev-iter4-*`.
- `logs/deep-probe-*` — 64K/128K tipping-point probe.

Result so far: numerics clean (16K PPL identical 1.3573, ctx-512 KLD
bit-identical, FLASH_ATTN_EXT 6159/6159); performance failed at 16K (FA 40.76
vs 36.99 ms/call, pp512 -2.0%). The 64K/128K probe decides whether the gather
ever wins.

## Archive

`archive/` holds iter3, the KV fast-path evidence and the earlier PR scans.
`drafts/` holds PR and issue drafts; keep them out of the fork.
