# Results

Per-iteration evidence. The current iteration stays at the top level; older
iterations move to `archive/`; PR and issue drafts live in `drafts/` and are not
committed to the fork.

## Current: iter5 (dense int8 MMQ)

No evidence yet. Iter4 is archived.

## Archived: iter4 (FA sparse direct gather) — instruction-bound

- `archive/iter4/` — plan, verdict, evidence, root cause, patches.
- `archive/iter4/ROOT-CAUSE.md` — why the 1.9x I/O cut did not pay.
- `logs/deep-probe-*` — 16K/64K/128K tipping-point probe.
- `logs/bandwidth16k/` — q4_0/q8_0/f16 16K sweep and staging gate.

Numerics were clean; the direct q8_0 gather halves logical K/V I/O (2.15 ->
1.14 GB/layer-call) but is instruction-bound: at 16K FA is 40.8-41.1 vs
36.7-37.2 ms, q4_0 (47% fewer bytes) is only 39.1 ms, f16 (88% more bytes) is
37.8 ms, and a whole-row LDS staging probe regressed to 74.4 ms. Archived on
`archive/iter4-direct-gather` `fda2f760a` plus a patch; not deleted. The failed
probe is `archive/iter4-staging-probe` `dc48e3749`.

## Archive

`archive/` holds iter3, the KV fast-path evidence and the earlier PR scans.
`drafts/` holds PR and issue drafts; keep them out of the fork.
