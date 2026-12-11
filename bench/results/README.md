# Results

Per-iteration evidence. The current iteration stays at the top level; older
iterations move to `archive/`; PR and issue drafts live in `drafts/` and are not
committed to the fork.

## Current: iter5 (dense int8 MMQ)

No evidence yet. Iter4 is archived.

## Archived: iter4 (FA sparse direct gather) - rejected

- `archive/iter4/` — plan, verdict, evidence.
- `logs/deep-probe-*` — 16K/64K/128K tipping-point probe.
- `kld-iter4*`, `vulkan-attribution-ev-iter4-*`, `vulkan-timings-ev-iter4-*`.

Numerics were clean; performance failed at every depth. FA per call: 16K
40.76 vs 36.99 ms (+10.2%), 64K 49.09 vs 45.29 (+8.4%), 128K 53.52 vs 48.42
(+10.5%). pp512: -2.0%, -3.9%, -2.0%. Branch deleted.

## Archive

`archive/` holds iter3, the KV fast-path evidence and the earlier PR scans.
`drafts/` holds PR and issue drafts; keep them out of the fork.
