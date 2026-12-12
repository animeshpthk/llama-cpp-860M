# iter4 root cause — direct q8_0 gather is instruction-bound, not bandwidth-bound

Status: **closed and archived 2026-12-11**. The implementation is kept intact on an
isolated branch and as a patch. It is not in `igpu`, and it must not be rebased or
shipped until the dequant instruction bottleneck is solved.

## TL;DR

The sparse prefill direct gather halves logical K/V I/O: 2.15 GB -> 1.14 GB per
layer-call (512 tokens x 2 KV heads x 2051 keys x 1024/544 B). Numerics are clean.
But the FA gather is **not DRAM-bandwidth-bound**: it runs at ~58 GB/s of the
128 GB/s peak, and the q8_0 per-element dequant path costs more instructions than
the f16 scratch path. Cutting bytes therefore does not cut time.

| 16K arm | KV | FA us/call | pp512 | note |
|---|---|---:|---:|---|
| base | q8_0 -> f16 scratch | 36,671–37,223 | 263.0–265.4 | current best |
| direct q8_0 | q8_0 | 40,761–41,143 | 261.6 | +10–12% FA |
| direct q4_0 | q4_0 (144 B/row) | 39,102 | 258.4 | -47% bytes, only -5% time |
| direct f16 | f16 (1024 B/row) | 37,835 | 264.5 | +88% bytes, -8% time |
| whole-row staging probe | q8_0 | 74,407 | 225.6 | LDS occupancy collapse |

The q4_0 and f16 rows are the key. If the gather were byte-bound, q4_0 would be
much faster than q8_0 and f16 much slower. Neither happens. The per-element
instruction count, not the byte count, tracks the time.

## Why the bytes do not reach DRAM

`block_q8_0` is 34 B. The shader reads 16 elements per key per d-step: 4 lanes x
4 B of `qs`. Consecutive d-steps cover one block, but the strips start at
`qs+2` and `qs+18`; half of the 16 B strips cross a 32 B sector boundary and fetch
two sectors. Over a 272 B row this is roughly 512–768 B fetched instead of the
ideal 288 B (9 sectors). At the same time, every 4 elements cost two 16-bit `qs`
loads plus a scale load, against one 8-byte load in the f16 path. The strip is
both sector-inefficient and instruction-heavy.

`amdgpu_top` (time-filtered `average_dram_reads/writes`, MB/s) stayed flat at
~29–30 GB/s read across base and all direct arms. Caveat: the 16K `llama-bench`
run spends most of its time filling the context, and the sparse gate only fires
above 12,306 KV, so the average is diluted by the dense path. The FA per-call
numbers, not the DRAM average, are the primary evidence.

## Why the whole-row staging probe failed

The existing `SHMEM_STAGING=1` variant stages the entire `Bc x 256` K/V tile in
LDS, 64 lanes covering one row, so a row is one contiguous read. It is the right
sector fix, and it was the cheap final gate. On gfx1152 it needs ~58.5 KB of LDS
per workgroup (64 KB max), which collapses occupancy to one workgroup per CU.
FA went from 37.2 to 74.4 ms and pp from 264.6 to 225.6. Upstream gates this
path to NVIDIA with `hsk < 256` for the same reason. Sector efficiency alone is
not enough.

## Why it is archived instead of deleted

The patch does one thing genuinely well: it removes the f16 scratch and halves
the logical gather bytes. If a future change makes q8_0 dequant cheap — for
example a packed-LDS path that stages raw q8_0 rows (272 B, ~17.4 KB) and
dequantizes 16 elements per lane with one 16 B LDS load + one scale, or a
compiler/hardware path that vectorizes the 34 B block — this becomes a strong
candidate again. Deleting it would throw away that head start.

Keep the math contract: same `FA_DEQUANT4_Q8_0` formula, f16 values, f32
accumulation. Any revisit must pass the KLD gate (ctx-512 dense control plus the
forced 4K sparse check) and the 16K PPL equality; do not change precision to buy
speed.

## Revisit gate

1. Build a dequant path with roughly one load per 16 elements and occupancy no
   worse than the current per-d staging (LDS ~26 KB).
2. 16K only first: FA per-call must beat the base 36.7–37.2 ms clearly, and
   pp512 must not regress.
3. Stop and ask before any 64K/128K evaluation. The earlier 64K/128K numbers
   (FA 49.09 vs 45.29, 53.52 vs 48.42 ms) are retained for context, not as a
   current result.
4. KLD/PPL/op tests as above; no 16K full-vocab KLD claim (not feasible on this
   host).

## Artifacts

- Branch `archive/iter4-direct-gather` `fda2f760a`; tag `iter4-direct-gather`;
  patch `iter4-direct-gather.patch` (base `igpu` `63dea6ee9`).
- Branch `archive/iter4-staging-probe` `dc48e3749`; tag `iter4-staging-probe`;
  patch `iter4-staging-probe.patch` (on top of the direct gather).
- Original plan, review verdict and tester evidence: this directory.
- Raw 16K/64K/128K logs: direct harness `results/logs/` (`deep-probe-*`,
  `bandwidth16k/`), and `results/TUNING-EVIDENCE-iter4.md`.
- No 64K/128K run was made for the staging probe; the gate was 16K only.
