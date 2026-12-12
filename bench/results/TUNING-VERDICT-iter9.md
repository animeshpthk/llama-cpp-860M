# TUNING-VERDICT-iter9 — HIP FA at 64K, closed by sparse attention

2026-12-12/13. Base of record: `igpu-20261212` (`bf20001a4`, upstream
`0528f5a21c` + 5 patches) unless stated.

## Target

HIP FA was 19 % behind Vulkan at 64K in the dense-vs-dense comparison
(146.65 vs 174.97 t/s), the whole gap in the FA kernel (3.1 vs 4.7 TF).

## What the diagnostics said

1. **Working-set sweep** (`run_ws_sweep_e2e.sh`): marginal FA cost per KV row is
   flat from 4K to 64K (2.79 +/- 0.46 us/row = 3.0 TF, no depth trend). The 64K
   tail is a plateau, not a capacity cliff. The rocprofv3 half of the first
   sweep was invalid (shape-less `deepest`, 10x TF bug) and is superseded.
2. **Roofline** (planner): staging is 24 % of cycles under `nstages=1`, so a
   perfect pipeline caps at ~1.24x on FA (+9 % e2e); the 32-row double buffer is
   arithmetically worse (2.45-2.9 TF) and was rejected.
3. **The pivot**: Qwen4 attention is selected-key (sparse). Vulkan exploited it
   through `sparse-prefill.patch` (+30 % at 64K, measured in this iteration);
   HIP compiled it out (`amd_mfma_available` gate, RDNA has no MFMA). The
   "19 % gap" was dense-vs-dense; against the shipping Vulkan, HIP was ~59 %
   behind.

## What was tried, and the numbers

All at 64K `pp512`, q8_0 KV, `UM=0`, same base.

| arm | t/s | vs dense | numerics | decode |
|---|---:|---:|---|---|
| dense | 152.38 | - | reference | 15.79 |
| local MMA sparse (`GGML_HIP_FA_SPARSE_MMA`) | 231.26 | +51.8 % | 8K PPL 1.8386 (shift) | **7.40 (-51 %)** |
| PR #33992 (kv_rows MMA) | 228.76 | +50.1 % | not gated | - |
| **PR #32741 (sparse tile)** | **225.73 / 245.6 / 241.87 / 249.36** | **+48 % .. +64 %** | 4K KLD max 4e-6, 8K PPL 1.8425 (= dense) | 15.95 / 15.97 (unchanged) |
| local MMA + #32741 | 227.49 | +49.3 % | - | - |

The three are alternative routes to the same work removal, not additive. Our
gate preempted the faster tile path when both were present.

## Decisions

1. **Ship PR #32741** in `patches/series` as `hip-sparse-tile-rdna.patch`
   (9 commits, author Carl Philipp Klemm, `pr:32741` in the manifest). It is
   faster than our variant, numerically exact, and decode-neutral.
2. **Drop the local MMA enablement** from the series. It is slower, shifts 8K
   PPL, and halves decode. Kept only in `src/llama-hip-fa` as an experiment.
3. **Keep iter6/iter7.** Re-measured under sparse at a fixed base
   (`0528f5a21c + #32741`, with vs without): 225.73 -> 245.6, i.e. **+8.8 %**,
   not the +0.8 % their dense-era e2e suggested. Their dense numbers were
   diluted by a 3.49 s denominator and +/-0.7 noise; the op-level gains were
   always real (GDN 1.29x, dsv4 1.84-2.37x).
4. **Base drift is a cost**: current master (`5b65817405`) + the series is
   237.30 t/s, 3.4 % under the `0528f5a21c` build. The delta is the two commits
   in between, one being `#33585` (HIP q8_0 signedness). It is a correctness
   fix, so the base is not pinned; the tag records the measured number.

## Method lessons

- **Prior-art check before implementation.** Two days of MMA work were
  discarded because #32741 was checked after, not before. Now `AGENTS.md`
  rule 8 and `TUNING-ROLES.md` "Prior art first".
- **A KLD gate can silently not test the change.** `-c 512 --chunks 4` never
  reaches the 4096 floor, so the sparse path never ran; the gate compared dense
  to dense. Force the path (`..._RATIO=0 ..._MIN_KV=0`) for the numerics gate.
- **Measure decode on any FA patch.** The local variant halved it; the metric
  was one line away from the prefill number.
- **Watch the denominator.** A 30 ms saving is 0.9 % of a dense prefill and
  1.4 % of a sparse one; ranking by old percentages would have dropped iter6/7.
