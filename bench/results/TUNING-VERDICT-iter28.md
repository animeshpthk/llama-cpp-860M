# TUNING-VERDICT — iter28

**Final reviewer verdict: accept the probe diff for measurement only.** Reviewed
read-only; no GPU/build run by the reviewer. The probe was later rejected at
Tier-4 e2e and discarded (see `TUNING-EVIDENCE-iter28.md`).

## Initial review: revise

- **Mechanism/implementation sound:** the sequential K-then-V LDS staging,
  per-head KQ register/shfl broadcast, rolled loops, and 125 VGPR/56 SGPR
  spill-free occupancy-5 kernel were inspected as preserving each query head's
  baseline `fattn-vec` arithmetic and reduction order. Barriers/LDS aliasing
  and generic eligibility were sound.
- **Blocker — Stage-0 perf fixtures/filters not runnable through `run.py`:**
  the plain F16 perf row was a prefix of existing SWA rows (3 matches), and
  GQA4/GQA6/GQA8 rows differed only in bracketed `nr23=[...]` fields that fail
  `run.py op`'s dual regex (`-p`) / literal row-filter semantics.
- **Minor fixes requested:** add baseline-parity `ggml_cuda_pdl_sync()`, mark
  unused `s32`, require baseline `ggml_cuda_get_fattn_vec_case(...) != nullptr`
  in eligibility, and report build wall-time delta.

## Re-review: accept

- **Fixture blocker resolved without changing `bench/run.py`:** added removable
  test-only `test_flash_attn_ext_iter28_tag` subclass appending
  `,iter28_tag=N` to `vars()`; the five perf fixtures are uniquely selected by
  `--case iter28_tag=1..5` (regex-safe and literal-unique). Eval siblings stay
  plain. Verified one-row selection for all five tags via `run.py op`.
- **Minor fixes verified:** PDL sync placement, unused-var handling, baseline
  vec-case eligibility gate, and reported compile/relink wall times (new TU
  standalone 2.23 s; incremental dual rebuild 42.13 s).
- **Tier-0 static:** 172 existing objects unchanged; new object contains only
  `flash_attn_ext_vec_gqa<128,1,Q8_0,Q8_0,...>`; new kernel 125 VGPR / 56 SGPR,
  0 spills, 0 private, 23,808 B LDS, 3,214 instructions, occupancy 5 matching
  baseline vec; smoke correctness passed at gates 0/1 and invalid value warns
  once/off.
- **Tester caveats recorded:** use `--case iter28_tag=N` for Tier-2 perf
  (plan's bracket-containing literals remain incompatible with run.py);
  eval `--test` filter remains valid. Remove the tag subclass, perf fixtures,
  and (unless adopted) eval siblings before any production patch.
