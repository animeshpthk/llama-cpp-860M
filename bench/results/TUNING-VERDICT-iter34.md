# TUNING-VERDICT — iter34

**Verdict: accept** (Stage-1 candidate diff/build review; no GPU run or code edit by
reviewer). The diff implements exactly the pre-registered default-off per-position
adaptive draft-length policy for the DFlash-family drafters. One pre-GPU
bookkeeping condition must be recorded: the literal `libggml-hip.so` SHA-equality
sentence in the plan is not met because of embedded worktree path/CUID metadata;
the 174/174 object proof establishes the Tier-0 intent and should be recorded as
the controlled `CONTROLLED_PASS_CUID_LAYOUT` exception (iter32/iter33 precedent)
before the tester starts Stage 1.

Reviewed artifacts: plan `bench/results/TUNING-PLAN-iter34.md`, state
`/tmp/opencode/iter34/state.json`, diff `/tmp/opencode/iter34.diff`, worktree
`/var/home/fine/llama-swap/bench/direct/src/llama-iter34` (branch
`iter34-muse-adaptive-draft`, base `d830ee1d3`), build log
`/tmp/opencode/iter34-build.log`, SHAs `/tmp/opencode/iter34-shas.txt`,
objcmp `/tmp/opencode/iter34-objcmp.txt`, remap
`/tmp/opencode/iter34-remap-{run.log,list.txt}` and
`/tmp/opencode/iter34-remap/fail-explanation.txt`, libggml note
`/tmp/opencode/iter34-libggml-hip.txt`, Stage-0 raw runs
`$BENCH_ROOT/results/runs/iter34-s0-*`.

## Plan conformance (verified)

- **Scope/files:** diff touches only `common/common.h`, `common/arg.cpp`,
  `common/speculative.cpp`; no `ggml/`, model, shader, CMake or harness change.
- **Default-off env gate:** `common/common.h:354` adds
  `bool adaptive = false`; `common/arg.cpp:4329-4335` adds
  `--spec-draft-adaptive` with the planned help/examples and
  `.set_env("LLAMA_ARG_SPEC_DRAFT_ADAPTIVE")`. `common/arg.cpp:813-815` applies a
  void handler only on a truthy env value (`is_truthy` at `:1325-1327` accepts
  `1`/`true`/`on`/`enabled`, so env `0`/unset stays off). With adaptive off:
  `draft_width()` returns `params.n_max` (`speculative.cpp:1221-1222`),
  `init()` allocates/logs nothing (`:1107-1112`), `accept()` is a no-op
  (`:1491`), and `begin()` reset is a no-op (`:1198`). No behavior change on the
  off path; only trivial host branches are added.
- **Exact pre-registered policy (not a different controller):**
  `speculative.cpp:1188-1191` fixes `alpha=0.25`, `init=1.0`, `floor=0.10`,
  `probe=0.25`; `adaptive_width()` (`:1206-1218`) takes the longest leading
  prefix `rate[i] >= floor`, clamps to `[min(n_max, max(1,n_min)), n_max]`;
  `accept()` (`:1490-1508`) uses `w=last_draft[seq]`, `a=min(n_accepted,w)`,
  EMA per position over `[0,w)`, probe `rate[w] += 0.25` only on full accept
  `a>=w && w<n_max`, clears `last_draft`, and ignores `is_other`/invalid seqs.
  No strix accepted-count EMA, no cost-fit/sweep, no zero-width draft.
- **DFlash / DSpark / DFlash2 only:** `adaptive_n = params.adaptive && type !=
  COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR` (`:1073-1074`) in the DFlash base;
  all three drafters call `draft_width()` and use the shared `n_draft_batch`
  (`DFlash :1413-1428`, `DSpark :1630-1660`, `DFlash2 :1828-1844`). DFlash2's
  `n_block_tokens = n_draft + 1` and result loop use the adaptive value
  (`:1844`, `:1893-1940`); DSpark's `n_block_tokens = n_draft + (sample_from_anchor
  ? 0 : 1)` is preserved (`:1660`).
- **Shared width / last_draft / begin:** `draft_width()` (`:1220-1240`) takes
  the max `adaptive_width` over `dparams[seq].drafting`, records
  `last_draft[seq] = n_draft_batch` for every drafting seq, returns 0 when none.
  `last_draft` records the shared batch width actually used, not a per-seq
  width; state is allocated after `init()` clamps `n_max` (`:1098-1112`).
  `begin()` resets rates/last_draft (`:1261-1262`); DSpark/DFlash2 overrides
  call the base `begin()` (`:1614`, `:1815`).
- **MTP/simple/eagle3/ngram warning:** `common_speculative_init`
  (`:3523-3539`) warns once and breaks on the first enabled non-DFlash-family
  config (SIMPLE, EAGLE3, MTP, all five NGRAM types); those paths are otherwise
  untouched. LiliCorr is excluded from adaptation (`:1074`), keeps its
  full-block `block_size` scorer (`:2003-2082`), and is documented in comments
  (`:1073`, `:1182-1187`).
- **Wrapper/is_other:** `common_speculative_accept` (`:3833-3866`) invokes
  `impl->accept(seq,n_accepted,false)` only on `impl_last[seq]` and passes
  `is_other=true` to all other impls; the DFlash `accept()` ignores `is_other`,
  matching the plan and keeping `t_accept_us` around the EMA update host-only.
- **Genericity/allocations:** no model/layer/expert/shape hardcoding; configured
  `n_max` remains the bound for allocations, output limits, `n_rs_seq` and
  draft/slot state; adaptive returns at most `n_max` and never changes accepted
  target tokens directly.

## Findings by severity

### Major (process/Tier-0 gate; not a code defect) — record waiver before GPU

1. **Literal `libggml-hip.so` SHA gate is not met; the intent is proven.**
   `TUNING-PLAN-iter34.md:431` and `:590-591` pre-register “`libggml-hip.so` SHA
   unchanged vs baseline `1db9ef3d...`”. Candidate SHA is
   `3c5d43ca1088d4738dade68283275fef33eff930a8c55604832176702f52a3b9`
   (`/tmp/opencode/iter34-shas.txt:2`; baseline `1db9ef3d...` at `:8`).
   `/tmp/opencode/iter34-libggml-hip.txt:8-15` attributes the difference to
   embedded absolute source paths and compiler-generated `__hip_cuid_*` symbol
   names (candidate worktree path is 20 bytes longer). The controlled proof is
   strong: `/tmp/opencode/iter34-objcmp.txt:1-7` reports 174/174 object set,
   174/174 outer `.text` equal, 164/164 device `.note` metadata equal, 164/164
   controlled symbol sets equal, 164/164 device `.text` equal (82 raw + 80 exact
   `-fmacro-prefix-map` recompiles with `fails=0`, `/tmp/opencode/iter34-remap-run.log:1-10`,
   + 2 `CONTROLLED_PASS_CUID_LAYOUT`), `device_text_fail=0 symbols_fail=0`.
   The two controlled passes are explained in
   `/tmp/opencode/iter34-remap/fail-explanation.txt:11-27` (same symbol sets,
   same instruction sequences, differing words only PC-relative immediates with
   a uniform CUID layout-shift delta; same artifact accepted for iter32).
   **Judgment:** this violates the plan’s literal SHA sentence but satisfies the
   Tier-0 code requirement (no device/kernel/model/CMake change; only common
   files changed). Required action: record this as an explicit controlled
   equivalence exception in `TUNING-EVIDENCE-iter34.md` before the Stage-1 GPU
   run; if a literal SHA is required, the plan text must be amended (a different
   worktree path cannot reproduce the baseline link SHA without a build-config
   change, which the plan forbids). No source change requested.

### Medium (measurement-prior / budget risk, not a diff defect)

2. **The deep d64K prior is weaker than the plan’s central arithmetic.**
   Stage-0 raw `/var/home/fine/llama-swap/bench/direct/results/runs/iter34-s0-fixed5-d64k`
   vs `iter34-s0-fixed15-d64k`: fixed width 5 (an upper bound on verify-row
   saving) gave `predicted_per_second` 5.9836 vs 6.0000 t/s (**−0.27 %**, within
   noise), `predicted_ms` 10528.8 vs 10500.7, digest identical
   (`2e2f13fc...`); d16K fixed 5 was +12.4 % (7.77 vs 6.91 t/s), also identical
   digest. The lv4 curves are front-loaded (d64K `acc_rate_per_pos`
   `[0.818,0.455,0.364,0.182]` then zero; d16K `[0.818,0.455,0.318,0.136,0.091]`)
   so the controller should become active, but with `alpha=0.25` and `init=1.0`
   a never-accepted position needs `0.75^9 ≈ 0.075 < 0.10` (9 rounds) before it
   drops below floor; over the ~22 draft rounds at d64K the average width is
   therefore well above fixed 5, i.e. adaptive work saving is smaller than the
   fixed-5 upper bound that was already flat at d64K. Stage-1b (d16K) can still
   pass strongly; planners/testers should not expect the Stage-1b pass to imply
   a deep ≥0.5 %/≥5 % result, and the pre-registered deep stop/accept rules
   remain the decider.

### Low / non-blocking notes

3. **DSpark skip/early-return `last_draft` state (latent CLI/error-path edge).**
   `common/speculative.cpp:1220-1240` sets `last_draft[seq_id]` for every
   `drafting` seq inside `draft_width()`, before the DSpark loop skips a seq
   with missing Markov state (`:1641-1645`) or context overflow
   (`:1662-1665`), and before early returns on empty batch/failed
   `llama_process` (`:1442-1446`, `:1696-1700`, `:1857-1861`). In the measured
   server path an empty `spec_draft` produces no `common_speculative_accept`
   call (`tools/server/server-context.cpp:5336-5340`, `:5418`), so no rate decay
   occurs; however `examples/speculative-simple/speculative-simple.cpp:299`
   calls `common_speculative_accept(seq, 0)` after an empty draft, and if
   `impl_last[seq]` survives from a prior round the DFlash `accept()` would
   decay positions `0..w-1` for a round that drafted no block. This matches the
   plan’s literal wording (“record `last_draft` ... before early return
   (including the DSpark context/overflow skip paths)”, `TUNING-PLAN-iter34.md:318-321`)
   so it is not a conformance failure, but a per-round `drafted` flag or
   clearing `last_draft` on skipped/early-return paths would better match “the
   block width actually drafted, for censoring”. Optional production hardening,
   not a Stage-1 blocker.

4. **Censoring width vs `dp.n_max` truncation / `p_min` early stop.**
   `accept()` uses the nominal shared width `last_draft` (`speculative.cpp:1494-1507`)
   even when `common_speculative_draft` truncates the result to the slot’s
   `dp.n_max` (`:3788-3796`; near context/remaining-token limits) or a drafter
   stops early on `n_min`/`p_min`/confidence. Positions never proposed in that
   round can be counted as misses in the EMA. The plan defines `last_draft` as
   the block width, Muse uses `p_min=0`, and the effect is limited to response
   tails, so this is an accuracy/edge note, not a blocker.

5. **LiliCorr help vs comment.** `common/arg.cpp:4331` help says “only
   DFlash-family drafters” without naming LiliCorr as excluded/full-block;
   the source comments do document it (`common/speculative.cpp:1073`,
   `:1182-1187`), satisfying the plan’s “help/comment” wording. Consider adding
   the LiliCorr note to the help string when this becomes a production patch.

6. **Build-log completeness.** `/tmp/opencode/iter34-build.log` ends at
   `[664/665] Linking ... test-mtmd-model` (`:1209`) without a visible
   `[665/665]` line; `/tmp/opencode/iter34-shas.txt` and the binary/object
   proofs confirm the build completed with the reported rc0. Record the final
   build rc/completion line in the evidence note.

## Exactness / quality / staging contract

- The diff is host/common only and changes no arithmetic on the target path;
  exactness risk is the pre-registered width-dependent target-verify batch
  non-invariance. The plan retains the hard greedy-digest gates (shallow
  Stage-1a `message_sha256` off==on; d64K off==on==iter30 baseline
  `2e2f13fc...`; Stage-0 fixed-5/fixed-15 identical digests already observed),
  Gemma same-binary KLD control floor, and E4B `ppl --ub 1` control. No relaxed
  gate is requested by this diff.
- Staging remains correct: Stage-1a shallow and Stage-1b d16K cheap screens run
  before Tier-1 d64K fills; tester-only GPU ownership, `bench/run.py` only,
  `gpu-first`, `MemoryMax=27G`, no build/busy jobs. Stage-1 must verify the
  server log `adaptive draft length: per-position ...` line appears only with
  `LLAMA_ARG_SPEC_DRAFT_ADAPTIVE=1`, lv4 mean drafted tokens/round drops on
  `on`, `graph reallocs` do not increase, and off digest equals baseline; the
  plan’s pre-registered guard/stop cells remain the decider.
- No manifest/series/doc change is due at Stage 1; production-patch bookkeeping
  remains post-acceptance per the plan.

## Next action

Proceed to the approved Stage-1a/1b tester matrix using the candidate build in
`/var/home/fine/llama-swap/bench/direct/src/llama-iter34/build/bin`, after
recording the Tier-0 `libggml-hip.so` controlled-path/CUID equivalence
exception in `TUNING-EVIDENCE-iter34.md` (finding 1). Reviewer performed no
code edits and no GPU/benchmark run.
