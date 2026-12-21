# TUNING-VERDICT — iter36 (Stage 1 candidate review)

Verdict: **accept** (Stage 1 implementation accepted; proceed to Stage 2 GPU
matrix / tester). No blocking findings. Final patch acceptance remains
conditional on the pre-registered Stage 2 gates in
`bench/results/TUNING-PLAN-iter36.md` (quality/exactness, paired deep decode,
less-work proof, guards/GTT/graphs).

Scope reviewed: plan `bench/results/TUNING-PLAN-iter36.md`, state
`/tmp/opencode/iter36/state.json`, evidence
`bench/results/TUNING-EVIDENCE-iter36.md`, diff
`/tmp/opencode/iter36.diff` (sha256 `d01cf56a...`, 3 files, +210/−11) and the
worktree `/var/home/fine/llama-swap/bench/direct/src/llama-iter36` at base
`d830ee1d3` (branch `iter36-dflash2-fullblock-verify`), plus static proof
`/tmp/opencode/iter36-objcmp.txt`, remap note
`/tmp/opencode/iter36-remap/fail-explanation.txt`, libggml note
`/tmp/opencode/iter36-libggml-hip.txt`, SHAs `/tmp/opencode/iter36-shas.txt`,
build log `/tmp/opencode/iter36-build.log`.

## Plan conformance (checked first)

The diff implements exactly the approved host/common mechanism, default-off:

- **Options/params**: `common/common.h:354-355` adds `adaptive` and
  `full_block` booleans default `false`; `common/arg.cpp:4329-4342` adds
  `--spec-draft-adaptive` (`LLAMA_ARG_SPEC_DRAFT_ADAPTIVE`) and
  `--spec-draft-full-block` (`LLAMA_ARG_SPEC_DRAFT_FULL_BLOCK`) as void flags;
  env parsing uses the existing `handler_void && is_truthy(value)` path
  (`arg.cpp:813-815`), so unset/`0` leaves the baseline behavior unchanged.
- **Adaptive scaffold**: `common/speculative.cpp:1073-1074,1117-1122,1196-1264`
  ports the iter34 policy with unchanged constants
  `alpha=0.25/init=1.0/floor=0.10/probe=0.25`; LiliCorr is excluded
  (`type != COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR`). `begin()` resets per-seq
  EMA/last-draft (`:1285-1286`); each draft attempt clears `last_draft`
  (`:1431,1648,1854`); `accept()` ignores `is_other`, clamps
  `a=min(n_accepted,last_draft)`, updates positions `[0,last_draft)`, probes
  `last_draft` only on full accept while `< params.n_max`
  (`:1517-1535`); `adaptive_width` is the longest prefix with rate ≥ floor,
  clamped to `[max(1,n_min), n_max]` (`:1222-1234`); shared batch width is the
  max across drafting sequences (`:1236-1248`). `accept()` is a no-op off path
  (`:1518`); no EMA allocation/log/extra state when off (`:1117-1122`).
- **DFlash2 geometry/truncation**: `common/speculative.cpp:1861-1872` computes
  `n_verify_max = min(params.n_max, block_size-1)`, policy width from shared
  `draft_width()` or `params.n_max`, and `n_block_len = full_block ? block_size
  : n_draft_batch + 1` — generic from the existing `dflash.block_size`
  metadata (`:1059-1069`; same key loaded into
  `hparams.dflash_block_size` in `src/models/dflash.cpp:35`), no model/layer
  hardcoding. With `full_block`, each drafting seq adds `block_size` tokens
  (`:1899-1902`), so conv/selector see `tokens_per_block == block_size`
  (`src/models/dflash2.cpp:53-116,120-213`); the returned walk is bounded by
  `n_verify_eff` (`:1946`), the lattice row indexing is unchanged
  (`:1947`), and the existing `p_min` break stays inside the prefix
  (`:1953-1966`) — `p_min=0`/greedy skips the softmax entirely as baseline.
  Non-fit full blocks are safely declined per sequence before batch add
  (`:1880-1883`), leaving `i_block_beg=-1` and empty result (no unwritten
  buffer read); all-fail returns at `:1905-1907`.
- **EMA semantics**: `record_last_draft` (`:1256-1264`) records the actual
  returned/verified prefix (`result.size()` after policy width, `p_min` break,
  `n_min` clear and `dp.n_max` cap) for DFlash, DSpark and DFlash2
  (`:1513,1766,1778,1812,2002`), fixing iter34 verdict finding 4; unreturned
  positions are never treated as misses.
- **Warnings**: DFlash/DSpark/LiliCorr get a warning and keep baseline geometry
  when `full_block` is set (`:1077-1080`); DFlash2 warns when `adaptive` is on
  without `full_block` (`:1081-1084`); non-DFlash-family types warn once and
  ignore both flags (`:3578-3600`). Only one warning path fires per config set.
- **Off path unchanged**: `adaptive_n=false`, `full_block=false` gives
  `n_draft_batch=params.n_max`, `n_block_len=n_max+1`, and the explicit
  `n_verify_eff = n_block_len - 1` preserves the baseline loop bound
  (`:1893-1896`); the wrapper's `dp.n_max` truncation remains the tail cap
  (`:3849-3858`). No server/model/kernel/CMake/harness change.
- **Plan typo/scope check**: only `common/common.h`, `common/arg.cpp`,
  `common/speculative.cpp` differ; Stage 0 baseline proxy (evidence
  `:12-53`) passed as recorded (identical `2e2f13fc...` digests, d64K decode
  +14.3%, no OOM, no graph reallocs). Stage 1 build/static proof is complete:
  build `BUILD_RC=0` / `DUAL_OK`, object set 174/174, device metadata 164/164,
  device `.text` 164/164 (82 raw + 82 exact prefix-map remaps, 0 CUID-layout
  exceptions), outer `.text` 174/174, symbols controlled 164/164
  (`iter36-objcmp.txt:1-5`). The literal `libggml-hip.so` SHA difference is
  path/CUID metadata only and the controlled equivalence exception was
  recorded in evidence before Stage 2 GPU work (evidence `:74-82`,
  `iter36-libggml-hip.txt`). No test-backend-ops needed for host/common-only
  change.

## Correctness / edge-review notes

No blocking bug found. Checked shapes/strides, dtype/alignment, state ordering,
multi-slot, context fit, wrapper interaction, p_min/n_min/dp.n_max interaction,
replay/checkpoint state, and off-path. Items worth recording, all non-blocking:

- **Info — Stage 0b acceptance margin is narrow**: d64K `p_min=0.75` gave
  accepted 35 vs 40 and mean len 2.67 vs 2.82 (−5.4%) with identical digest and
  +14.3% decode; it is not the iter34 shrink signature (rounds 21 vs 22, not
  rising) and clears the pre-registered Stage 0b stop conditions, but Stage 2c
  /2d must show the adaptive full-block policy preserves accepted tokens / 22
  rounds as planned (`TUNING-EVIDENCE-iter36.md:43-53`,
  `common/speculative.cpp:1517-1535,1946-2002`).
- **Low — off-path static/log probe not recorded in evidence**: Plan Tier-0
  (`TUNING-PLAN-iter36.md:354-355`) asks for an off-path static/log check (env
  unset/`0` starts no new adaptive/full-block INFO line; invalid/unsupported
  probe warns once). Source inspection confirms the gating
  (`common/speculative.cpp:1077-1084,1117-1126,3578-3600` and
  `common/arg.cpp:813-815`), and Stage 2a logs will verify on/off lines, but
  the explicit host-only probe result is absent from the evidence file. Record
  it in the Stage 2 log/evidence package; not a code defect.
- **Low — LiliCorr adaptive request is silently ignored**: `adaptive_n` excludes
  LiliCorr (`common/speculative.cpp:1074`) and no warning is emitted for
  `adaptive` on LiliCorr (warning loops only cover non-DFlash family
  `:3578-3600` and DFlash2-without-full-block `:1081-1084`). Matches the plan's
  "LiliCorr keeps its full-block scorer" and the measured matrix does not touch
  LiliCorr; optional one-line warning would be clearer.
- **Low — run-state serialization**: EMA arrays/last-draft are not part of
  speculative `get_state`/`set_state` (base no-op,
  `common/speculative.cpp:217-218`), so slot-file/checkpoint restores do not
  carry adaptive width state; this only affects policy width selection after a
  restore and not greedy output (which Stage 2 digest gates verify), and
  `begin()` resets per request (`:1285-1286`).
- **Low — `dp.n_max` cap vs `n_min` clear ordering on the enabled path**:
  enabled paths apply `dp.n_max` to `n_verify_eff` before the `n_min` clear
  (`:1889-1897,1995-2002`), whereas baseline caps in the wrapper after the
  `n_min` clear (`:3849-3858`). If `0 < dp.n_max < n_min` near the context tail
  the candidate returns no draft where baseline returns `dp.n_max` tokens. The
  plan explicitly defines the effective returned width as
  `min(policy/params.n_max, dp.n_max)` then `n_min` clearing, and default-off
  preserves baseline exactly via `:1893-1896`; watch only near end of
  generation in Stage 2 logs.

## Measurement contract / staging

- Stage 0a/0b used the baseline binary with only env `p_min` proxy, no diff;
  raw runs under `$BENCH_ROOT/results/runs/iter36-s0-*` per evidence, digests
  identical to baseline `2e2f13fc...`, no OOM/reallocs.
- Stage 2 matrix in the plan remains appropriate: Tier-0 Gemma KLD/E4B PPL
  generic controls, Muse greedy digest gates on shallow/d16K/d64K (the only
  path exactness gate for DFlash2), Stage 2a shallow off/on digest+guards,
  2b fixed-width fb5/fb7 full-block geometry falsifier, 2c d16K adaptive
  screen, conditional 2c-pre, 2d deep `off,on,on,off` paired block with second
  block near threshold. Accept criterion is the project's Path 1/Path 2 with
  strictly-less-work trace proof; deep traces forbidden; GTT deep headroom
  ~42.7 MiB must be watched. No extra arms/constants proposed.
- If Stage 2 clears, scribe obligations remain: `no-pr` manifest entry +
  justification, `patches/series`, STACK/HISTORY/HANDOFF/result doc,
  BENCHMARKS/README per AGENTS rules; no model/GGUF/binary/scratch in repo.
