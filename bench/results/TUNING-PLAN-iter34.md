# TUNING-PLAN — iter34

Status: **planned; implementer has not built and tester has not run the GPU.**
Active checklist item `muse-adaptive-draft-length` (high/ongoing). The task is
narrowed to **one mechanism**: a default-off, generic, per-sequence adaptive
draft-length policy for the DFlash-family block drafters, tested on Muse
Glimmer 1.5 Q4_K_XL + DFlash2 Q4_K_M at shallow real-chat and long context
(d64K measured; d128K/384K remain unmeasured). No kernel, model, draft-weight
or config change; no MTP enablement. The baseline source worktree
`/var/home/fine/gitclones/igpu-build` HEAD `d830ee1d3` (upstream `075e6c75d9` +
6 patches) and binaries `/var/home/fine/gitclones/llama-cpp-860M/build-igpu/bin`
(build13526) stay untouched. The `tester` subagent is the only GPU owner and
runs only `bench/run.py`; scratch is `/tmp/opencode/iter34*`; raw runs go to
`$BENCH_ROOT/results/runs/iter34-*`; the probe worktree is
`$BENCH_SRC/llama-iter34`, branch `iter34-muse-adaptive-draft`, created from
`d830ee1d3`; final diff `/tmp/opencode/iter34.diff`.

## Target

**Muse Glimmer 1.5 30B Q4_K_XL + DFlash2 Q4_K_M draft length on long-context
decode (`d64K` measured, 384K projection/caution only).**

Why this is the largest remaining Muse deficit (measured in
`bench/results/MUSE-DFLASH-PIPELINE-2026-12-20.md`,
`bench/results/TUNING-EVIDENCE-iter30.md`,
`bench/results/MUSE-PROFILE-2026-12-19.md`,
`bench/results/DRAFT-BENEFIT-2026-12-19.md`):

- Deep d64K (`--depth-prompt 65504`, actual `prompt_n=65503`, corpus prompt,
  ctx393216, q8_0/q8_0, Q4 mmproj, DFlash2 `n_max=15`): prompt fill
  **804.96 s = 81.37 t/s**; decode `predicted_ms=11,312.96 ms` for 64 tokens =
  **176.8 ms/token (5.57 t/s server timing)**. Acceptance is **39/321 =
  12.15 %**, mean len **2.70** (23 rounds, 1.70 accepted drafted tokens/round).
  Deep steady generation shares: **target verify 87.2 %** (9,444 ms / 23 =
  410.6 ms/round), **draft 10.9 %** (1,176 ms / 23 = 51.1 ms/round), residual
  1.8 % (192 ms); steady generation wall 10,832 ms for 64 tokens =
  **169.3 ms/token**. A fixed width 15 drafts ~14-15 tokens per round while
  only ~1.7 are accepted; every rejected tail row is paid in both the draft
  block and the target verify batch.
- Shallow real-chat (`bench/server_prompts.json --chat`, ctx393216, n_max15):
  **10.50/10.27 t/s** (iter30 interleaved, run.py server value), acceptance
  **43.5 %** (54/124, mean len 7.00); D7 measured **9.30/9.38 t/s** and no-draft
  **4.56/4.56 t/s**. The shallow per-position acceptance curve from the lv4
  stats is front-loaded then floors near 0.222:
  `(1.000, 0.889, 0.556, 0.444, 0.444, 0.444, 0.333, 0.333, 0.222 x7)`.
  This is the curve the adaptive policy must not regress.
- Why adaptive length is still the lever after iter29/iter30: iter29 rejected
  D128 GQA16 prefill-attention width/tile (`+8.5 %` to `+125 %` slower);
  iter30 rejected a DFlash cache/pipeline patch (target verify dominates,
  draft is the only ≥10 % stage and no generic exact ≥40-50 % removal exists;
  #34109 adaptive length was explicitly left as a separate untested policy
  follow-up). `MUSE-PROFILE` d64K decode is 91.3 % in Q4_K matvec at the
  bandwidth roof; the only depth-growing decode cost is attention
  (`flash_attn_tile` 0.73/4.86/14.37 ms/token at d0/16K/64K), which makes
  each extra verify row cost ~14 ms at d64K. No higher-priority backlog item
  is queued (`bench/HANDOFF.md`); iter32 PLE advice and iter33 decode
  prefetch were both rejected at Stage-0.
- Metric caveat: at d64K the request wall is 816.4 s, of which prompt is
  805.0 s and decode is 11.3 s. `run.py server` summary `value` is
  `predicted_n / request wall` (0.08 t/s) and is **prompt-dominated**; the
  pre-registered deep endpoint is the server decode timing
  (`predicted_ms` / `predicted_per_second` in the JSONL, and the lv4
  draft/acceptance counters), with prompt `prompt_ms` as a no-regression
  guard. A 10 % decode gain moves the d64K request wall by ~0.14 %; this is
  stated up front rather than measured against an unreachable request-wall bar.

## Prior art

Prior-art check at planning time (2026-12-20): upstream open PRs/issues
(searched adaptive/speculative draft length, DFlash, MTP), `halo-box/
strix-llama.cpp` at `0d74e79f` (`$BENCH_SRC/llama-strix`), and baseline
absence. Implementer must re-check exact symbols/lines in
`$BENCH_SRC/llama-iter34` and verify via `git merge-base --is-ancestor` that
nothing cited as merged is missing; no merged upstream adaptive-DFlash commit
is claimed here.

| ref | what it does / measured result | decision for this iteration |
|---|---|---|
| strix `--spec-draft-adaptive` — [`common/speculative.cpp` @0d74e79f](https://github.com/halo-box/strix-llama.cpp/blob/0d74e79f9a7c06806e15ae029ca9e3b841b21031/common/speculative.cpp), fields/EMA lines 204-273, shared `draft_width()` lines 1427-1467; [`common/arg.cpp` lines 4379-4385](https://github.com/halo-box/strix-llama.cpp/blob/0d74e79f9a7c06806e15ae029ca9e3b841b21031/common/arg.cpp); merge `207a91bc11bf` moved width into base helper after DFlash/DSpark/DFlash2/LiliCorr split | Per-sequence `acc_ema` of accepted count, `n_want=lround(acc_ema)` clamped to `[max(1,n_min),n_max]`; full accept (`n_accepted >= n_drafted`) adds +1 probe; reset at `begin`; batch width = max over drafting seqs; applied to DFlash/DSpark/DFlash2/MTP. README advertises speeds MTP/DFlash. **No gfx1152 measurement; code comment says "ema+1" but code uses `lround(acc_ema)` with no +1.** | Adopt the **option/gating scaffold and shared-width mechanics** (CLI `--spec-draft-adaptive`, env `LLAMA_ARG_SPEC_DRAFT_ADAPTIVE`, reset in `begin`, update in `accept`, equal block width across sequences, clamp to configured `n_max`). Do **not** adopt the accepted-count sizing verbatim: arithmetic on the measured shallow per-position curve puts its equilibrium width at ~5 (D7 is already 11 % slower than D15), so it would regress shallow 43.5 %/10.5 t/s. |
| strix PR [#102](https://github.com/halo-box/strix-llama.cpp/pull/102) (closed/outdated, `5557093`) | Cost-aware MTP draft length: online per-width verify cost/draft time, per-position acceptance, chooses width maximizing expected tokens/time; gfx1151 Qwen3.8-27B server: vs stock adaptive **+19.7 %** d0 and **+26.3 %** d32000 but **both 95 % CI cross 0** (`[-19.3,+58.6]`, `[-9.4,+62.0]`); informal +11 %; correctness note: **greedy prose diverges at step 61**, and stock fixed `n_max3` diverges at step 97 on a 13480-token prompt (verify not width-invariant on that tree) | Prior art for cost-aware selection and for the width exactness risk. Not ported as a whole this iteration (MTP-only, 100+ lines of cost fitting, unresolved gains, and not yet validated on Muse). Cited as the direction if the acceptance-floor policy is active on deep but leaves speed on the table, and as a hard warning for exactness gates. |
| upstream [#34109](https://github.com/ggml-org/llama.cpp/issues/34109) (open, Backlog) | Feature request "adaptive draft length for DFlash-family"; author's local patch: EMA of accepted count per seq, reset at begin, clamp n_min..n_max, sizes block as EMA rounded plus allowance, `LLAMA_DFLASH_ADAPTIVE=0` opt-out; M5 Pro Qwen4-35B-A3B Q4_K_M + DFlash2: n_max7 prose 45.1 t/s vs 58 no-draft (227/1981); adaptive 62.4 prose, 53.0 story, code 83.5 (vs fixed 80.6-83.7). Comments: frozenblade notes adaptive rarely consistently beats best static cap and should fold into ANS; HamsterPark measured per-round length 18.97/17.15 t/s vs best fixed 18.69/17.66 (T0/T1), 18-23 % faster than whole block but equal to tuned `n_max + p_min`, and uses **per-position acceptance + online timing** | Confirms the opportunity (whole-block waste on poor content) and the failure mode (acceptance-only EMA ≈ tuned fixed, can lose on high-acceptance content). No merged code; our policy is a reduced per-position acceptance-floor controller, not a full cost-fit model. |
| upstream [#33429](https://github.com/ggml-org/llama.cpp/pull/33429) (open) | Adaptive Node Selection (ANS): selects prefix **after** drafting using per-token confidences and calibrated cycle times; `--spec-draft-n-max` fixed base; measured `-12.9 %/-18.6 %/+1.3 %` vs best fixed for Bolt/Qwen3.6/Lightning without companions, positive only with #31156/#34702; needs calibration file | Different mechanism (post-draft pruning, not draft length) and open; not an arm this iteration. |
| upstream [#25726](https://github.com/ggml-org/llama.cpp/pull/25726) (open POC), [#27210](https://github.com/ggml-org/llama.cpp/pull/27210) (closed), [#33352](https://github.com/ggml-org/llama.cpp/pull/33352) (open) | MTP-only adaptive heuristics (#25726 threshold/bias heuristic, does not work with `n_min=0`; #27210 climb/drop-pressure MTP state machine, closed unmerged); #33352 is ngram-suffix adaptive length, not DFlash | Not eligible/evidence; no MTP change. Do not silently enable MTP. |
| baseline `d830ee1d3` | `common/common.h` `common_params_speculative_draft` (L350-379) has no adaptive field; `common/arg.cpp` has `--spec-draft-n-max` (L4232-4241) and `--spec-draft-n-min` (L4242-4248) but no `--spec-draft-adaptive`; `common/speculative.cpp` DFlash family `draft()` uses fixed `params.n_max` (base L1316/1336, DSpark L1545, DFlash2 L1693/1713); base `accept()` is a noop (L1398-1400); wrapper `common_speculative_accept` L3684-3718 | Baseline has no adaptive policy; this is a port/adaptation, not a duplicate. |

Line numbers above are from the 075e-layout copy (`$BENCH_SRC/llama-latest`);
the implementer must confirm exact lines/symbols in `$BENCH_SRC/llama-iter34`.

## Staged plan

**Kind: narrowed mechanism, exploration-first transfer/quantification
(proof before build).** Prior art and the iter30 profile isolate one
mechanism (adaptive DFlash block length for long-context decode), but two
things are not settled by existing evidence and must be falsified cheaply
before a production patch is built: (1) the **deep per-position acceptance
curve** was never logged (iter30 deep used `-lv 3`, only aggregate 12.15 %
and mean len 2.70), so we do not know whether truncation removes real tail
waste or just accepted tokens; (2) changing the target verify batch width
may change greedy output (strix #102 reported width non-invariance) or add
graph rebuilds. The cheapest decisive probe is to run the **existing
baseline binary** at `--spec-draft-n-max 15` vs `--spec-draft-n-max 5` with
`-lv 4`: no source change, no build. Only if it proves a truncation lever
(and digest identity) do we build the small production candidate.

Each stage has a proof path, budget, and stop/continue rule; a stage that
contradicts the hypothesis returns to the planner (no improvisation).

### Stage -1 — CPU/source proof (no GPU, ≤15 min, no diff)

- **Question/hypothesis:** the policy lever exists in baseline source and the
  shallow measured curve predicts a shallow-safe, deep-truncating controller;
  baseline lacks adaptive code; the env gate path works without harness edits.
- **Cheapest decisive experiment:** read `$BENCH_SRC/llama-iter34` (created
  only at Stage 1; for Stage -1 inspect `$BENCH_SRC/llama-latest`/worktree
  source if needed) and the iter30 raw files:
  `$BENCH_ROOT/results/runs/iter30-s1-shallow-d15-a/spec-profile-*.json`
  (`acc_rate_per_pos`), `.../iter30-s2-deep-d15/server-*.log` (aggregate
  acceptance/lv3 stats), `bench/run.py` env forwarding (`--env K=V`,
  `handler_void` env truthy parse in `common/arg.cpp:808-831`). Compute:
  shallow strix accepted-count EMA equilibrium vs our per-position floor
  policy; DFlash2 fixed `params.n_max` call sites; where `n_max`/`n_min`/
  `p_min` flow. Optionally simulate the floor policy on the shallow rates.
- **Proof path:** source confirms fixed `params.n_max` in DFlash/DFlash2/
  DSpark `draft()`; shallow `acc_rate_per_pos` min 0.222 > floor 0.10;
  strix accepted-count EMA equilibrium ~5 (D7 slower); `--env` path works.
  Alternative explanation (tool/flow wrong): if `acc_rate_per_pos` is not
  emitted at lv4 or env does not gate the option, stop and fix the
  measurement interface before any GPU/build.
- **Pass/stop:** pass if all source/flow checks hold; stop/re-rank if the
  path or measurement is unavailable. No production code in this stage;
  this plan's proposed change below is only built at Stage 1 after Stage 0.

### Stage 0 — cheap decisive baseline probe (no source change, ≤35 min GPU)

- **Question/hypothesis:** at the deep target shape, is the acceptance curve
  front-loaded enough that a shorter draft block reduces work and improves
  decode speed, and is greedy target output width-invariant?
- **Cheapest decisive experiment (no build, existing `BASE` binary):**
  1. **Stage 0a (d16K cheap screen, ≤10 min):** baseline `BASE` at fixed
     `--spec-draft-n-max 15` vs fixed `--spec-draft-n-max 5`, `--depth-prompt
     16384 --prompt-source bench/results/corpus-large.txt --chat
     --ignore-eos --tg 64 --reps 1 --np 1 --ctx 393216 --lv 4
     --spec-profile --gtt-trace`, same common flags/env gates, tags
     `iter34-s0-fixed15-d16k` / `iter34-s0-fixed5-d16k` (two runs ~8 min).
     Compare JSONL `predicted_per_second`/`predicted_ms`, lv4
     `acc_rate_per_pos`, `gen_tokens/gen_drafts`, digest.
  2. **Stage 0b (d64K decisive, ≤30 min):** if Stage 0a is not a clear
     negative, baseline `BASE` at fixed `n_max 15` vs fixed `n_max 5` at
     `--depth-prompt 65504 ... --lv 4 --spec-profile --gtt-trace`, tags
     `iter34-s0-fixed15-d64k` / `iter34-s0-fixed5-d64k` (two fills ~14 min
     each; same corpus/chat/seed/ctx/q8_0). Record actual `prompt_n`
     (±131 band), digests, lv4 per-pos rates, mean width, `predicted_ms`/
     `predicted_per_second`, `prompt_ms`, `graphs reused`/`graph reallocs`,
     GTT. Fixed-width `n_max 5` is an **upper-bound probe** of the verifier
     saving (it does not test variable-width graph rebuild cost; that is a
     Stage-1 risk). If the single pair is within ±2 % and ambiguous, do not
     sweep more fixed widths; use the lv4 per-pos curve arithmetic to decide
     pass/stop, or run the reverse pair only if explicitly budgeted.
- **Proof path (what confirms the mechanism):** lv4 deep `acc_rate_per_pos`
  shows a tail of positions below the 0.10 floor (front-loaded curve), and
  fixed `n_max 5` is not slower (decode `predicted_per_second` ≥ fixed 15);
  projected tokens/round × round-time using measured per-position rates and
  the 14 ms/verify-row slope gives ≥ +0.5 % steady decode (stackable path
  minimum). Alternative explanation for any fixed-5 gain: fewer draft-block
  rows vs fewer target-verify rows — lv4 `gen_tokens/gen_drafts` and the
  source flow distinguish them; the target-verify row saving is expected to
  dominate at d64K (draft ~51 ms/round almost flat).
- **Falsifier / stop-re-rank:** fixed `n_max 5` is >1 % slower on decode at
  d16K (if both depth shapes agree) or >1 % slower at d64K, or lv4 shows a
  flat curve with no position below floor / no work removed, **or fixed
  `n_max 5` greedy `message_sha256` differs from fixed `n_max 15`** on the
  same prompt/seed (width changes already alter accepted target output on
  this baseline -> the hard exactness gate cannot be met). On any stop:
  record the probe, do not build, re-rank (next targets in “Next if it
  fails”). If Pass: proceed to Stage 1 production build.

### Stage 1 — build candidate + cheap falsifier screen (≤35 min GPU)

- **Question/hypothesis:** the per-position adaptive controller (below) on
  the Muse DFlash2 path removes work when active, is exact, does not regress
  shallow guards, and survives paired d16K/shallow screens; the env/CLI is
  default-off.
- **Cheapest decisive experiment:** implement the production candidate in
  `$BENCH_SRC/llama-iter34` (below), canonical dual build + static proof
  (Tier 0), then the same command shape as Stage 0a/0b with `CAND` and the
  adaptive env arms: **Stage 1a shallow** (`off-a,on-a,on-b,off-b` reps3,
  ~6 min) and **Stage 1b d16K** (`off-a,on-a,on-b,off-b`, ~16 min) with
  `--lv 4 --spec-profile --gtt-trace`, tags `iter34-s1-shallow-*`,
  `iter34-s1-d16k-*`.
- **Proof path:** lv4 mean drafted tokens/round drops below 15 only when the
  policy is active; server log `graph reallocs` does not increase; source
  confirms fewer draft rows/verify rows/lattice rows; JSONL decode improves
  with the candidate; greedy digests off==on on both screens; shallow metrics
  stay within guard bound.
- **Pass/stop:** pass only if static build/object proof passes, digests
  off==on on shallow/d16K, shallow guard metrics paired mean never worse than
  0.5 % (and acceptance ratio ≥ off −0.01), d16K `prompt_ms` guard never
  worse than 0.5 % in paired mean, policy active with strictly less work
  confirmed, and d16K paired decode has both directions positive and mean >0
  (do not apply a 2 %-only screen). Stop if inactive/flat (no width change or
  paired mean ≤0), any digest differs, guard >0.5 % worse, added work
  (graph reallocs/kernels up), shallow regression, or OOM/GTT growth. On
  stop: no Tier-1 deep fills, reject/no patch, re-rank.

### Stage 2 — exactness/numerics gates (≤25 min GPU) and Tier-1 acceptance matrix (≤75 min; +56 min second block if near threshold)

- **Question/hypothesis:** the Stage-1 winner is exact on the DFlash path,
  passes generic quality controls, and clears the speed-bar or stackable
  micro-win path on same-session order-reversed paired data at the headline
  shapes without guard regression.
- **Cheapest decisive experiment:** Tier-0 same-binary Gemma KLD + E4B PPL
  controls; deep greedy digest off==on==iter30 baseline; then shallow
  real-chat pair and deep d64K `off,on,on,off` full-fill pair (plus second
  block near 0.5 % / comparable spread), with cumulative-stack comparison.
- **Proof path:** exact greedy digests on shallow and deep; KLD/PPL floor;
  paired JSONL `predicted_ms`/`predicted_per_second` gains both directions
  positive; lv4/source/serve log work reduction; GTT/headroom/prompt guards.
- **Pass/stop:** accept by one of the paths in “Accept criteria” (speed bar
  ≥+5 % deep steady decode-phase, or stackable micro-win ≥0.5 % paired with
  both directions positive, exactness/less-work/guards/second-block rule);
  stop/reject if digest differs, exactness/KLD fails, deep paired mean <0.5 %
  or not both directions positive, guard cell >0.5 % worse, GTT/OOM, or
  budget/thermal invalidation. Stop returns to planner for verdict/re-rank.

## Change

Worktree `$BENCH_SRC/llama-iter34`, branch `iter34-muse-adaptive-draft` from
`d830ee1d3`. **Host/common code only** — no `ggml/`, `src/` model, shader,
CMake or model/draft file changes. The Stage 0 probe uses **no source diff**
(existing `BASE` binary); the Stage 1 candidate is a production
default-off mechanism (not a probe-only diff): one mechanism, per-sequence
draft-position acceptance controller for the DFlash-family block drafters,
with strix's option/env gate and shared block-width mechanics.

### Policy (pre-registered; fixed constants, no tuning sweep in this iteration)

The policy is per-sequence and never changes accepted target output; it only
chooses how many draft rows to propose in the next block (1..configured
`n_max`, clamped to `n_min`). Constants are fixed from the iter30 profile:

- `acc_pos_alpha = 0.25` — EMA decay per observed draft round (~4-round memory,
  same alpha as strix).
- `acc_pos_init = 1.0` — optimistic start at `begin()`/init so high-acceptance
  shallow content is never throttled from round one; stale/unseen positions
  start above the floor.
- `acc_pos_floor = 0.10` — draft-position acceptance floor. Rationale from the
  measured profile: at d64K the marginal target-verify row is ~14 ms
  (`410.6 ms/round` for ~15 verify tokens vs ~196 ms single-token decode,
  matching `flash_attn_tile` 14.37 ms/token at d64K) against ~169 ms/token
  steady decode (~0.085); at shallow it is ~10 ms against ~50 ms/token
  (~0.20). A 0.10 floor sits between the deep marginal rate and the shallow
  one and below the measured shallow tail rate 0.222, so shallow should stay
  at `n_max` while deep tail positions with P(accept) < 0.10 are dropped.
- `acc_pos_probe = 0.25` — on a full accept (`n_accepted >= n_last_draft`),
  the censored next position's rate is nudged up by +0.25 (clamped 1.0) so a
  shorter block can climb again when content becomes predictable (strix's
  probe-up idea, expressed per position).

Per-sequence state in the DFlash base implementation:
`std::vector<std::vector<float>> acc_pos_rate` (`n_seq x n_max`),
`std::vector<int32_t> last_draft` (`n_seq`, 0 = none), `bool adaptive_n`.
`n_max` here is the block-clamped configured `params.n_max` (15 for Muse).

- `begin(seq_id)`: reset that sequence's rates to `acc_pos_init`, clear
  `last_draft`. DFlash2/DSpark overrides already call the base `begin()`, so
  server slots that reuse sequences reset on a new prompt; per-seq tracking
  within a response is the point of the EMA.
- `accept(seq_id, n_accepted, is_other)`: if adaptive, `!is_other`, valid seq
  and `last_draft[seq_id] > 0`: let `w = last_draft[seq_id]`,
  `a = min(n_accepted, w)`; for `i in [0,w)` update
  `acc_pos_rate[i] = (1-alpha)*rate[i] + alpha*(i < a ? 1 : 0)`; if `a >= w`
  and `w < n_cfg`, `acc_pos_rate[w] = min(1, acc_pos_rate[w] + probe)`; clear
  `last_draft[seq_id]`. `is_other` events from secondary implementations are
  ignored. `n_accepted` is the wrapper's accepted-draft count (iter30 lv4
  showed `draft_n_accepted=39` matching `s_acc_tokens=39`; verify in Tier0),
  not the bonus target token.
- `adaptive_width(seq_id, n_cfg, n_min)`: if `!adaptive_n`, return `n_cfg`;
  else count the longest leading prefix `w` of positions with
  `acc_pos_rate[i] >= floor` (stop at the first below); clamp to
  `[max(1, n_min), n_cfg]` (always at least 1; no silent zero-draft).
- `draft_width(dparams)`: if adaptive, compute
  `n_draft_batch = max over drafting seqs of adaptive_width(seq, params.n_max,
  params.n_min)`; record `last_draft[seq] = n_draft_batch` for every drafting
  seq (the block width actually drafted, for censoring). One width per batch
  keeps the DFlash2 graph's `[block_size, n_seqs]` reshape and the equal
  ubatch split valid for `np>1` (per-sequence widths break the reshape, as
  strix's comment documents); `np1` is the measured target. If no drafting
  seq, return 0.

### Files and line anchors (verify in `$BENCH_SRC/llama-iter34`)

1. `common/common.h` — in `struct common_params_speculative_draft` (L350-379)
   add `bool adaptive = false; // size each draft from per-position measured
   acceptance (DFlash-family; default off)`.
2. `common/arg.cpp` — next to `--spec-draft-n-max` (L4232-4241) add
   `{"--spec-draft-adaptive"}` void option setting `params.speculative.draft.adaptive
   = true`, help text "size each DFlash-family draft block from per-position
   measured acceptance rather than always drafting --spec-draft-n-max (only
   DFlash-family drafters; default: false)", `.set_spec().set_examples(
   {LLAMA_EXAMPLE_SPECULATIVE, LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI})`,
   `.set_env("LLAMA_ARG_SPEC_DRAFT_ADAPTIVE")`. Default off; baseline
   behavior identical when unset/0. Because the parser applies `handler_void`
   when the env value is truthy, `bench/run.py server --env
   LLAMA_ARG_SPEC_DRAFT_ADAPTIVE=1` enables it with no harness change.
3. `common/speculative.cpp` — in `common_speculative_impl_draft_dflash`
   (struct ~L984, ctor ~L1038, `init()` ~L1078, `begin()` ~L1176, `draft()`
   ~L1316, `accept()` ~L1398):
   - add the state/constants/helpers above; allocate rates after `init()`
     clamps `n_max`; log one INFO line at init when enabled
     (`adaptive draft length: per-position EMA alpha=0.25 floor=0.10
     probe=0.25 n_max=%d`) and one WRN once when adaptive is requested on a
     non-DFlash-family type (MTP, simple, eagle3, ngram) — those keep their
     existing fixed behavior; LiliCorr keeps its full-block scorer (as strix
     did after the split), noted in help/comment.
   - replace `const int32_t n_draft = params.n_max;` with
     `const int32_t n_draft = draft_width(dparams);` in DFlash base `draft()`
     (~L1336), DSpark `draft()` (~L1545) and DFlash2 `draft()` (~L1713);
     ensure `last_draft` records the shared block width before early return
     (including the DSpark context/overflow skip paths) and that DFlash2's
     result loop `for (i = 1; i < n_block_tokens; ++i)` uses the adaptive
     `n_block_tokens = n_draft + 1` (already does once `n_draft` changes).
   - `common_speculative_accept` (L3684-3718) needs no new hook if update runs
     in the DFlash base `accept(..., false)` override; keep `t_accept_us`
     timing around it. `common_speculative_n_max`, server output limits,
     `n_rs_seq` allocation and draft/slot state serialization remain sized to
     the configured `n_max` — adaptive returns at most `n_max` just like a
     `p_min` early stop, so no allocation/slot-format change. No extra
     `synchronize`/GPU work; EMA update is host-only (~tens of floats).
   - Do not touch `draft-mtp` / `draft-simple` / `draft-eagle3` / ngram paths
     or enable MTP.
4. Harness: **no `bench/run.py` change required.** `run.py server` already
   forwards arbitrary `--env K=V` (and records it in `summary.tsv`); use
   `--env LLAMA_ARG_SPEC_DRAFT_ADAPTIVE=0|1` for paired arms. The server flag
   `--spec-draft-adaptive` remains available for manual/user use. No new
   script; no model/config change; no `-ot/-lm/-lzm` changes (run.py's fixed
   server flags are the canonical config).

Verification in Tier 0 that the env gate works: server log shows the INFO
`adaptive draft length: per-position ...` line only with env=1; lv4 stats
show mean drafted tokens/round = `gen_tokens / gen_drafts` below `n_max` on
deep when the policy truncates, and unchanged on shallow.

## Expected gain

Arithmetic from the measured profile, not a projection quoted as measured:

- Deep d64K steady generation: 10,832 ms / 64 tokens = **169.3 ms/token**;
  per round (23 rounds): target verify **410.6 ms**, draft **51.1 ms**,
  residual 8.3 ms, total 471 ms; tokens/round = 64/23 = 2.78 (mean len 2.70).
  Draft-block-only ceiling if the entire 10.9 % draft share vanished:
  `1/(1-0.109)-1 = +12.2 %` steady decode (shallow 13.8 % share -> +16.0 %).
- Adaptive also shrinks the target verify batch. The measured marginal target
  verify row is ~14 ms at d64K (see Target; `flash_attn_tile` grows
  0.73 -> 14.37 ms/token from d0 to d64K). If the deep per-position curve is
  front-loaded enough that the floor truncates width 15 -> ~5, verify tokens
  per round fall ~15 -> ~5, saving ~10 x 14 ms = ~140 ms/round (~30 % of
  steady wall) plus a few ms of draft rows; if accepted tokens/round fall
  from 2.70 to 2.0-2.4, steady decode becomes
  `(471-145)/(2.0..2.4) = 136..163 ms/token`, i.e. **+4 % to +24 %**
  (central ~+10-15 %). If the policy truncates only to ~8, the estimate is
  ~+8-10 %; if no tail position is below 0.10, it stays at `n_max` and gain
  is **0 % with no regression**. Expected: **+5 to +15 % steady decode at
  d64K, central ~+10 %**, confidence **low-medium** because the deep
  per-position acceptance curve was not logged (iter30 deep used `-lv 3`);
  Stage 0/Stage 2 lv4 `acc_rate_per_pos` will resolve it. A conservative tail
  truncation (width 15 -> ~11-12, or a smaller deep-only profit) could land
  in the **+0.5 % to +2 %** band, so the **stackable micro-win path in
  TUNING-ROLES §What counts as an accept (2026-12-20)** is pre-registered
  below, alongside the ≥+5 % speed bar; either may accept, with the same
  quality/exactness and guard-cell limits.
- Shallow: measured per-position tail is 0.222 > floor 0.10, so the policy
  should stay at `n_max=15` and leave the measured **10.50/10.27 t/s** and
  **43.5 %** acceptance unchanged; no shallow gain is claimed. If shallow
  EMA excursions truncate the tail, Stage 1a stops the iteration.
- Deep request wall is prompt-dominated (805 s prompt vs 11.3 s decode); the
  decode endpoint bar below is the only physically meaningful speed measure.

## Test matrix

All GPU runs by the **tester subagent only**, through `bench/run.py` only,
under `gpu-first` (`tuned-adm active` = `gpu-first`,
`/sys/firmware/acpi/platform_profile` = `performance`), `MemoryMax=27G`, no
build/CPU-heavy jobs, `BENCH_ALLOW_BUSY` never set, no stale GPU process.
Record binary SHA, rc, sclk, GTT (`--gtt-trace`), raw logs/JSONL under
`$BENCH_ROOT/results/runs/iter34-*`. Fixed Muse config (same as iter30):
`Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf` +
`mmproj-Muse-Glimmer-1.5-30B-Q4_K_M.gguf` +
`dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf`, `--spec-type draft-dflash2
--spec-draft-n-max 15`, q8_0/q8_0 KV, `-np 1 --ctx 393216`, run.py's fixed
`-fa on -lm mmap -lzm on -ot per_layer_token_embd=CPU`, env
`GGML_CUDA_MMVQ_FQ=2 LLAMA_IDX_K_RAW=1`, temp0/top_k1/seed1/ignore-eos, Q4
mmproj, `--lv 4 --spec-profile --gtt-trace`, `--dev ROCm0`. Verify logs:
`n_ctx_slot=393216`, no context warning, `DFlash target features via device
buffer`, no ERROR/abort/OOM.

Commands use `CAND=/var/home/fine/llama-swap/bench/direct/src/llama-iter34/build/bin/llama-server`
(implementer reports exact path/sha), baseline
`BASE=/var/home/fine/llama-cpp-860M/build-igpu/bin/llama-server`,
`MUSE`/`MMPROJ`/`DFLASH` the model paths above.

**Stage -1 / Stage 0 — proof-before-build probe (no source diff; baseline
binary; tester):** Stage -1 is the CPU/source check in “Staged plan” (no
GPU). Stage 0 exact commands (per-test matrix):
```bash
COMMON=(--model "$MUSE" --mmproj "$MMPROJ" --draft-model "$DFLASH" \
  --spec-type draft-dflash2 --np 1 --ctx 393216 --kv q8_0 \
  --chat --ignore-eos --tg 64 --reps 1 --lv 4 --spec-profile --gtt-trace \
  --dev ROCm0 --env GGML_CUDA_MMVQ_FQ=2 --env LLAMA_IDX_K_RAW=1)
# Stage 0a d16K cheap screen (fixed width, no adaptive code):
bench/run.py server iter34-s0-fixed15-d16k "$BASE" "${COMMON[@]}" \
  --spec-draft-n-max 15 --depth-prompt 16384 --prompt-source bench/results/corpus-large.txt
bench/run.py server iter34-s0-fixed5-d16k  "$BASE" "${COMMON[@]}" \
  --spec-draft-n-max 5  --depth-prompt 16384 --prompt-source bench/results/corpus-large.txt
# Stage 0b d64K decisive (only if 0a is not a clear negative):
bench/run.py server iter34-s0-fixed15-d64k "$BASE" "${COMMON[@]}" \
  --spec-draft-n-max 15 --depth-prompt 65504 --prompt-source bench/results/corpus-large.txt
bench/run.py server iter34-s0-fixed5-d64k  "$BASE" "${COMMON[@]}" \
  --spec-draft-n-max 5  --depth-prompt 65504 --prompt-source bench/results/corpus-large.txt
```
Compare digests, JSONL `predicted_ms`/`predicted_per_second`, `prompt_ms`,
lv4 `acc_rate_per_pos`/`gen_tokens/gen_drafts`, graph reuse/reallocs, GTT.
Budget: Stage 0a ≤10 min, Stage 0b ≤30 min; stop/continue/falsifier rules
are in “Staged plan” (no build on stop).

**Tier 0 — build/static gates for the Stage 1 candidate (no GPU,
implementer):**
canonical dual build in `steambox` rc0; only
`common/common.h`, `common/arg.cpp`, `common/speculative.cpp` changed; no
device/kernel/model/CMake changes; 174/174 HIP device objects equal baseline
metadata/symbols/.text (`/tmp/opencode/iter34-objcmp.txt`, prefix-map proof as
iter30), `libggml-hip.so` SHA unchanged vs baseline `1db9ef3d...`; default
off path has no branch/work; env unset/0 clean. Report diff
`/tmp/opencode/iter34.diff`, build rc, binary SHAs. If `bench/run.py` is
touched for any reason, `uvx ruff check bench` and `uvx ruff format bench`
must pass; otherwise no harness diff expected.

**Stage 1 — candidate cheap pre-registered screen (after Stage 0 probe
passes; stop/continue rules, ~30 min GPU):**

- **Stage-1a shallow real-chat A/B (≤10 min):** four separate server runs,
  order `off-a, on-a, on-b, off-b`, each
  `--chat --prompts-file bench/server_prompts.json --ignore-eos --tg 64
  --reps 3 --np 1 --ctx 393216` with the common flags above plus
  `--env LLAMA_ARG_SPEC_DRAFT_ADAPTIVE=0` (off) or `=1` (on), tags
  `iter34-s1-shallow-{off,on}-{a,b}`.
  Command shape for each arm:
  `bench/run.py server <tag> "$CAND" --model "$MUSE" --mmproj "$MMPROJ"
  --draft-model "$DFLASH" --spec-type draft-dflash2 --spec-draft-n-max 15
  --np 1 --ctx 393216 --kv q8_0 --chat --prompts-file
  bench/server_prompts.json --ignore-eos --tg 64 --reps 3 --lv 4
  --spec-profile --gtt-trace --dev ROCm0 --env GGML_CUDA_MMVQ_FQ=2 --env
  LLAMA_IDX_K_RAW=1 --env LLAMA_ARG_SPEC_DRAFT_ADAPTIVE=<0|1>`.
  - **Exactness pre-check (free in these runs):** for every row/rep compare
    `message_sha256` (and content/tokens hashes) off vs on; any difference is
    an immediate exactness failure -> **stop, no Tier-1, no d64K fills**.
  - **Continue only if:** each direction has on decode `value` (run.py
    request-wall metric, comparable to iter30) and JSONL
    `predicted_per_second` paired mean within the pre-registered **guard-cell
    bound: never worse than 0.5 % in the mean**, shallow acceptance
    `draft_n_accepted/draft_n` ≥ off − 0.01 absolute (baseline 0.435), and
    mean drafted tokens/round is not collapsed; GTT peak on ≤ off +100 MiB;
    no OOM/error. If either shallow metric is worse than 0.5 % in the paired
    mean, or acceptance drops >0.01, or any digest differs -> **stop: policy
    regresses shallow; record and reject/no patch.** A stopped iteration does
    not tune alpha/floor/probe.
- **Stage-1b deep-shape screen at d16K (≤20 min):** four server runs in
  order `off-a, on-a, on-b, off-b` (`--depth-prompt 16384 --prompt-source
  bench/results/corpus-large.txt --chat --ignore-eos --tg 64 --reps 1
  --np 1 --ctx 393216`, same common flags, tags
  `iter34-s1-d16k-{off,on}-{a,b}`; ~3 min fill each + load). Compare JSONL
  `predicted_per_second`/`predicted_ms` (decode endpoint), `prompt_ms`
  (fill guard), lv4 `acc_rate_per_pos` and `gen_tokens/gen_drafts` (mean
  width), message digest off==on, and server log `graph reallocs`/`graphs
  reused`. This screen does **not** apply a 2 %-only bar: a small consistent
  work-reducing win must be allowed through to the Tier-1 paired test.
  - **Continue only if:** digest off==on, `prompt_ms` guard never worse than
    **0.5 %** in the paired mean, policy is **active and strictly less work**
    is confirmed (source + lv4: mean drafted tokens/round < 15 on `on`,
    fewer draft rows/lattice rows and fewer target verify rows; no increased
    graph reallocs/added work), and the paired d16K decode gain has **both
    directions positive** and paired mean **> 0** (near-0.5 %/spread
    comparable: record for the Tier-1 second-block rule; do not stop merely
    because it is <2 %).
  - **Stop if:** inactive (mean width == 15 with no work reduction), paired
    decode mean ≤ 0 / not both directions positive, any guard cell worse than
    0.5 % in the paired mean, added work (e.g. graph reallocs/kernels up), or
    digest differs -> **stop; no d64K fills.** If the policy is inactive at
    d16K because all positions are above the floor, record that fact and
    still stop: there is no d16K work removed to justify the deep fills under
    the current pre-registration (Stage 1 rejects flat/inactive arms).
  - **Budget rule:** if Stage 1 exceeds ~35 min GPU or thermal/sclk drift
    makes arms inconsistent (sclk max <2.9 GHz or unexplained >3 % spread),
    stop and report; do not improvise deeper arms.

**Tier 0 correctness/numerics (after Stage-1a/1b continue; tester):**

- **Generic same-binary KLD control floor** (explicitly **does not exercise
  Muse DFlash**; only a generic build/no-regression check): `BENCH_MODEL=`
  Gemma `Gemma4-26B-A4B-QAT-Q4_K_XL.gguf`, `bench/run.py k` with
  `--ctx 512 --chunks 4 --ub 512 --kv q8_0`, gates on
  (`GGML_CUDA_MMVQ_FQ=2 LLAMA_IDX_K_RAW=1`): baseline vs candidate-off,
  baseline vs candidate-on, candidate same-binary off vs on; require control
  floor mean **-0.000000**, max **≤0.000038/4.3e-5**, 99.9% ≤0.000038, top-p
  **100 %**, identical PPL **2409.2726**.
- **Safe decode PPL control:** `bench/run.py ppl --ctx 4096 --ub 1 --chunks 1`
  on `gemma-4-E4B-it-qat-UD-Q4_K_XL.gguf`, candidate off vs on, require
  identical printed PPL (baseline 45.9449 ± 3.84970); stock 12K PPL remains
  unsafe/OOM and is not run.
- **DFlash exactness (the path gate):** greedy digest identity on the Muse
  DFlash2 path — shallow from Stage-1a (`message_sha256` all prompts/reps
  off==on and off==candidate-baseline behavior) and deep from Tier-1
  (`message_sha256` off==on==iter30 baseline deep digest
  `2e2f13fc45c4be4bee74d4842962da4c664086f3dd112c88bfb4c65f03cb722f`; same
  prompt corpus/template/seed). If any greedy digest differs, **reject the
  policy** (do not rationalize width-dependent batch numerics; #102 notes
  verify is not width-invariant on strix). Record lv4 `acc_rate_per_pos`,
  mean width, acceptance counters and whether `draft_n`/mean len changed;
  also verify env=0/unset server log has no adaptive INFO line and identical
  counters/digest to baseline.
- **No prefill/other-type regression:** Stage-1b/Stage-2 `prompt_ms` guard
  (pre-registered guard-cell bound: never worse than 0.5 % in the paired
  mean); Gemma MTP smoke default off unchanged (if any MTP command is run,
  adaptive must remain inactive and warn once if requested).
- **Strictly less work in the changed path (for stackable micro-win):**
  source confirms shorter draft block (`n_block_tokens = n_draft + 1`), fewer
  draft rows/lattice rows, and fewer target verify rows; lv4
  `gen_tokens/gen_drafts` and `draft_n` show the width reduction on the active
  arm; server log `graph reallocs` does not increase and no added
  kernels/bytes appear. If the `draft_width()` path only trades equal work or
  adds graph rebuilds, it is an added-work reject.

**Stage 2 / Tier-1 paired speeds (after exactness; tester):**

- **Shallow real-chat:** Stage-1a's `off-a, on-a, on-b, off-b` reps3 is the
  shallow pair; optionally add a longer `--tg 128 --reps 3` shallow
  interleaved pair (`off,on,on,off`, ~4 min) to reduce prompt share and
  resolve small regressions. Report run.py `value`, JSONL
  `predicted_per_second`, acceptance ratio, mean len, GTT peak, sclk.
  This is a guard cell (never worse than 0.5 % in the paired mean); a small
  positive effect here is not required for a deep-only adaptive win.
- **Deep d64K (`--depth-prompt 65504 --prompt-source
  bench/results/corpus-large.txt --chat --ignore-eos --tg 64 --reps 1
  --np 1 --ctx 393216 --lv 4 --spec-profile --gtt-trace`):** four full-fill
  runs in order `off-a, on-a, on-b, off-b`, tags
  `iter34-t1-deep-{off,on}-{a,b}`, ~14 min each (≤70 min GPU budget);
  actual `prompt_n` inside ±131 of 65504 (iter30 actual 65503), lv4 captures
  per-position acceptance. Record JSONL `predicted_ms`,
  `predicted_per_second`, `prompt_ms`, `draft_n`, `draft_n_accepted`,
  `message_sha256`; lv4 `acc_rate_per_pos`, mean drafted tokens/round;
  server log `graphs reused` / `graph reallocs`; GTT base/peak/tail and
  headroom (baseline peak 22,845.4 MiB, headroom **42.7 MiB** — capacity
  caution, no growth allowed). Traced runs are not used (deep traces
  forbidden); no extra probe instrumentation.
  - **Second-block rule (pre-registered):** if the d64K decode paired mean is
    near the 0.5 % stackable threshold (0.3-0.7 %) or the paired spread is
    comparable to the mean, run a **second `off,on,on,off` full-fill block**
    (four more runs, ~56 min; require dedicated budget) and require the
    combined paired mean to hold ≥ 0.5 % with both directions positive; report
    every block, direction, mean and spread. If the second block is not
    budgeted, report the first block only and it cannot clear the stackable
    near-threshold rule.
- **Cumulative-stack measurement (stackable path):** the comparison above is
  against the **current cumulative stack** (`d830ee1d3` = upstream
  `075e6c75d9` + 6 patches, build13526). If any patch lands before iter34
  measurement, rebuild/re-measure the candidate on that updated stack and
  report the paired incremental delta on the cumulative stack, not an old
  baseline; gains are not assumed additive. Published numbers later go on
  the cumulative stack with paired per-patch deltas.
- **d128K/384K: not run in this iteration** (fills ~85/~156 min projected,
  and 384K peak GTT headroom caution 714 MiB at load / 42.7 MiB at d64K
  deep); label projections only unless an explicit dedicated owner session
  and budget is approved. Do not quote projected 384K as measured.

## Accept criteria

Pre-registered under `bench/docs/TUNING-ROLES.md` §What counts as an accept
(2026-12-20). Quality, generic-code and off-path rules are unchanged on every
path; a Stage 0/Stage 1 stop is reject/no-build and does not proceed to Tier-1.
A production patch (manifest + STACK + BENCHMARKS update later per AGENTS
rule 9; no PR/comment/push without owner approval) must clear **one** of the
three paths below and all common gates:

**Common quality/generic/off-path gates (all paths):**
- Only host/common files changed; no model/layer/shape hardcoding; configured
  `n_max` remains the allocation bound; MTP/simple/eagle3/ngram unchanged
  (warn once and ignore if adaptive requested there), LiliCorr documented as
  full-block; default env unset/0 identical to baseline; init log shows the
  adaptive gate only when on.
- Canonical dual build rc0; 174/174 HIP device objects equal baseline
  metadata/symbols/.text (prefix-map proof) and `libggml-hip.so` SHA unchanged
  `1db9ef3d...`; no kernel/model/config change; report diff
  `/tmp/opencode/iter34.diff`, build rc, SHAs.
- **Path exactness (hard, not lowered):** Muse DFlash2 greedy
  `message_sha256` identical off vs on on shallow real-chat runs and on the
  d64K deep prompt (off == on == iter30 baseline `2e2f13fc...`), with identical
  prompt/template/seed/temp0/top_k1; Stage 0 fixed `n_max 5` vs fixed `n_max15`
  digest also identical (else width changes already alter accepted target
  output and no length policy ships). This is the equality check this
  speculative-output change admits: no KLD shape exercises Muse DFlash2, so
  greedy token identity on the changed path is the path gate; Gemma KLD
  (mean -0.000000, max ≤0.000038, top-p 100 %, PPL 2409.2726) and E4B
  `ppl --ub 1 --ctx 4096` identical (45.9449) are generic build/no-regression
  controls only and are **not** claimed to exercise DFlash. No approximate,
  skipped-work or quality trade.

**Path 1 — Speed bar (pre-registered bar ≥ +5 % deep steady decode-phase):**
- d64K paired `off,on,on,off` steady decode `predicted_per_second`/
  `predicted_ms` (server timings; the plan's headline because the request wall
  is 98.6 % prompt): **≥ +5 % faster in the paired mean and positive in both
  order directions**. A 2 % request-wall bar would require >150 % decode
  speedup and is physically unreachable; the decode-phase endpoint is the
  pre-registered headline shape.
- Same guard-cell bound as Path 2 (never worse than 0.5 % in paired mean, no
  OOM/GTT growth); report graph reuse/reallocs and lv4 mean width/acc per pos
  proving width changed. If the policy is inactive (width unchanged, no work
  removed), reject/re-rank; do not force a change.

**Path 2 — Stackable micro-win (pre-registered; for a below-2 % / moderate
deep-only gain, ≥0.5 %):**
1. **Quality/exactness:** the common path-exactness gate above (greedy digest
   identity shallow+deep+Stage 0 fixed-width probe) and generic KLD/PPL control
   floor; nothing relaxed.
2. **Consistent wall-clock gain:** same-session order-reversed paired
   `A,B,B,A` on the plan's headline deep d64K steady **decode phase**
   (`predicted_per_second`/`predicted_ms`; all four arms in the same session,
   no CPU jobs) has **both directions positive** and paired mean **≥ 0.5 %**.
   If the gain is near 0.5 % (0.3-0.7 %) or the paired spread is comparable
   to the mean, run a **second order-reversed `A,B,B,A` block** and require
   the combined mean to hold ≥ 0.5 % with both directions positive; report
   every block, direction, mean and spread. Traced throughput is never e2e
   evidence (deep trace is forbidden; shallow trace is diagnostic only).
3. **Strictly less work in the changed path:** source and lv4 confirm fewer
   draft block rows (`n_block_tokens = n_draft + 1`), fewer draft positions/
   lattice rows (`gen_tokens/gen_drafts` and `draft_n`), and fewer target
   verify rows; no added kernels/bytes, server log `graph reallocs` not
   increased; not merely a noisy run and not added work trading even.
4. **No measured guard regression beyond noise:** every measured guard cell —
   shallow real-chat decode (`run.py value` and JSONL `predicted_per_second`),
   shallow acceptance ratio (`draft_n_accepted/draft_n` ≥ off − 0.01
   absolute), d16K decode/prefill, deep `prompt_ms`, all tested depths,
   GTT/host memory — stays within the pre-registered paired noise bound and
   is **never worse than 0.5 % in the mean**; GTT peak on ≤ off +100 MiB, no
   OOM/headroom loss. No capacity return is required for this path.
5. **Generic/default-off:** common gates above; unset/0 path identical to
   today.
6. **Stack incrementally:** measured against the **current cumulative stack**
   (`d830ee1d3` = upstream `075e6c75d9` + 6 patches, build13526). If any patch
   lands before iter34 measurement, rebuild/re-measure on that updated stack
   and report paired incremental deltas on the cumulative stack; gains are not
   assumed additive; published numbers are on the cumulative stack.

**Path 3 — Capacity exception:** not claimed and not pre-registered. This
policy only reduces transient draft/verify rows; no ≥100 MB GTT/VRAM return is
measured or projected, so capacity cannot carry a neutral result.

**Recording:** raw evidence under `$BENCH_ROOT/results/runs/iter34-*`,
`TUNING-EVIDENCE-iter34.md` raw rows/commands/log paths/SHAs/sclk/GTT,
`TUNING-VERDICT-iter34.md` from reviewer; delete probe worktree/branch after
extracting diff/results; keep raw runs. If neither Path 1 nor Path 2 is
cleared, record reject/no patch and re-rank — no other below-bar route.

## Risks and what would prove the plan wrong

- **Deep per-position curve unknown:** only aggregate 12.15 % and mean len
  2.70 were measured; if acceptance is flat across positions (all ≥ floor),
  the policy is inactive (no gain, no loss); if the curve is front-loaded as
  in shallow, tail truncation gains; lv4 `acc_rate_per_pos` in Stage 0b /
  Stage 1b / Stage 2 is the decisive observation. If active but decode is
  slower, the floor/verify-cost assumption is wrong -> reject, do not tune
  constants.
- **Shallow EMA excursion:** shallow tail rate is 0.222 (small sample, 9
  rounds/request); with alpha 0.25 and optimistic init 1.0 the EMA should
  stay >0.10, but a run of early tail misses could truncate it. Stage 1a
  exact digest + speed + acceptance guard stops this before deep fills; if
  shallow regresses, reject.
- **Graph rebuild / batch-size non-invariance:** changing verify batch width
  each round can reduce CUDA/HIP graph reuse (`graphs reused` 17/33 baseline)
  or trigger graph reallocs; #102 observed greedy divergence with width
  changes on strix and strix #32773 measured ~25 ms per batch-size change on
  Vulkan. Host graph rebuild cost could erase decode gains or show as
  residual; monitor log `graphs reused`/`graph reallocs`, `predicted_ms`,
  and lv4 mean width. If width oscillates or graph overhead dominates, stop
  and re-plan (a hysteresis/width-stickiness change is a new mechanism, not
  an in-iteration tweak). Exact greedy digest gate catches width-dependent
  numerics.
- **Async / lv4 probe caveats:** `srv_prompt_feat_ms`/`srv_decode_feat_ms`
  brackets are async and absorb pending target work (iter30); do not attribute
  injection from raw brackets. Use JSONL server `predicted_ms` and lv4
  counters; deep `summary.tsv value` is prompt-dominated and not the endpoint.
  lv4 logging is symmetric on both arms; if it perturbs absolute timing,
  paired deltas remain the evidence and the evidence doc must say so.
- **Deep budget/thermal/capacity:** four 13.4-min fills ~1 h; thermal drift
  2-3 %; A/B/B/A and sclk required; only 42.7 MiB peak GTT headroom at d64K
  baseline (vision+mmproj+DFlash), tail headroom 1,779 MiB; any OOM, timeout,
  headroom loss or unexplained >3 % spread stops the run. d128K/384K fills are
  not attempted; do not quote projections as measured.
- **What would prove the plan wrong:** Stage 0 shows fixed `n_max 5` slower
  than `n_max 15` (>1 % deep decode) or fixed-width greedy digest differs;
  (a) shallow digest differs or shallow speed/acceptance regresses beyond the
  0.5 % guard; (b) lv4 shows deep acceptance flat/inactive and no width
  truncation/work reduction; (c) policy active but d64K paired decode gain
  is <0.5 % (or <+5 % and fails the stackable both-directions/second-block
  rules), or negative in either direction, or graph rebuild/prompt
  regression dominates; (d) GTT/headroom regression or OOM; then the policy
  hypothesis is falsified for this baseline and no production patch ships.

## Next if it fails

Re-rank; do not improvise or tune alpha/floor/probe in this iteration:

- **Stage 0 probe reject (fixed `n_max 5` not faster, no tail waste, or
  fixed-width greedy digest differs):** record raw lv4 per-position curve,
  paired JSONL decode, digests and work arithmetic; do not build the candidate;
  next medium targets
  `qwen4-shortrow-q8-matvec` (first verify whether the carried
  `patches/hip-mmvq-fq-rdna35.patch` already has
  `mul_mat_vec_q8_0_fq_rows` coverage at lines ~608-656/dispatch ~708-723,
  i.e. whether strix `cf73b18e`/`2058da6f` adds anything beyond the current
  `_fq` patch before planning), then `gdn-chunk-fusion-v2` (strix
  override-map + LDS-staged x; target ~1-3 % prefill), `strix-decode-fusion-
  sweep` (grouped matvec/router/MoE eligibility), `gemma-swa-decode-profile`,
  and pending Qwen/Muse/llama-swap smokes (`qwen-config-smoke`,
  `muse-image-384k-smoke`, `llamaswap-timeslice-smoke`,
  `gate-on-kld-table`, `next-igpu-release`). Do not reopen rejected iter29
  prefill-attention width/tile or iter30 DFlash cache/pipeline paths without
  a new mechanism.
- **Stage 1 shallow/d16K reject / accepted-count collapse:** record the
  measured per-position curve, strix-vs-floor arithmetic, digest/work and
  guard evidence; next medium targets
  `qwen4-shortrow-q8-matvec` (first verify whether the carried
  `patches/hip-mmvq-fq-rdna35.patch` already has
  `mul_mat_vec_q8_0_fq_rows` coverage at lines ~608-656/dispatch ~708-723,
  i.e. whether strix `cf73b18e`/`2058da6f` adds anything beyond the current
  `_fq` patch before planning), then `gdn-chunk-fusion-v2` (strix
  override-map + LDS-staged x; target ~1-3 % prefill), `strix-decode-fusion-
  sweep` (grouped matvec/router/MoE eligibility), `gemma-swa-decode-profile`,
  and pending Qwen/Muse/llama-swap smokes (`qwen-config-smoke`,
  `muse-image-384k-smoke`, `llamaswap-timeslice-smoke`,
  `gate-on-kld-table`, `next-igpu-release`). Do not reopen rejected iter29
  prefill-attention width/tile or iter30 DFlash cache/pipeline paths without
  a new mechanism.
- **Deep active but below bar / graph rebuild dominates / exactness fails:**
  record as reject/no patch; if exactness holds and lv4 shows per-position
  selection/width effect but acceptance-floor sizing leaves speed on the
  table, the next plan may evaluate strix #102 cost-aware selection (with
  its own exactness gate) as a separate mechanism; if greedy digest fails
  from width-dependent batch numerics, do not ship any length policy that
  changes verify width on this path; re-rank the medium list above.
- **d64K fills infeasible/incomplete:** label deep unmeasured/incomplete; no
  accept; keep baseline untouched and re-rank. Always retain raw runs,
  delete probe worktree/branch after extracting findings.
