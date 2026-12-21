# Muse DFlash adaptive draft length — iter34 rejected (2026-12-21)

Question: on Muse Glimmer 1.5 30B Q4_K_XL + DFlash2 Q4_K_M long-context
decode, does a default-off generic per-sequence per-position acceptance-EMA
adaptive draft-width policy clean up the fixed `n_max 15` tail waste and
speed decode at d64K without regressing shallow/d16K or changing output?

**Verdict: rejected at Tier-1 d64K; no production patch.** The candidate
implementation passed review, built cleanly, stayed exact, and was active
with strictly less work per round, but adaptive **ON** at d64K regressed
decode **5.5172 vs 5.8159 t/s (−5.135 %) in both order directions**; prompt
was −2.15 % faster and greedy digests were identical. The failure is
**shrink-induced acceptance/round loss, not just cold-start lag**. Neither
Path 1 (≥ +5 % deep decode, both directions positive) nor Path 2 (stackable
≥ +0.5 %, both directions positive) was met; no second block was run (not
near the threshold). Policy constants were **not tuned** (do not tune
`alpha`/`floor`/`probe` from this iteration).

## Setup and prior art

- Repository baseline: `d830ee1d3` (upstream `075e6c75d9` + 6 patches),
  build13526 binaries in `/var/home/fine/gitclones/llama-cpp-860M/build-igpu/bin`.
  Probe worktree `$BENCH_SRC/llama-iter34`, branch
  `iter34-muse-adaptive-draft`; final diff `/tmp/opencode/iter34.diff`
  sha256 `6f8abf1159b7a419b50e582a1f8072ef7b4b86bca811f0d95a0b1aafae618953`
  (3 files, +135/−5: `common/common.h`, `common/arg.cpp`,
  `common/speculative.cpp`; no kernel/model/CMake/harness change).
- Artifacts: plan `bench/results/TUNING-PLAN-iter34.md`, raw evidence
  `bench/results/TUNING-EVIDENCE-iter34.md`, reviewer verdict
  `bench/results/TUNING-VERDICT-iter34.md`.
- Reviewer verdict: **accept for the code implementation** (plan conformance,
  default-off env gate `LLAMA_ARG_SPEC_DRAFT_ADAPTIVE`, DFlash/DSpark/DFlash2
  only, shared batch width, non-DFlash/MTP warn-once, no hardcoding). One
  pre-GPU bookkeeping exception recorded before Stage 1: the literal
  `libggml-hip.so` SHA equality check differed due to embedded worktree
  path/compiler CUID metadata (candidate sha `3c5d43ca...` vs baseline
  `1db9ef3d...`), while the 174/174 object proof showed unchanged device code/
  metadata/symbols/text (82 raw + 80 prefix-map exact recompiles + 2
  `CONTROLLED_PASS_CUID_LAYOUT`, derived from `/tmp/opencode/iter34-objcmp.txt`
  and `/tmp/opencode/iter34-remap/fail-explanation.txt`); recorded as a
  controlled Tier-0 equivalence waiver for Stage 1, no source change.
- Prior art checked at planning time: strix `--spec-draft-adaptive`
  (`common/speculative.cpp` fields/EMA and shared `draft_width()`), upstream
  issue #34109 (adaptive DFlash-family draft length; per-sequence accepted-count
  EMA left as a follow-up), strix PR #102 (cost-aware MTP selection; gains
  CIs crossed zero and greedy prose diverged on width change), upstream
  #33429 (adaptive node selection/post-draft pruning, not draft length), and
  MTP-only heuristics #25726/#27210 / ngram #33352 (not eligible). We adopted
  the option/env scaffold and shared-width mechanics, but **not** strix's
  accepted-count EMA: the measured shallow per-position curve (tail 0.222 >
  floor 0.10) puts that equilibrium around width ~5, where fixed D7 was
  already 11 % slower than D15 in iter30.
- Candidate policy pre-registered in the plan: per-sequence `acc_pos_rate`
  EMA `alpha=0.25`, optimistic `init=1.0`, leading-prefix floor `0.10`,
  full-accept probe `+0.25`, width clamped to `[n_min, n_max]`, one shared
  width per batch; default off. The candidate was tested as delivered with
  those fixed constants.
- Tester ran all GPU arms via `bench/run.py` only, under `gpu-first` /
  `performance`, `MemoryMax=27G`, sequential single owner; fixed model/config:
  Muse Glimmer 1.5 30B Q4_K_XL + Q4_K_M mmproj + DFlash2 Q4_K_M,
  `draft-dflash2`, `n_max 15`, q8_0/q8_0 KV, `--ctx 393216`, np1, env
  `GGML_CUDA_MMVQ_FQ=2 LLAMA_IDX_K_RAW=1`; `--lv 4 --spec-profile
  --gtt-trace`; raw runs under `$BENCH_ROOT/results/runs/iter34-*`.
  Candidate `llama-server` sha256 `3308e57e...`; `llama-perplexity`
  `495f1078...`.

## Stage -1 / Stage 0 — no-build baseline probe

Stage -1 CPU/source proof passed: baseline has no adaptive field/flag, fixed
`params.n_max` call sites for DFlash/DSpark/DFlash2, env `--env` forwarding
works, shallow curve floor > 0.10. Stage 0 used the unchanged baseline binary
(stage variants at fixed `--spec-draft-n-max 15` vs `5`):

| tag | prompt_n | prompt_ms | predicted_ms | predicted t/s | draft_n / accepted | mean len | acc_rate_per_pos |
|---|---:|---:|---:|---:|---:|---:|---|
| `iter34-s0-fixed15-d16k` | 16389 | 173198.041 | 9113.95 | 6.91248 | 306 / 40 | 2.82 | 0.818,0.455,0.318,0.136,0.091 |
| `iter34-s0-fixed5-d16k` | 16389 | 180617.794 | 8107.57 | 7.77052 | 108 / 40 | 2.82 | 0.818,0.455,0.318,0.136,0.091 |
| `iter34-s0-fixed15-d64k` | 65503 | 779814.10 | 10500.728 | 5.99958 | 306 / 40 | 2.82 | 0.818,0.455,0.364,0.182,0... |
| `iter34-s0-fixed5-d64k` | 65503 | 778594.073 | 10528.832 | 5.98357 | 128 / 36 | 2.38 | 0.692,0.346,0.269,0.038,0.038 |

- All four greedy `message_sha256` digests identical
  (`2e2f13fc45c4be4bee74d4842962da4c664086f3dd112c88bfb4c65f03cb722f`).
- d16K fixed width 5 was **+12.4 %** decode faster (7.7705 vs 6.9125 t/s);
  d64K fixed width 5 was **−0.27 %** (5.9836 vs 5.9996 t/s, within noise).
- The lv4 curves were front-loaded; no digest change and no >1 % deep loss, so
  Stage-0 did not stop before Stage 1. Reviewer noted the deep prior was
  weaker than the plan's central arithmetic: a never-accepted position needs
  ~9 rounds with `alpha=0.25`/`init=1.0` to fall below 0.10, so the adaptive
  average width over ~22 rounds is above fixed-5, whose upper-bound probe was
  already flat at d64K. Stage-1b passing therefore did not imply a deep win.
- GTT peaks: 22,188.7 / 22,886.1 / 22,798.2 / 22,092.2 MiB for the four arms;
  no OOM.

## Stage 1 — candidate screens

### Stage 1a shallow real-chat (order off-a, on-a, on-b, off-b)

- Summary `value` off `10.56/10.51`, on `10.57/10.72`; paired mean
  **10.535 → 10.645 t/s (+1.04 %)** (no guard regression).
- JSONL `predicted_per_second` off `18.450/18.493`, on `18.536/18.656`;
  paired mean **+0.68 %**, both directions positive.
- `message_sha256` identical for every prompt/rep in all four arms
  (`ddcd4fff...` rep1/rep3, `1345decc...` rep2), matching iter30 baseline
  shallow digests.
- lv4 identical all arms: `gen_tokens=326`, `gen_drafts=27` → mean drafted
  **12.074**; `acc_tokens=162` (acceptance 0.49693, 162/326); mean acc len
  7.0; all `acc_rate_per_pos` tails min 0.222 > floor 0.10, so the policy
  stayed at width 15 (**inactive shallow guard**).
- Adaptive INFO line appeared only on env=1 arms; graph reuse 5/10/14 and
  reallocs 0/0 all arms; GTT steady p90 ~22,050–22,114 MiB (one transient on
  on-a 22,819.8 MiB, no OOM).

### Stage 1b d16K screen (order off-a, on-a, on-b, off-b)

| tag | prompt_ms | predicted_ms | pps | draft_n | accepted | gen_tokens/gen_drafts | digest |
|---|---:|---:|---:|---:|---:|---:|---|
| off-a | 171511.232 | 9650.096 | 6.52843 | 306 | 40 | 13.909 (306/22) | `2e2f13fc...` |
| on-a | 171516.167 | 9212.428 | 6.83859 | 187 | 40 | 8.500 (187/22) | `2e2f13fc...` |
| on-b | 171832.785 | 9236.840 | 6.82051 | 187 | 40 | 8.500 (187/22) | `2e2f13fc...` |
| off-b | 171743.276 | 9275.889 | 6.79180 | 306 | 40 | 13.909 (306/22) | `2e2f13fc...` |

- Decode paired mean **6.6601 → 6.8296 t/s (+2.544 %)**, both directions
  positive (+4.75 % off-a→on-a, +0.423 % off-b→on-b).
- Prompt guard mean `prompt_ms` **+0.0275 %** (171,627.3 → 171,674.5 ms;
  within the 0.5 % bound).
- Policy active only on the on arms (INFO line); mean drafted tokens/round
  **13.909 → 8.500**; on `acc_rate_per_pos`
  `[0.818,0.455,0.364,0.136,0.045]` vs off
  `[0.818,0.455,0.318,0.136,0.091]`; accepted 40 both, mean len 2.82 both;
  digests identical all four arms.
- Graph reuse 17 off / 18 on, reallocs 0/0; GTT p90 ~22,114 MiB all arms
  (transients ~22,884 MiB, no OOM).

Stage 1 screens passed and proceeded to Tier 0/Stage 2.

## Tier 0 — correctness/numerics

- Generic same-binary Gemma Q4_K_XL KLD (`ctx512 chunks4 ub512 q8_0`, gates
  `MMVQ_FQ=2 LLAMA_IDX_K_RAW=1`), baseline vs candidate-off, baseline vs
  candidate-on, and candidate same-binary off vs on: all identical — **mean
  KLD −0.000000**, **max 0.000038**, 99.9 % 0.000038, **top-p 100.000 %**,
  **PPL 2409.272613**. This is a generic build/no-regression control only;
  it does not exercise Muse DFlash.
- E4B safe decode PPL (`ctx4096 ub1 chunks1 q8_0`), candidate off vs on:
  both **45.9449 ± 3.84970** (no 12K PPL run; stock 12K is unsafe/OOM).

## Tier 1 — deep d64K paired block (first block; no second block)

Order `off-a, on-a, on-b, off-b`; all prompt_n 65503; wall 814/794/797/810 s
(~53.6 min total):

| tag | prompt_ms | predicted_ms | pps | draft_n | accepted | gen_tokens/gen_drafts | digest |
|---|---:|---:|---:|---:|---:|---:|---|
| off-a | 803470.121 | 10836.101 | 5.81390 | 306 | 40 | 13.909 (306/22) | `2e2f13fc...` |
| on-a | 782870.122 | 11401.271 | 5.52570 | 194 | 37 | 7.760 (194/25) | `2e2f13fc...` |
| on-b | 785134.462 | 11436.317 | 5.50877 | 194 | 37 | 7.760 (194/25) | `2e2f13fc...` |
| off-b | 798982.214 | 10828.709 | 5.81787 | 306 | 40 | 13.909 (306/22) | `2e2f13fc...` |

- **Decode paired mean 5.81588 → 5.51723 t/s (−5.135 %)**; both directions
  negative (**−4.957 %** off-a→on-a, **−5.313 %** off-b→on-b); predicted_ms
  mean 10,832.4 → 11,418.8 ms (+5.413 %).
- `prompt_ms` mean 801,226 → 784,002 ms (**−2.15 %**, on faster; no guard
  regression).
- Work/round changes: draft rows `draft_n` **306 → 194** and mean drafted
  tokens/round **13.909 → 7.760** (rounds 22 → 25); accepted tokens **40 → 37**
  (mean accepted len 2.82 → 2.48; draft acceptance per draft token 0.1307 →
  0.1907). Per-round time fell 492.4 → 456.8 ms, but the extra 22→25 rounds
  and lost acceptance outweighed the per-round saving. lv4 on
  `acc_rate_per_pos` `[0.720,0.440,0.280,0.040]` vs off
  `[0.818,0.455,0.364,0.182]`; `dur_draft_ms` 1656/1689 off vs 2132/2200 on.
- Adaptive INFO line appeared only on env=1 arms; all greedy digests identical
  full `2e2f13fc45c4be4bee74d4842962da4c664086f3dd112c88bfb4c65f03cb722f`.
- Graph reuse 16 off / 18 on; reallocs 0/0 all arms. GTT peaks
  22,884.6/22,472.5/22,886.5/22,883.8 MiB (off-a/on-a/on-b/off-b), all no OOM;
  on-a had a sustained (~17.8 s) 22,472.5 MiB peak, others single-sample load
  spikes; p90 off 22,114.5/22,395.0 vs on 22,295.4/22,413.6 MiB.
- No second block was run: the result is not near the +0.5 % near-threshold
  band.

## Why rejected — failure mechanism and warm-up caveat

1. **Acceptance criteria failed.** Path 1 required deep paired mean ≥ +5 %
   and both order directions positive; observed **−5.135 %, both negative**.
   Path 2 required ≥ +0.5 % with both directions positive; also failed.
   Path 3 capacity was not pre-registered and no ≥100 MB return was measured.
2. **What went wrong is shrink-induced acceptance/round loss.** The policy
   did far less drafting work per round and was faster per round, but the
   shortened block also changed the accepted-token yield (40 → 37) and raised
   the round count 22 → 25; each extra round pays a full target-verify pass
   (the dominant stage at d64K), so total decode slowed 5.1 % in both
   directions despite identical greedy output and a faster prompt. The d16K
   arm shows why the sign is not universal: there width fell 13.909 → 8.500
   while accepted stayed 40 and rounds stayed 22, yielding +2.544 %; at d64K
   acceptance fell and rounds rose.
3. **Warm-up schedule caveat.** This failure is **not merely cold-start lag**
   (the first rounds running wide before the EMA shrinks). It persists as
   shrink-induced acceptance loss during steady state, so a warm-up schedule
   alone is not expected to fix it and may worsen it if width–quality coupling
   is the cause. Any warm-up/cooling follow-up must be evaluated only with a
   width-stability/quality fix and hard digest/KLD/shallow/deep/GTT/graph
   gates plus per-round width logging (owner-directed follow-up item; keep
   steady-state `alpha=0.25`/`floor=0.10`/`probe=0.25`).
4. **Constants were not tuned** in this iteration, per the plan's pre-registered
   stop rule; do not retune alpha/floor/probe on these results.

## Disposition / cleanup

- **No production patch carried.** No changes to `patches/`, `manifest.tsv`,
  `series`, `STACK.md`, `BENCHMARKS.md` or `README.md`; baseline
  `igpu-build` `d830ee1d3` and `build-igpu/bin` (build13526) untouched.
- Probe diff preserved at `/tmp/opencode/iter34.diff`; probe worktree/branch
  (`llama-iter34` / `iter34-muse-adaptive-draft`) removed after the diff was
  preserved; raw runs retained under `$BENCH_ROOT/results/runs/iter34-*`
  (including Stage-0, Stage-1a/1b, Tier-0 and Tier-1 logs/JSONL/profile/GTT).
- Review/governance artifacts retained: `TUNING-PLAN-iter34.md`,
  `TUNING-EVIDENCE-iter34.md`, `TUNING-VERDICT-iter34.md`, controlled
  `libggml-hip` equivalence waiver in the evidence doc.

## Next target / re-rank

Per the plan's failure path and the current checklist (orchestrator updates
`CHECKLIST.md`; this doc records the decision):

- **Next high backlog:** `kvu-hip-kv-rows` (HIP `flash_attn_ext_rows` for
  unified KV; check PR watchlist #35400/#33992 first on gfx1152),
  `batch-serving-throughput` (small-model np=8/16/32/64 batching ladder), and
  the owner-directed high follow-up **adaptive draft warm-up/cooling
  schedule** with the caveat above (failure is shrink-induced acceptance/round
  loss, not only cold-start lag; keep steady-state constants; evaluate only
  with a width-stability/quality fix).
- Medium re-rank options from the plan remain: `qwen4-shortrow-q8-matvec`
  (check existing `_fq` `mul_mat_vec_q8_0_fq_rows` coverage first),
  `gdn-chunk-fusion-v2`, `strix-decode-fusion-sweep`,
  `gemma-swa-decode-profile`, `muse-dflash-depth-paired`, pending smokes
  (`qwen-config-smoke`, `muse-image-384k-smoke`, `llamaswap-timeslice-smoke`,
  `gate-on-kld-table`, `next-igpu-release`). Do not reopen rejected iter29
  prefill-attention width/tile or iter30 DFlash cache/pipeline paths without a
  new mechanism/evidence.
