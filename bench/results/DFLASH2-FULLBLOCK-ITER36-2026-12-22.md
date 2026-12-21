# DFlash2 full-block draft geometry + adaptive verify prefix — iter36 ACCEPT (2026-12-22)

**Question.** On Muse Glimmer 1.5 30B Q4_K_XL + DFlash2 Q4_K_M long-context
decode, can DFlash2 keep its trained full-block draft geometry for the
forward/lattice while truncating only the returned draft prefix to an adaptive
verify width, removing target-verify work without the iter34 shrink-induced
acceptance loss and without changing greedy output?

**Verdict: ACCEPT as series entry 8**
(`dflash2-fullblock-adaptive-verify.patch`, role `core`, default-off host/common
patch) under **Path 2 (stackable micro-win)**. Deep d64K paired decode across
two order-reversed blocks improved **5.92235 → 6.10929 t/s (+3.157 %)** with
both combined directions positive (**+2.745 %** / **+3.572 %**), identical
greedy digests, no graph reallocs, and equal GTT p90/no peak growth. Path 1
(+5 % deep) was **not** met; Path 2 (≥ +0.5 % paired mean, both directions
positive, strict work removal, quality at control floor, guards within bounds)
passes. The patch is accepted locally only: **not pushed, tagged, or in the
current baseline build yet**; the next rebuild/tag must include **8 patches**
(pending iter35 patch 7 + this patch 8). Baseline worktree/build were left
untouched at `d830ee1d3` / build13526 / 6 patches.

## Setup and artifacts

- Measured cumulative stack: base `d830ee1d3` = upstream `075e6c75d9` +
  **6 patches**, build13526; accepted patch 7 (`hip-fa-sparse-quant-kv.patch`,
  iter35) was pending the next rebuild and not in the measured binary.
- Candidate worktree `$BENCH_SRC/llama-iter36`, branch
  `iter36-dflash2-fullblock-verify`, base `d830ee1d3`; final diff
  `/tmp/opencode/iter36.diff` sha256
  `d01cf56aec3680cedbefb99345906084ecad5cc02747241d05fc7bdda33d4de3`
  (3 files, +210/−11: `common/common.h`, `common/arg.cpp`,
  `common/speculative.cpp`). No model/kernel/server/CMake/harness/GGUF change.
- Candidate `llama-server` sha256
  `e427d4ea2beb3211c2012da19596025a407dd32d9b329778bc357df0b43370aa`;
  candidate `llama-perplexity` sha256 `86975d9c...`.
- Tier-0 static proof `/tmp/opencode/iter36-objcmp.txt`: object set 174/174,
  device metadata/symbols 164/164, device `.text` 164/164 (82 raw + 82 exact
  `-fmacro-prefix-map` recompiles, fails 0, 0 controlled CUID-layout
  exceptions), outer `.text` 174/174 equal.
  Controlled-equivalence exception recorded before Stage 2 GPU work: literal
  `libggml-hip.so.1.3.0` SHA differs from baseline `1db9ef3d...` (candidate
  `dc542233...`, size 134,907,656 vs 134,907,416 B) only by embedded worktree
  path/CUID metadata, with unchanged device code/metadata/symbols/text from
  the 174/174 object proof.
- Artifacts: plan `bench/results/TUNING-PLAN-iter36.md`, raw evidence
  `bench/results/TUNING-EVIDENCE-iter36.md`, reviewer verdict
  `bench/results/TUNING-VERDICT-iter36.md` (accept Stage 1 implementation);
  raw runs under `$BENCH_ROOT/results/runs/iter36-*`. Tester ran all GPU arms
  via `bench/run.py` only, under `gpu-first` / `performance`, `MemoryMax=27G`,
  single owner, no concurrent CPU/build job. Fixed Muse config:
  `Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf` + Q4_K_M mmproj +
  `dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf`, `--spec-type draft-dflash2
  --spec-draft-n-max 15`, q8_0/q8_0 KV, `--np 1 --ctx 393216`, `--chat
  --ignore-eos --tg 64`, `--lv 4 --spec-profile --gtt-trace`, `--dev ROCm0`,
  env `GGML_CUDA_MMVQ_FQ=2 LLAMA_IDX_K_RAW=1`, plus
  `LLAMA_ARG_SPEC_DRAFT_FULL_BLOCK=<0|1>` and
  `LLAMA_ARG_SPEC_DRAFT_ADAPTIVE=<0|1>` on the candidate.

## Mechanism

- `common/common.h` adds default-off booleans `adaptive = false` and
  `full_block = false` to `common_params_speculative_draft`; `common/arg.cpp`
  adds `--spec-draft-adaptive` (`LLAMA_ARG_SPEC_DRAFT_ADAPTIVE`) and
  `--spec-draft-full-block` (`LLAMA_ARG_SPEC_DRAFT_FULL_BLOCK`) using the
  existing truthy env handling (unset/`0` leaves baseline behavior).
- DFlash2 (`common/speculative.cpp`) computes `n_verify_max =
  min(params.n_max, block_size - 1)`, a policy width from the shared
  adaptive width (or `params.n_max`), and `n_block_len = full_block ?
  block_size : n_draft_batch + 1`. `block_size` comes from the existing
  `dflash.block_size` metadata (generic; 16 = anchor + 15 draft positions for
  Muse), so no model/layer/shape hardcoding. With `full_block` on, each
  drafting sequence adds `block_size` tokens, so the conv/selector graph sees
  the trained `tokens_per_block == block_size`; the lattice walk is bounded by
  `n_verify_eff` and the existing `p_min` early stop stays inside the returned
  prefix (`p_min=0` skips the softmax as baseline). Non-fitting full blocks
  are safely declined per sequence before batch add.
- The adaptive policy reuses the iter34 per-sequence per-position acceptance
  EMA scaffold and constants unchanged: `alpha=0.25`, `init=1.0`,
  `floor=0.10`, `probe=0.25`; leading prefix with rate ≥ floor clamped to
  `[max(1,n_min), n_max]`, one shared batch width = max across drafting
  sequences, `begin()` resets per-seq state, `accept()` updates positions
  `[0,last_draft)` and probes `last_draft` only on full accept while
  `< n_max`. `last_draft` records the **actual returned prefix**
  (`result.size()` after policy width, `p_min` break, `n_min` clear and
  `dp.n_max` cap), fixing the iter34 verdict finding; unreturned positions
  never update the EMA.
- Default-off path: `full_block=0` and `adaptive=0` preserves baseline
  `n_block_len = n_max + 1` and loop bound, no EMA allocations/logs/extra
  work, `accept()` is a no-op. Non-DFlash drafters warn once and are
  unchanged; `full_block` on non-DFlash2 warns and keeps baseline geometry;
  DFlash2 `adaptive` without `full_block` warns about the iter34 geometry
  shrink coupling.
- Files touched only `common/common.h`, `common/arg.cpp`,
  `common/speculative.cpp`; no verifier/server/model/kernel/harness change.

## Prior art and Stage -1 / Stage 0 proxy

- Prior art checked at planning time (details in `TUNING-PLAN-iter36.md`):
  strix `--spec-draft-adaptive` (`common/speculative.cpp` fields/EMA and
  shared `draft_width()`); we adopt the option/env scaffold and shared-width
  mechanics but not strix's accepted-count EMA (equilibrium ~5 would regress
  shallow), and strix still uses the coupled `n_block_tokens = n_draft + 1`
  geometry (no full-block decoupling). Upstream #34109 (open feature request
  adaptive DFlash-family draft length; no merged code), #33429 (open Adaptive
  Node Selection post-draft confidence/timing pruning, closest pruning prior
  art, not ported), and #35371 (open redundant DFlash2 copies/repeats,
  orthogonal draft-cost reduction). Baseline `d830ee1d3` already has
  `--spec-draft-p-min`, applied after the full-block forward/lattice, making
  it a valid no-build full-block truncation proxy.
- **Stage -1 (source proof, passed):** `common/speculative.cpp` sets
  `n_block_tokens = n_draft + 1`; `src/models/dflash2.cpp` derives conv block
  size and selector `tokens_per_block` from `n_tokens / n_blocks`, so reducing
  `n_draft` shrinks trained geometry; `p_min` is checked in the post-process
  lattice walk after the single `llama_process`, so full-block forward +
  truncated returned prefix is valid in host/common code only.
- **Stage 0a (no-source baseline p_min proxy, d16K):** baseline
  `llama-server` `3e67cae6...`, `n_max 15`, `p_min` arms 0/0.25/0.50/0.75;
  tags `iter36-s0-pmin{0,025,050,075}-d16k`, prompt_n 16389 all, `p_min`
  0: pps 6.74774 / draft_n 306 / accepted 40 / drafted-per-round 13.909 /
  mean len 2.82; .25: 7.30610 / 195 / 41 / 9.286 / 2.95; .50: 7.36514 / 76 /
  39 / 3.619 / 2.86; .75: 7.91240 / 52 / 39 / 2.600 / 2.95. All four greedy
  digests identical `2e2f13fc...`; graph reallocs 0/0; GTT peaks
  22,871.3/22,304.3/22,884.4/22,092.9 MiB (transient samples, no OOM).
- **Stage 0b (baseline p_min d64K decisive pair):** `p_min 0` vs `0.75`,
  prompt_n 65503 both, wall 794.36/815.50 s; p_min 0: prompt_ms 783,345.724,
  predicted_ms 10,866.101, pps 5.79785, draft_n 306, accepted 40, mean len
  2.82, drafted/round 13.909, rates `.818,.455,.364,.182,0...`; p_min .75:
  prompt_ms 805,830.093, predicted_ms 9,508.609, pps 6.62557, draft_n 40,
  accepted 35, mean len 2.67, drafted/round 1.905, rates
  `.952,.476,.190,.048,0...`. Decode **+14.3 %** (predicted_ms −12.5 %),
  digests identical `2e2f13fc...`, graph reallocs 0/0 (reused 16 vs 7), GTT
  peaks 22,867.8 vs 22,782.3 MiB (headroom 20.4 vs 105.9 MiB), no OOM; prompt
  phase 2.6 % slower in this single unpaired order (noted for paired prompt
  guard). Proxy confidence cutoff lost 5 accepted tokens while cutting mean
  drafted/round to 1.905 — a probe for the full-block/truncated-prefix lever,
  not acceptance evidence.

## Tier 0 — correctness, KLD/PPL controls

Candidate `llama-perplexity` `86975d9c...`, all rc0, tags
`iter36-t0-{gemma-kld-base-off,gemma-kld-base-on,gemma-kld-samebin,
e4b-ppl-off,e4b-ppl-on}`:

- Generic Gemma Q4_K_XL KLD (`ctx 512 --chunks 4 --ub 512 --kv q8_0`, gates
  `MMVQ_FQ=2 LLAMA_IDX_K_RAW=1`): baseline-vs-off, baseline-vs-on, and
  same-binary off-vs-on all **mean KLD −0.000000**, max/99.9 % **0.000038**,
  **top-p 100 %**, PPL **2409.272613**. This is a generic build/no-regression
  control (does not exercise Muse DFlash).
- Safe decode PPL on Gemma4 E4B Q4_K_XL (`--ctx 4096 --ub 1 --chunks 1
  --kv q8_0`): off/on both **45.9449 ± 3.84970**.
- Path exactness for Muse DFlash2 is the greedy `message_sha256` gate:
  identical off==on and matching baseline
  `2e2f13fc45c4be4bee74d4842962da4c664086f3dd112c88bfb4c65f03cb722f` on
  shallow, d16K and d64K (see stages below). No KLD shape exercises Muse
  DFlash2.

## Stage 2a — shallow real-chat guard

Order `off-a, on-a, on-b, off-b`, `--chat --prompts-file
bench/server_prompts.json --ignore-eos --tg 64 --reps 3 --np 1 --ctx 393216`;
tags `iter36-t2-shallow-{off,on}-{a,b}`.

- Greedy `message_sha256` identical all arms (`ddcd4fff...`/`1345decc...`).
- lv4 identical: 326 gen drafts, 162 accept, mean drafted 12.074 (width 15
  inactive, shallow tail > floor 0.10).
- Summary value off 10.555 → on 10.590 (**+0.33 %**); JSONL pps **−0.30 %**
  (both within the 0.5 % guard).
- GTT steady p90 equal (single-sample transient on-a 22,814.6 MiB); no OOM.
  Adaptive/full-block INFO lines only on the on arms.

## Stage 2b — d16K fixed verify-prefix widths with full-block geometry

Candidate arms `FULL_BLOCK=1 ADAPTIVE=0`, `--spec-draft-n-max 5` /
`7` vs off, d16K corpus/chat; tags `iter36-t2-d16k-{off,fb5,fb7}`.

| arm | decode t/s | accepted | mean len | drafted/round |
|---|---:|---:|---:|---:|
| off (`n_max 15`) | 6.745 | 40 | 2.82 | 13.909 |
| full-block `n_max 5` | 7.779 (**+15.3 %**) | **41** | 2.95 | 5.000 |
| full-block `n_max 7` | 7.710 (**+14.3 %**) | **41** | 2.95 | 6.905 |

All digests identical `2e2f13fc...`, graph reallocs 0/0, GTT p90 equal.
Full-block geometry preserves/increases acceptance at shorter verify widths
(no iter34 shrink signature).

## Stage 2c — d16K adaptive full-block screen

Order `off-a, on-a, on-b, off-b`, env `FULL_BLOCK=1 ADAPTIVE=1` on vs `0/0`
off; tags `iter36-t2-d16k-{off,on}-{a,b}`.

- Off mean pps 6.7613 → on 7.0104 (**+3.68 %**; directions +3.43 %/+3.94 %).
- Drafted/round **13.909 → 8.522**; accepted **40 both**; mean len 2.82→2.74;
  digests identical `2e2f13fc...`; graph reuse 17/reallocs 0 all; GTT p90
  equal 22,044.5 MiB; INFO lines only on on.
- **Known tag collision:** Stage 2c off arms reused Stage 2b
  `iter36-t2-d16k-off-a/off-b`, overwriting their gtt-trace/sys-server
  sidecars (JSONL/log/spec-profile intact; Stage 2b decision evidence is in
  summary/JSONL).
- **Owner-approved guard exception (2026-12-21, option 2):** Stage 2c
  `prompt_ms` paired mean was **+0.674 %** vs off (171,330 → 172,484 ms;
  on-a outlier +1.46 %, reverse on-b −0.11 %), above the plan's 0.5 % bound.
  Changed code runs only in decode draft/accept and is prompt-unaffected by
  construction; the owner chose to **waive this as noise and proceed directly
  to Stage 2d deep** without a Stage 2c rerun. Recorded here and in HANDOFF.

## Stage 2d — deep d64K paired acceptance (two blocks)

Candidate `llama-server` `e427d4ea...`; all rc0; prompt_n 65503 all; flags
`--depth-prompt 65504 --prompt-source bench/results/corpus-large.txt --chat
--ignore-eos --tg 64 --reps 1 --np 1 --ctx 393216 --kv q8_0 --lv 4
--spec-profile --gtt-trace`, env on = both flags 1, off = both 0.

### Block 1 — `iter36-t2-deep-{off,on}-{a,b}`

Order `off-a, on-a, on-b, off-b`; wall 792.1/792.3/789.3/791.8 s.

| tag | prompt_ms | predicted_ms | pps | draft_n | accepted | mean len | drafted/round | digest |
|---|---:|---:|---:|---:|---:|---:|---|---|
| off-a | 781331.001 | 10666.169 | 5.90653 | 306 | 40 | 2.82 | 13.909 (306/22) | `2e2f13fc...` |
| on-a | 781553.491 | 10602.574 | 5.94195 | 194 | 38 | 2.58 | 8.083 (194/24) | `2e2f13fc...` |
| on-b | 778910.218 | 10214.742 | 6.16756 | 194 | 39 | 2.70 | 8.435 (194/23) | `2e2f13fc...` |
| off-b | 780977.025 | 10665.267 | 5.90703 | 306 | 40 | 2.82 | 13.909 (306/22) | `2e2f13fc...` |

- Decode paired mean **5.90678 → 6.05475 t/s (+2.505 %)**; directions
  **+0.600 %** (off-a→on-a) and **+4.410 %** (off-b→on-b), both positive.
- `prompt_ms` mean 781,154.0 → 780,231.9 ms = **−0.118 %** (on faster; no
  guard regression).
- lv4 on rates on-a `[.750,.417,.333,.083]`, on-b `[.783,.435,.348,.130]` vs
  off `[.818,.455,.364,.182]`; accepted 40→38/39; mean len 2.82→2.58/2.70;
  draft rows 306→194; rounds 22→24/23; `dur_draft_ms` off 1,673/1,683 vs on
  1,771/1,682 (full-block draft compute unchanged); adaptive/full-block INFO
  only on on arms; all digests identical.
- Graph reuse off 16 / on 18,17; reallocs 0/0 all. GTT peaks
  22,814.6/22,814.6/22,110.4/22,814.6 MiB, all under total 22,888.2; p90
  identical 22,044.5 MiB; no OOM.
- Directional spread (0.600 % vs 4.410 %) is comparable/larger than the
  2.505 % mean, so the plan's second-block rule triggered.

### Block 2 — `iter36-t2-deep2-{off,on}-{a,b}`

Order `off-a, on-a, on-b, off-b`; all rc0; prompt_n 65503; wall
805.23/788.91/806.74/790.85 s.

| tag | prompt_ms | predicted_ms | pps | draft_n | accepted | mean len | drafted/round | digest |
|---|---:|---:|---:|---:|---:|---:|---|---|
| off-a | 794382.186 | 10681.540 | 5.89803 | 306 | 40 | 2.82 | 13.909 | `2e2f13fc...` |
| on-a | 778579.881 | 10183.530 | 6.18646 | 194 | 39 | 2.70 | 8.435 | `2e2f13fc...` |
| on-b | 796325.568 | 10258.573 | 6.14121 | 194 | 39 | 2.70 | 8.435 | `2e2f13fc...` |
| off-b | 780155.607 | 10538.924 | 5.97784 | 306 | 40 | 2.82 | 13.909 | `2e2f13fc...` |

- Block 2 decode off mean 5.93793 → on 6.16383 t/s **+3.804 %**; directions
  +4.890 % (a) and +2.733 % (b), both positive.
- Block 2 prompt mean 787,268.9 → 787,452.7 ms +0.023 % (no guard issue).
- Block 2 lv4 on: `gen_tokens=194`, `gen_drafts=23`, drafted/round 8.435,
  accepted 39, mean len 2.70, rates `[.783,.435,.348,.130]`; off unchanged
  306/22 = 13.909, accepted 40, mean len 2.82, rates
  `[.818,.455,.364,.182]`. Adaptive/full-block INFO only on on; graph reuse
  16 off / 17 on; graph reallocs 0/0 all; GTT p90 22,044.5 MiB all, peaks off
  22,814.6 vs on 22,110.4 MiB (no peak > off+100 MiB; single samples; no OOM).
- **Combined blocks 1+2:** off mean **5.92235** → on **6.10929 t/s =
  +3.157 %**; combined pair-direction means **+2.745 %** (a) and **+3.572 %**
  (b), both positive; combined `prompt_ms` off 784,211.5 → on 783,842.3 ms
  (**−0.047 %**). All digests identical
  `2e2f13fc45c4be4bee74d4842962da4c664086f3dd112c88bfb4c65f03cb722f`.

## Verdict against the pre-registered paths

- **Path 1 (+5 % deep speed bar):** not met (combined +3.157 %).
- **Path 2 (stackable micro-win ≥ +0.5 %, both directions positive):**
  **passes.**
  1. **Quality unchanged:** greedy digests identical off==on and to baseline
     `2e2f13fc...` on shallow/d16K/d64K; Tier-0 Gemma KLD at control floor
     (mean −0.000000, max/99.9 % 0.000038, top-p 100 %, PPL 2409.272613);
     E4B PPL 45.9449 both. Path exactness is the greedy digest; no KLD shape
     exercises Muse DFlash2.
  2. **Consistent wall-clock gain:** two order-reversed deep d64K blocks,
     combined +3.157 % paired mean, both combined directions positive
     (+2.745 %/+3.572 %); first block +2.505 % and second +3.804 % reported.
  3. **Strictly less work in the changed path:** `draft_n` **306 → 194**,
     drafted/round **13.909 → 8.08–8.44**, target verify rows **~34 % fewer**
     (draft tokens −36.6 %, plus per-round anchor rows); full-block draft
     geometry unchanged (`dur_draft_ms` similar) and no new kernels; source
     confirms full-block forward is the baseline draft forward, only the
     returned/verified prefix is truncated.
  4. **Guards / memory:** shallow value +0.33 %, JSONL −0.30 % (within 0.5 %);
     d16K decode positive (+3.68 % adaptive, +15.3/+14.3 % fixed full-block);
     deep prompt guard −0.047 % combined; graph reallocs 0/0 and reuse not
     collapsed; GTT p90 equal 22,044.5 MiB and no peak growth; no OOM. The
     Stage 2c d16K prompt_ms +0.674 % outlier was waived by owner option 2
     before deep (recorded above).
  5. **Generic / default-off:** metadata `block_size`, configured `n_max`,
     no model/layer/shape hardcoding; unset/`0` off path identical to baseline
     (no new INFO/alloc/work); serve/config changes none.
  6. **Stack incrementally:** measured on the current cumulative stack
     `d830ee1d3` (upstream `075e6c75d9` + 6 patches, build13526). Patch 7 was
     accepted on the same base but not yet in a rebuilt binary; patch 8 is
     host/common and disjoint from patch 7's HIP sparse-tile code, but
     additivity is not assumed — the next release rebuild/suite must include
     both (8 patches) and refresh the published matrix.

## Limits and caveats

- Deep d64K is measured on greedy corpus decode; d128K/384K were **not**
  filled (384K projected/headroom caution, label projections only).
- Adaptive truncation still lowered accepted tokens slightly at deep
  (40→38/39) and raised rounds 22→23/24; the net win is from fewer target
  verify rows with full draft compute unchanged — it is a stackable exact
  work-removal win, not a +5 % deep jump.
- Reviewer noted non-blocking items: optional one-line warning for adaptive on
  LiliCorr (silently ignored), adaptive EMA/last-draft are not serialized in
  slot state (begin() resets per request; greedy output unaffected), and the
  enabled-path `dp.n_max` cap vs `n_min` clear ordering near context tail
  (default-off preserves baseline exactly). None affected measured gates.
- Stage 2c off-arm tag collision overwrote Stage 2b off sidecars (decision
  evidence in summary/JSONL); no measurement was fabricated from the missing
  sidecars.
- Patch 7 + patch 8 have not yet run together in a rebuilt binary; release
  suite must confirm the cumulative 8-patch stack.

## Disposition / cleanup / patch

- Accepted locally as series entry **8**
  `patches/dflash2-fullblock-adaptive-verify.patch` (role `core` in
  `patches/manifest.tsv`, `no-pr` with justification: new default-off
  host/common DFlash2 full-block geometry + adaptive verify policy, no
  upstream implementation/PR exists). Patch file/manifest/series entries were
  added by the orchestrator; **no upstream PR, no push/tag**.
- Candidate worktree/branch (`llama-iter36` /
  `iter36-dflash2-fullblock-verify`) removed after patch extraction; diff
  preserved at `/tmp/opencode/iter36.diff`; raw runs retained under
  `$BENCH_ROOT/results/runs/iter36-*`.
- Baseline `/var/home/fine/gitclones/igpu-build` at `d830ee1d3` and
  `/var/home/fine/gitclones/llama-cpp-860M/build-igpu/bin` (build13526, 6
  patches) were left untouched. **Next rebuild/tag must include all 8
  patches** (iter35 patch 7 + iter36 patch 8) and a refreshed release matrix.
- Docs updated on accept: `STACK.md` (overview + §8), `RELEASE-igpu.md`,
  `BENCHMARKS.md`, `README.md`, `HANDOFF.md`, `HISTORY.md`; checklist item
  `dflash2-fullblock-verify-truncation` removed by orchestrator.

## Next target

No active GPU job after closeout. Next queued high backlog:
`kvu-hip-kv-rows` (HIP `flash_attn_ext_rows` for unified KV; check PR
watchlist #35400/#33992 first on gfx1152), `batch-serving-throughput`
(small-model np ladder), and owner-directed `adaptive-draft-warmup-schedule`
(evaluate only with a width-stability/quality fix and unchanged steady-state
constants). Medium items remain in `CHECKLIST.md`.
