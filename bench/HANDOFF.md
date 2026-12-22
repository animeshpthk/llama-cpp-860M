# HANDOFF — current state

Updated **2026-12-22** after closing iter36 (DFlash2 full-block draft geometry
+ adaptive verify-prefix truncation accepted as series entry 8
`dflash2-fullblock-adaptive-verify.patch` under Path 2 stackable micro-win),
iter35 (corrected q8_0 sparse-KV tile accepted as series entry 7
`hip-fa-sparse-quant-kv.patch` under Path-2 deterministic work-removal +
reduced re-gate), and opening clean-upstream PR1 #35503 (issue #35501);
baseline/build unchanged (6 patches, build13526) until next rebuild, which must
include all 8 patches.

## Live serving state — 2026-12-21 (latest)

- **MuseChat:** scratch native-HIP hybrid build `/var/home/fine/llama-swap/muse-kv/bin/llama-server`
  (source `$BENCH_SRC/llama-iter35`, saved patch
  `/var/home/fine/llama-swap/muse-kv/muse-kv-hybrid.patch`; base `d830ee1d3` +
  PR #35154 SWA-cache types + native HIP IQ4_NL vec/tile FA). Config:
  `PARALLEL=2`, `KV_UNIFIED=1`, `CTX=393216`, `CTK/CTV=iq4_nl`,
  `CTK_SWA/CTV_SWA=f16`, `IMAGE_MAX_TOKENS=4096`, slot
  `MuseChat-iq4nl-swa16-np2-kvu.slot`. Validated with 4K cap: peak
  **21,957 MiB**, headroom **931 MiB**; global 1404 MiB + SWA f16 175.5 MiB
  (4608 cells because `kvu` reserves 2 windows); `kv_rows` disabled on ROCm so
  unified falls back to dense mask. `unloadTimeout=45`; wrapper fast-stop.
- **GemmaChat:** same hybrid binary (`SERVER_BIN=.../muse-kv/bin/llama-server`;
  old default binary rejected `--cache-type-k-swa`), `PARALLEL=4`,
  `CTX=524288` (4×128K), `CTK/CTV=iq4_nl`, `CTK_SWA/CTV_SWA=f16`, slot
  `GemmaChat-iq4nl-swa16.slot`. Validated peak **19,824 MiB**, headroom
  **3,064 MiB**; main global 2880 MiB + SWA f16 1200 MiB.
- **Wrapper/llama-swap:** `KV_UNIFIED` boolean `-kvu` fix; 50 ms health/slot
  polling; shutdown saves slot then SIGKILLs actual server `$pid` (no orphan,
  no TERM wait); unload-only **2.062 → 0.103 s** (final logs `server_stop_ms=12`
  Gemma unload); warm Muse→Gemma switches ~10.7→10.1 s and 13.7→11.2 s (cold
  Gemma→Muse load noise dominated). `unloadTimeout=45`; old slot names remain
  untouched; stale llama-swap capability cache cleared (repopulates on load).
- **Evidence:** `bench/results/HYBRID-KV-SERVING-2026-12-21.md`,
  `bench/results/LLAMA-SWAP-SWITCH-2026-12-21.md`,
  `bench/results/BATCH-SERVING-IDEAS-2026-12-21.md`; tool
  `bench/tools/llama_swap_switch.py`; raw runs under
  `$BENCH_ROOT/results/runs/{muse-smoke-hip-iq4nl-f16swa-perf,
  muse-ctx384k-iq4nl-f16swa-img4k,muse-smoke-hip-iq4nl-f16swa-np2-kvu-img4k,
  gemma-smoke-hip-iq4nl-f16swa-np4-512k}`.
- **Checklist priority readout (2026-12-22, after iter36 close):** waiting
  external = `dflash2-fullblock-pr` (PR #35503 open, issue #35501;
  clean-upstream evidence recorded; no comments/pushes without approval),
  `streaming-perplexity-pr` (#34900); active/ongoing
  = **none** (iter36 `dflash2-fullblock-verify-truncation` completed ACCEPT as
  patch 8; orchestrator removes the item). High backlog =
  `kvu-hip-kv-rows` (prerequisite for unified and batched KV),
  `batch-serving-throughput` (small-model np ladder), and owner-directed
  `adaptive-draft-warmup-schedule` (moved high after iter34; caveat failure is
  shrink-induced acceptance loss, not only cold-start lag; evaluate only with
  a width-stability/quality fix and unchanged steady-state constants); medium
  backlog = `batch-vllm-scope`, `batch-scheduler-token-budget`,
  `batch-decode-graph-gemm`, `kvu-swa-cache-reuse`, `next-igpu-release`,
  `dflash2-adaptive-pr2` (held PR2 draft); low/backlog =
  `batch-paged-kv-prefix` (large cross-cutting scoping),
  `kvu-dense-compaction`, and parked areas; `muse-adaptive-draft-length`
  closed REJECT at Tier-1 (no patch); removed stale closed `gemma-d512-tile`
  and replaced `vllm-sglang` with the vLLM-informed batched-inference items
  above. No active GPU job.

## Completed harness tooling (2026-12-22)

- **Outcome:** host-side benchmark reporting improvements, no GPU run/build/
  tag/PR. New `bench/tools/report_runs.py` (`show`/`pair`) reads summary.tsv +
  server JSONL/spec-profile/GTT/log artifacts, selects `decode_tps` vs
  `wall_tps`, reports paired directions/mean/spread, and guards digest, GTT,
  graph reallocs, OOM and sysfs fields (`--strict`, `--json-out`).
  `bench/tools/trace_bins.py` gained `--report` (full names, class/calls/us/
  total/share/growth, VGPR/SGPR/LDS/Scratch/workgroup/grid metadata from the
  trace CSV, spill/LDS flags, optional `--targets` JSON roofline join,
  `--warmup-bins`, `--nkv-offset`, `--sort deficit`).
  New `bench/tools/kld_buckets.py` computes confidence-bucketed per-token KLD,
  high-confidence mean/median and confident top-1 from `.kld` base/test/floor
  files; `kld_gate.py --buckets` saves test logits and runs it; server summary
  note now records weighted `decode_tps`, `prefill_tps` and `draft_acceptance`
  while `value` remains wall throughput (README clarified).
- **Validation:** `report_runs.py` on the PR1 clean-upstream deep ROCm tags
  reproduces direction deltas +13.14 %/+18.90 %, mean +16.02 %, digest
  `2e2f13fc...`, GTT/reallocs guards; synthetic fixture trips digest mismatch,
  GTT-over-total, nonzero reallocs and strict exit. `trace_bins.py --report`
  verified on `iter35f-trace16-g1` decode and `iter32-s0-pp2048-rt-adv2`
  prefill traces (warmup/offset/JSON/targets). `kld_buckets.py` on
  `base.kld` vs `base-ub128.kld` gives mean 0.011296 (known ~0.0114 re-batch
  floor), top-1 97.55 %, confident top-1 99.78 %, high-confidence bucket KLD
  0.000811. `uvx ruff check/format`, `py_compile`, `check_docs.py` pass;
  checklist `paired-results-report`, `trace-target-report`,
  `kld-confidence-buckets` removed. Artifacts are the three tools +
  `kld_gate.py`/`run.py`/README/HANDOFF changes.
- **Second batch (same session):** added `bench/tools/batch_sweep.py`
  (sequential `run.py server` sweep over `--np`, shared/distinct prefixes and
  spec-draft widths; optional non-overlapping real-text `--prompts-source`
  slices; combined JSON/TSV; dry-run verified); fixed `run.py server
  --prefix shared` with `--prompts-file` to reuse the first prompt; added
  `t0_mono`/`t1_mono` to server JSONL and `started_mono` to ClockSampler sysfs
  metadata; extended `host_profile.py` with per-bin sclk/PPT/temp/CPU-frequency
  sensor means and TSV columns; new `bench/tools/phase_power.py` aligns sysfs
  samples to request/prompt/decode/idle windows (diagnostic only). Synthetic
  phase-power and host-sensor fixtures pass; no GPU server run used to
  validate real timestamps yet. Checklist `shared-prefix-batch-sweep` and
  `phase-power-thermal-attribution` removed.
- **Third batch (same session):** `server_profile.py` now parses existing
  `LLAMA_TRACE=1` per-round `accepted X/Y draft tokens` lines into
  `spec_rounds`/`spec_rounds_summary` (slot/task/round, accepted/window, note,
  replay/effective_accepted, estimated `gen_pos_est`, timestamp) with optional
  `--rounds-jsonl`; `run.py server --spec-rounds` sets `LLAMA_TRACE=1`, implies
  `--spec-profile`, and writes `spec-rounds-<shape>-<stamp>.jsonl`. Synthetic
  log validation passed (normal, restore-checkpoint, replay, zero-accept paths);
  actual GPU smoke `harness-phase-smoke2` later confirmed 8 rounds and
  `gen_pos_est` 108->139. Checklist `spec-round-acceptance-trace` removed;
  prompt category/thinking metadata and plot remain optional follow-up.
- **Fourth batch (same session):** completed `server-phase-timeline` and
  `op-warm-cold-l2-sweep`.
  - Source probe stored at `bench/tools/server_phase_timeline_probe.patch`
    (baseline `d830ee1d3` scratch worktree only; not in `patches/series`), built
    dual HIP/Vulkan `llama-server`; `PHASE_TRACE` emits absolute CLOCK_MONOTONIC
    microseconds around tokenize/task enter/defer/launch/pre_decode/ckpt
    restore/target-process/spec-process/draft/verify/accept/decode batch/finalize.
    `run.py server --phase-timeline` sets `LLAMA_SERVER_PHASE_TIMELINE=1`, implies
    `--spec-profile`, writes `phase-timeline-<shape>-<stamp>.jsonl`, and
    `server_profile.py` parses paired durations + per-task wait summaries.
    Tester smoke `harness-phase-smoke2` rc0 (Gemma E4B + MTP, np1 ctx4096 pp128
    tg32): 132 PHASE_TRACE events, 8 spec rounds, gen_pos 108->139; no errors.
    Scratch worktree removed after smoke.
  - `bench/tools/op_sweep_hip.cpp` + `build_op_sweep.sh` (HIP event timing,
    256 MB L2-thrash fill flush, 32 warm graph copies to amortize host dispatch)
    and `run.py opsweep` wrapper with JSONL/summary/sysfs artifacts. Tester
    smoke `harness-ops-sweep-smoke5` rc0: `matvec_q4_0` 8.09 warm vs 31.74 us
    cold, `matvec_q8_0` 9.33 vs 34.81, `matvec_f16` 25.61 vs 50.93,
    `matmul_f16_512x1024x8` 10.61 vs 36.02, `add_f32_65536` 7.55 vs 30.00 us,
    all `non_monotonic=false`; 256 MB flush; short smoke sclk 881/998MHz
    (diagnostic only, no e2e/roof claim). Both checklist items removed.
- **Note:** `server_phase_timeline_probe.patch` is a local measurement probe,
  not a production patch; no upstream comments/pushes/tags.

## Upstream PR state (2026-12-22)

- **PR1 — OPEN #35503:** `spec : add optional full-block draft geometry for
  DFlash2`, base `master`, head `animeshpthk:pr/dflash2-fullblock`, commit
  `1bdd230b9bf98f70ef87a7aa3bfa3cc4cdc6e3f2`, 6 files +142/−8, `Fixes #35501`;
  0 comments/reviews at check. Issue #35501 open (owner-created
  `Feature Request: Optional full-block draft geometry for DFlash2 verify
  prefixes less than block_size - 1`). Branch pushed to owner fork `origin`
  only; no upstream push/comments by agent.
- **PR1 clean-upstream evidence** (base `3432cc9afa7624e8ce6bf6d6da65f7cf05a40f41`,
  clean dual-backend HIP gfx1152 + Vulkan Release builds, Muse Glimmer 1.5 30B
  Q4_K_XL + Q4_K_M mmproj + DFlash2 Q4_K_M, `--spec-type draft-dflash2
  --spec-draft-n-max 5 --spec-draft-p-min 0.25`, q8_0/q8_0 KV, ctx393216,
  np1, greedy tg64, no fork gates; all 18 arms rc0, digests identical
  `2e2f13fc45c4be4bee74d4842962da4c664086f3dd112c88bfb4c65f03cb722f`,
  graph reallocs 0/0, GTT p90 equal, no OOM):
  - **d64K paired mirror:** ROCm0 master 5.863, PR1 off mean 5.877 -> on
    **6.818 t/s (+16.02 %, dirs +13.14/+18.90 %)**, accepted 40 vs36,
    draft_n 102 vs126, acc/draft .392 vs .286; Vulkan0 master 4.564, off
    mean 4.510 -> on **4.780 t/s (+6.00 %, dirs +7.44/+4.58 %)**, accepted
    39 vs37, draft_n 112 vs120, acc/draft .348 vs .308.
  - **d16K guard:** full-block matches master short-width within single-arm
    noise (ROCm 6.834 vs6.862 −0.4 %, Vulkan 5.360 vs5.360 0.0 %), same
    digest/accepted counts; depth-driven effect.
  - Binaries master sha `640bebb5...`, PR1 sha `05b7d0d9...`, PR1 diff sha
    `51094414688f...`; CPU `test-arg-parser` pass. Raw tester record
    `/var/home/fine/llama-swap/pr-drafts/pr1-clean-upstream-evidence-2026-12-22.md`,
    matrix `pr1-clean-upstream-matrix.md`.
- **PR2 adaptive draft length — HELD, not committed/pushed/open:** worktree
  `/var/home/fine/llama-swap/pr-worktrees/llama-pr-dflash2-adaptive` branch
  `pr/dflash2-adaptive` (uncommitted diff sha `cf87c43f...`, 6 files +238/−2);
  draft body marked HOLD. Blocked on PR1 feedback/merge, clean-upstream
  standalone/composite measurements, DFlash/DSpark/LiliCorr scope/coverage,
  checkpoint-replay accepted-count fix and integration/state tests; link #34109
  and companion #35503.
- Worktrees: `/var/home/fine/llama-swap/pr-worktrees/llama-pr-dflash2-fullblock`
  (PR1, clean build-dual at `build/`), `.../llama-pr-dflash2-master` (clean
  upstream master `3432cc9a` dual build for PR1 evidence), `.../
  llama-pr-dflash2-adaptive` (held PR2). Drafts/evidence scratch:
  `/var/home/fine/llama-swap/pr-drafts/` (`dflash2-fullblock-issue.md`,
  `pr1-dflash2-fullblock-body.md`, `pr2-dflash-adaptive-body.md`,
  `dflash2-upstream-research-2026-12-22.md`, clean evidence/matrix files).

## Completed task (2026-12-22) — iter36 ACCEPT, DFlash2 full-block + adaptive verify as patch 8

- **Outcome:** iter36 `dflash2-fullblock-verify-truncation` **ACCEPT** under
  **Path 2 (stackable micro-win)** for series entry **8**
  `dflash2-fullblock-adaptive-verify.patch` (role `core` in
  `patches/manifest.tsv`, `no-pr`, ours, host/common, default off). Path 1
  (+5 % deep decode bar) was **not** met. Measured on base `d830ee1d3` =
  upstream `075e6c75d9` + **6 patches**, build13526; accepted iter35 patch 7
  was pending the next rebuild and not in the measured binary. Accepted patch 8
  adds to the pending stack, so the **next rebuild/tag must include all 8
  patches** (patch 7 + patch 8); baseline/build left untouched. Not pushed/
  tagged, no upstream PR. Result doc:
  `bench/results/DFLASH2-FULLBLOCK-ITER36-2026-12-22.md`; plan/evidence/
  verdict `bench/results/TUNING-{PLAN,EVIDENCE,VERDICT}-iter36.md`; raw runs
  `$BENCH_ROOT/results/runs/iter36-*`.
- **Change/mechanism:** 3 host/common files +210/−11 (`common/common.h`,
  `common/arg.cpp`, `common/speculative.cpp`; diff sha256
  `d01cf56aec3680cedbefb99345906084ecad5cc02747241d05fc7bdda33d4de3`);
  candidate `llama-server` sha256 `e427d4ea...`; no model/kernel/server/CMake/
  harness/GGUF change. Default-off `--spec-draft-full-block`
  (`LLAMA_ARG_SPEC_DRAFT_FULL_BLOCK`) makes DFlash2 compute the draft forward/
  lattice with the trained `block_size` geometry from `dflash.block_size`
  metadata (16 = anchor + 15 drafts for Muse; generic, no hardcoding) and
  truncate only the returned prefix to effective verify width; adaptive reuses
  iter34 per-position acceptance EMA scaffold/constants unchanged
  (`alpha=0.25/init=1.0/floor=0.10/probe=0.25`, shared batch max width) and
  records actual returned `result.size()` in `last_draft` (fixes iter34 verdict
  finding 4). `p_min` early stop remains inside prefix; off path baseline-
  identical, no new INFO/alloc/work; non-DFlash family and non-DFlash2
  `full_block` warn once/keep baseline geometry; DFlash2 adaptive without
  full-block warns about shrink coupling. Tier-0 static proof 174/174 objects,
  164/164 device metadata/symbols/text (82 raw + 82 exact prefix-map, 0
  CUID-layout exceptions), outer `.text` 174/174; literal `libggml-hip.so` SHA
  difference (`dc542233...` vs baseline `1db9ef3d...`) recorded as metadata
  path/CUID only under controlled equivalence.
- **Prior art / Stage 0 proxy:** strix `--spec-draft-adaptive` option/EMA/
  shared-width scaffold adopted, not its accepted-count EMA, and strix still
  couples `n_block_tokens = n_draft + 1`; upstream #34109 open adaptive
  DFlash-family length request; #33429 open ANS post-draft pruning; #35371
  redundant DFlash2 copies orthogonal. Stage -1 source proof passed. Stage 0
  baseline no-build `p_min` proxy (`n_max 15`): d16K p_min 0/.25/.50/.75 pps
  6.74774/7.30610/7.36514/7.91240, draft_n 306/195/76/52, accepted
  40/41/39/39, drafted/round 13.909/9.286/3.619/2.600, digests identical
  `2e2f13fc...`; d64K p_min0 5.79785 (306/40, 13.909) vs p_min.75 6.62557
  (+14.3 %, 40/35, 1.905), digests identical, prompt phase 2.6 % slower single
  unpaired order (noted).
- **Tier 0 / Stage 2a-c:** Gemma Q4_K_XL KLD off/on/same-binary all mean
  −0.000000 / max 0.000038 / top-p 100 % / PPL 2409.272613; E4B PPL off/on
  both 45.9449 ± 3.84970. Shallow `iter36-t2-shallow-*`: digests/lv4
  identical (326 drafts/162 accept, mean drafted 12.074, width 15 inactive),
  summary value +0.33 % / JSONL −0.30 % (within 0.5 %), GTT p90 equal. d16K
  fixed full-block n_max5/n_max7: 7.779/7.710 vs off 6.745 t/s (+15.3 %/
  +14.3 %), accepted **41 vs 40**, drafted/round 5.000/6.905, digests
  identical, reallocs 0/0. d16K adaptive full-block: off 6.7613 → on 7.0104
  (+3.68 %, dirs +3.43/+3.94 %), drafted/round 13.909→8.522, accepted 40 both,
  mean len 2.82→2.74, digests identical, reuse 17/reallocs 0, GTT p90 equal
  22,044.5 MiB. **Tag collision:** Stage 2c off arms reused Stage 2b
  `iter36-t2-d16k-off-a/b`, overwriting gtt-trace/sys-server sidecars
  (JSONL/logs/spec-profile intact; decision evidence in summary/JSONL).
- **Owner-approved exception:** Stage 2c d16K `prompt_ms` paired mean **+0.674 %**
  vs off (171,330→172,484 ms; on-a outlier +1.46 %, reverse on-b −0.11 %) was
  above the 0.5 % guard. Owner waived it as noise (option 2) on 2026-12-21 and
  proceeded directly to Stage 2d deep (no Stage 2c rerun) because changed code
  runs only in decode draft/accept and prompt is unaffected by construction.
  Recorded before deep.
- **Stage 2d deep d64K paired (two blocks):** block 1 `iter36-t2-deep-*` off
  mean 5.90678 → on 6.05475 t/s **+2.505 %** (dirs +0.600/+4.410), prompt
  −0.118 %; block 2 `iter36-t2-deep2-*` off 5.93793 → on 6.16383
  **+3.804 %** (dirs +4.890/+2.733), prompt +0.023 %. **Combined blocks 1+2:**
  off 5.92235 → on 6.10929 t/s **+3.157 %**, combined directions **+2.745 %/
  +3.572 %**, combined prompt **−0.047 %**. All prompt_n 65503; all digests
  identical `2e2f13fc45c4be4bee74d4842962da4c664086f3dd112c88bfb4c65f03cb722f`;
  `draft_n` **306→194**, drafted/round **13.909→8.08–8.44**, accepted 40→38/39,
  mean len 2.82→2.58–2.70, rounds 22→23/24, `dur_draft_ms` similar (full draft
  geometry compute unchanged), ~34 % fewer target verify rows. Graph reallocs
  0/0 all; GTT p90 equal 22,044.5 MiB, peaks no growth/no OOM (no capacity
  claim). Path 2 conditions verified; measured incrementally on cumulative
  `d830ee1d3` (patches 7+8 not yet run together in a rebuilt binary; release
  suite must confirm).
- **Disposition:** patch file/manifest/series entries added (entry 8, role
  `core`, `no-pr`); worktree/branch `llama-iter36`/
  `iter36-dflash2-fullblock-verify` removed after patch extraction; diff
  `/tmp/opencode/iter36.diff`; raw runs retained. Baseline
  `igpu-build` `d830ee1d3` and `build-igpu/bin` build13526 untouched.
  Docs updated: `STACK.md` (overview + §8), `RELEASE-igpu.md`,
  `BENCHMARKS.md`, `README.md`, `HISTORY.md`, this file. No active GPU job;
  next high backlog `kvu-hip-kv-rows`, `batch-serving-throughput`,
  `adaptive-draft-warmup-schedule`.

## Completed task (2026-12-21) — iter35 ACCEPT, q8_0 sparse KV tile as patch 7

- **Outcome:** iter35 **ACCEPT** for series entry **7**
  `hip-fa-sparse-quant-kv.patch` (ours; gate `GGML_CUDA_FA_SPARSE_QUANT_KV=1`,
  default 0). Final diff sha256
  `452f16bdfd9911a8150525dd8055d060f41a9971359d0e29803b57616871d25c` (6 files,
  +339/−3); final candidate `libggml-hip.so.1.3.0` sha256
  `148c6cbff1979ccadca6afb0e127d9e472088c510a1899f05952de20a15f7e16` on base
  `d830ee1d3`. New sparse-only loader + appended TU
  `template-instances/fattn-tile-sparse-quant.cu`; predicate matches gate0
  selection; fast Q8 explicit trailing `launch_fattn` occupancy override (F16
  table occupancy 6 head256 / 8 head128; dense callers 0; unique capsule
  proof). Dense gfx1152 device ELFs/disassembly/metadata 28/28 identical,
  baseline `.hip_fatbin` exact prefix (appended 167,808 B only sparse TU).
- **Final reduced re-gate (2026-12-21, `iter35f-*`):** streaming decode PPL
  ctx8192 `7.3911 ± 0.29910`, ctx12288 `4.7690 ± 0.14651` identical both gates;
  trace16 gate0 243,277 kernels / 5,218.8 ms / median 39.3 ms/bin
  (`dequantize_block_q8_0_f16<true,true>` 2,560 calls / 140.6 ms) vs gate1
  240,717 / 5,088.2 / 38.6 ms (conversion absent; q8 sparse tile 1,280 calls,
  61.5 µs mean, LDS 13,312, VGPR 144, grid `(32,48,2)` vs gate0 F16 tile
  71.4 µs / LDS 21,504); full `FLASH_ATTN_EXT --test` 4721/4721 both gates;
  targeted `n_kv_max=2051` 6/6 both (incl. head128 GQA8/GQA12); null KLD mean
  −0.000009 / max 1e-6 / top-p 100 %; Gemma KLD mean −0.000000 / max 5.1e-5 /
  top-p 100 %; Qwen 64K 21.18/21.33 vs 21.68/21.82 t/s paired +2.30/+2.36 %
  mean **+2.33 %**; Qwen 16K −0.60/−2.30 % mean −1.45 % (g0-r2 sd 0.60;
  unresolved, no speed claim); Gemma 16K same-binary neutral −0.11 %; Gemma
  64K candidate-gate0 vs baseline guard spot 21.65/21.61 vs 21.73/21.68 t/s
  paired +0.37/+0.32 % mean **+0.35 %**; invalid-env probes clean. No OOM; no
  memory/capacity claim.
- **History/diagnosis:** iter22 rejected old patch for Gemma q8 decode
  regression; iter35 first candidate +2.5–2.9 % wall failed decode exactness;
  Stage-3c config parity did not fix and slowed tile 58.5→117.3 µs; root cause
  gate1 predicate selected TILE at `n_kv` 4352–7936 where gate0 used VEC;
  Stage-3e predicate + Q8 config revert + occupancy override (after ODR fix)
  fixed exactness, tile 61.5 µs; 16K wall gain did not survive, 64K did.
  Old-lib/pre-fix numbers not final evidence.
- **Waived cells / host note:** dense Gemma 128K baseline/same-binary, 64K
  same-binary, F16 64K, prefill guards, 8K wall, GTT, reverse ctx12288 waived
  under owner reduced matrix on dense device/fatbin proof. Guard-spot TuneD
  daemon was `failed` (OOM-killed 12:41) with `tuned-adm active` DBus error;
  sticky sysfs matched `gpu-first` (`platform_profile performance`, boost 1,
  policies max 3.5 GHz, DPM card1 performance); post check daemon active again
  (not by tester). Recorded caveat only.
- **Owner amendment:** `TUNING-ROLES.md` records Path-2 deterministic
  work-removal (bit-exact/same-binary quality, strict trace/static removal,
  drift-aware ±3 % unresolved non-regression band, cumulative e2e deferred) and
  sparse-only reduced-re-gate precedent (exact dense device proof required;
  waived cells listed; invalid if dense device/linkage/dispatch changes).
- **State/artifacts:** result
  `bench/results/FA-SPARSE-QUANT-KV-ITER35-2026-12-21.md`; plan/evidence/
  verdict `bench/results/TUNING-{PLAN,EVIDENCE,VERDICT}-iter35.md`; raw
  `$BENCH_ROOT/results/runs/iter35f-*`, `iter35-*`; old iter14 result marked
  historical. Orchestrator adds patch file/manifest/series line and removes
  checklist `iter14-gemma-recovery-plan`. **Not pushed/tagged**; baseline
  `d830ee1d3` / build13526 / 6 patches and `igpu` branch/tag `igpu-20261217`
  unchanged until next rebuild; no active GPU job; harness repo HEAD
  `0486a007a2eb` and prior PMU/profiling state remain; iter34
  `muse-adaptive-draft-length` followed and was closed REJECT at Tier-1
  (below); next high backlog `kvu-hip-kv-rows`, `batch-serving-throughput`,
  and owner-directed `adaptive-draft-warmup-schedule`.
  Docs: `STACK.md`, `RELEASE-igpu.md`, `BENCHMARKS.md`, `README.md`, `HISTORY.md`.

## Completed task (2026-12-21) — iter34 Muse DFlash adaptive draft REJECTED, no patch

- **Outcome:** iter34 `muse-adaptive-draft-length` **REJECT / no production
  patch** at Tier-1 d64K. Result doc
  `bench/results/MUSE-ADAPTIVE-DRAFT-ITER34-2026-12-21.md`; plan/evidence/
  verdict `bench/results/TUNING-{PLAN,EVIDENCE,VERDICT}-iter34.md`; diff
  `/tmp/opencode/iter34.diff` (sha256 `6f8abf11...`, 3 common files +135/−5);
  raw runs `$BENCH_ROOT/results/runs/iter34-*`. Reviewer accepted the code
  implementation with the controlled `libggml-hip` path/CUID equivalence waiver
  recorded before Stage 1 (174/174 device objects equal; baseline and candidate
  SHAs differ only by embedded worktree path/CUID).
- **Stage/probe:** Stage -1 source proof passed; Stage 0 no-build fixed-width
  probe (base `d830ee1d3`, tags `iter34-s0-*`) gave d16K fixed15 6.91248 vs
  fixed5 7.77052 t/s (+12.4 %) and d64K fixed15 5.99958 vs fixed5 5.98357 t/s
  (−0.27 %, within noise); all digests identical `2e2f13fc...`. Stage 1a
  shallow guard: policy inactive (width stayed 15), summary value
  10.535→10.645 t/s (+1.04 %), JSONL +0.68 %, digests/lv4 counters identical.
  Stage 1b d16K: active, `draft_n` 306→187, accepted 40 both, mean width
  13.909→8.500, paired decode **6.6601→6.8296 t/s (+2.544 %)** both directions
  positive, prompt guard +0.0275 %, digests identical.
- **Tier0:** Gemma KLD mean −0.000000 / max 0.000038 / top-p 100 % / PPL
  2409.272613 all comparisons; E4B decode PPL 45.9449 both.
- **Tier1 d64K FAIL:** adaptive ON decode **5.5172 vs OFF 5.8159 t/s
  (−5.135 %)**, both directions negative (−4.957 % / −5.313 %); prompt faster
  −2.15 %; digests identical `2e2f13fc45c4be4bee74d4842962da4c664086f3dd112c88bfb4c65f03cb722f`.
  ON had `draft_n` 194 vs 306, accepted 37 vs 40, mean width 7.760 vs 13.909,
  rounds 25 vs 22; per-round time fell 492.4→456.8 ms but extra rounds and
  acceptance loss dominated. No second block (not near threshold). **Failure
  is shrink-induced acceptance/round loss, not just cold-start lag.** Both
  Path 1 and Path 2 failed; constants not tuned (do not tune
  alpha/floor/probe).
- **Disposition:** no patch carried; baseline/build unchanged; probe
  worktree/branch (`llama-iter34`/`iter34-muse-adaptive-draft`) removed after
  diff preserved (`/tmp/opencode/iter34.diff`); raw runs retained. Checklist
  item removed; owner directed `adaptive-draft-warmup-schedule` moved high
  with the caveat above. Next high backlog `kvu-hip-kv-rows`,
  `batch-serving-throughput`, plus that warm-up follow-up.

## Completed follow-up (2026-12-20) — profiling gaps closed

- **Docs/result:** `bench/results/PROFILING-GAPS-2026-12-20.md`; harness code
  in the closeout commit: `run.py host --dram ... --dram-interval` +
  `host_profile.py --dram-timeline` (busy/gap net bytes),
  `run.py server --dram... --image/--audio/--image-max-tokens` + slot-action
  timestamp hooks, `peak_ops.cpp` clock scan + pure-read/write and quantized
  matvec cases, new `tools/vk_perf_query.cpp`/`vk_stream.comp` rootless VK
  counter reader. No model/source patch; baseline `d830ee1d3`/build unchanged.
- **Weight-stream roofs:** quantized matvec `Q4_K`/`Q4_0`/`IQ4_XS` proxy
  98.69/101.89/101.43 GB/s (4000 reps; PMU raw 99.7–103.4, net 94.7–101
  depending idle; clocks ramp to ~2.90 GHz). The matvec kernel itself is at
  the pure-read roof; model decode gaps are attention/other kernels/host/launch.
- **Host timeline:** Qwen d0 decode wall 46.03 ms = 38.57 busy + 7.45 gap;
  net read 60.74 GB/s total, busy 64.88, gap 39.33; gap time 16.2 % wall carries
  **10.5 %** of net DRAM bytes. Gemma wall 35.65 =32.17+3.48; net 63.30,
  busy 64.80, gap 49.47; gap 9.75 % time carries **7.6 %** bytes. Gap traffic
  is platform-wide (CPU/PLE/copies/background + 0.5 ms sampling blur), not idle.
- **Spec decode/concurrency/slots/multimodal:** Gemma np1 cached net bytes/out
  tok 2.31 no-draft → **1.58 MTP** (−31 %, +36 % cached speed; acceptance
  47/61); np4 no-draft 1.17 → **0.74–0.76 MTP** (−36 %, +11–12 % speed);
  concurrency itself cuts bytes/output ~49 %. Muse cached 15.5 → **3.16–3.46
  DFlash15** (−78 %, ~3× cached speed; 53/139 accepted). Slot restore
  0.926 GB net / 0.104 s for 380 MB file (save 1.499 GB/0.110 s); bad files
  rejected. Vision deltas: Gemma +25.1 GB / +0.89 s prompt, Muse +55.8 GB /
  +3.84 s; E4B audio +5.19 GB / +1.03 s (same prompt/text controls).
- **Long context (decode):** Qwen 64K 2.875 net GB/tok (+1.2 % vs16K),
  21.36 t/s, 59.6 GB/s; sparse keeps bytes flat. Gemma 64K 3.211 (+22.5 %),
  20.56 t/s, 64.7 GB/s; **128K (J4) 4.024 net GB/tok (+25.3 % vs64K),
  16.17 ± 0.15 t/s, 63.2 GB/s** — linearly growing global KV; KV+other is
  45.6 % of read bytes at128K. Muse 64K 16.137 (+5.2 %), 5.03 t/s, 80.9 GB/s
  (~80 % pure-read roof). Fills: Qwen64K 219 s/7.19 TB, Gemma64K 358 s/6.69 TB,
  Muse64K 800 s/29.18 TB, Gemma128K 1489 s/16.43 TB. 384K unmeasured.
- **Rootless VK perf query:** RADV exposes 16 counters; single-counter queries
  complete ~0.05 s passes=1. Copy stream 20×128 MiB: VRAM read 2,684,364,224 B
  vs expected 2,684,354,560 (+0.0004 % exact); VRAM write 4,025,909,952 (~1.50×
  expected; needs calibration); L2 hit 33.33 %, L1 ~3e-6; GPU cycles
  151.1 M (~2.93 GHz), Waves 10,485,760 exact, VALU instr 42.29 M. Combining
  memory counters (passes=2) stalls the tool; standalone tool only, not wired
  into llama Vulkan backend dispatches yet. Script/compile in source header.
- **Next:** no active/ongoing checklist item or GPU job after this closeout;
  same backlog: next high `iter14-gemma-recovery-plan`; `muse-adaptive-draft-
  length` iter34 plan/worktree prepared (DFlash deep 64K acceptance 12.15 % and
  near-bandwidth target make adaptive width a plausible follow-up, unmeasured).
  Remaining gaps updated in `PROFILING.md`: 384K, long prefill, cached/repeated
  multimodal, real llama-swap concurrency, HIP per-kernel counters, VK backend
  wiring, power/temperature attribution.

## Direction readout and open profiling gaps (2026-12-20)

- **Decode:** Qwen sparse bytes flat to64K (2.690→2.875 GB/tok; root cause
  host16.2 % wall/10.5 % bytes + launch/kernel efficiency, pure-read roof61 %);
  Gemma global KV linear (2.242→3.211→4.024 GB/tok at d0/64K/128K, KV+attention
  32 %→45.6 % read bytes, 16.17±0.15 t/s at128K; bytes-bound); Muse dense
  weights15GB/tok (81 GB/s ≈80 % pure-read roof at64K; KV only+5.2 %).
  Matvec kernel roof ~99–102 GB/s; model gap is other kernels/host/launch.
- **Spec/concurrency:** Gemma MTP −31 % bytes/+36 % cached speed np1; np4
  concurrency itself −49 % bytes/tok, MTP np4 −36 % bytes but only+11–12 %
  speed (draft/launch lowers achieved BW49 vs69 GB/s). Muse DFlash shallow
  2.0–2.3× (acceptance43.5 %), deep64K one unpaired arm ~5.57–5.9 t/s vs
  no-draft cross-run5.0 (acceptance12.15 %, draft10.9 % wall, verify87.2 %)
  → adaptive width is a few-% deep gain, bounded; paired deep curve missing.
- **Prefill/multimodal/slots:** prefill not DRAM-bound (≤43 % pure-read roof);
  stay on exact work removal. Vision/audio costs are prompt/projector-side
  (Gemma image +25.1GB/+0.89s, Muse image +55.8GB/+3.84s, E4B audio
  +5.19GB/+1.03s; decode t/s unchanged); slot restore0.93GB/0.104s not a
  bottleneck. VK perf query validated standalone but not wired into Vulkan
  dispatches (write1.5× calibration, single-counter only).
- **Focus order:** 1) high `iter14-gemma-recovery-plan` — depth payoff now
  proven by Gemma KV share, must revalidate 64K/128K guards; 2) high
  `muse-adaptive-draft-length` — run paired deep curve (`muse-dflash-depth-
  paired`) before implementing/bounding upside; 3) Qwen decode host/launch/
  fusion (`qwen4-shortrow-q8-matvec`, `strix-decode-fusion-sweep`) and Gemma
  fixed-overhead (`gemma-swa-decode-profile`, `gemma-q8-producer-fq-overlap`);
  4) prefill exact stack (`iter20-mask-bounds-stack`, `gdn-chunk-fusion-v2`,
  `wmma-d256-spill-probe`); 5) medium profiling enablers
  `muse-dflash-depth-paired`, `hip-host-gap-attribution`,
  `vk-perf-query-backend-wiring`; low/parked `longctx-prefill-384k-pmu`.
  No active GPU job; baseline `d830ee1d3` unchanged.

## Completed task (2026-12-20) — PMU DRAM byte profiling

- **Outcome:** `bench/run.py b/suite --dram read|write [--dram-idle S]` and
  `--model` are wired (`bench/tools/dram_counters.py` `PmuGroup`, commit
  `c45dccc75`); all 24 runs on Qwen4, Gemma4-26B and Muse at `pp2048`/`tg128`
  d0/d16K exited 0 by the tester under `gpu-first`. Checklist item
  `pmu-dram-byte-profile` removed; result doc
  `bench/results/PMU-DRAM-PROFILE-2026-12-20.md`; raw runs
  `$BENCH_ROOT/results/runs/pmu-*`.
- **Headlines:** prefill is not DRAM-bound (clean timed raw total 30.2–47.5
  GB/s, net 27.4–43.7; read at most 40 % and write at most 11 % of the
  pure-direction ceilings; total ≤43 % of pure-read / ≤47 % of pure-write;
  depth lowers t/s without raising bandwidth). Decode net read bytes/token
  match GGUF active weights within 1.2–2.4 % at d0 (Qwen 2.690 GB vs 2.659;
  Gemma 2.242 vs 2.190; Muse 15.210 vs 14.917). Actual mix is not 2:1:
  prefill is 2.3–11:1 read:write raw, decode ≥15:1 raw (effectively pure
  read). Against the pure-read roof (101.4 GB/s net / 103.5 raw), Muse decode
  runs 83.3–83.7 GB/s raw read / 81.0 net = **~80 %** (raw 80.5–80.9 %, net
  79.9 %); Qwen ~60–61 % net / 62–63 % raw, Gemma ~66–67 % net / 67–68 % raw.
  16K decode extra read bytes vs d0: Qwen +0.152 GB/tok (5.7 %), Gemma +0.380
  GB/tok (14.5 %), Muse +0.124 GB/tok (0.8 %) — caps KV/sparse byte-removal
  gains.
- **Same-session roof calibration:** built `peak_ops_hip` from current
  baseline in `/tmp` (added `dram_read` `ggml_sum_rows` / `dram_write`
  `ggml_fill_inplace` cases to `bench/tools/peak_ops.cpp`), ran control 1 rep
  + target 2000 reps under `dram_counters.py --group` with 2 s idle
  before/after (inner `env LD_LIBRARY_PATH=...`): pure read **101.37 GB/s
  net** (raw 103.49; proxy 103.64–103.84; nominal −0.56 %), pure write
  **93.02 GB/s net** (raw 93.79; proxy 92.28–92.34; nominal −0.12 %), 2:1
  mixed `dram_add` **93.71 GB/s net** (read 62.60 + write 31.13; raw 96.72;
  proxy 94.38–94.61). Dated 102.3 proxy superseded; pure read is ~8 % above
  mixed/write; `peak_ops` clocks read `?` (`gpu-first` verified).
- **Phase cutting mandatory:** whole-process counters include 78–217 GB read
  load/init, warmup and 704–7143 GB depth fill; whole-process/timed ratio
  2.1–11.0×.
- **Access / limits:** CAP_PERFMON via `/home/fine/bin/python3.15-perf`
  (`BENCH_PERF_PYTHON` in `.env`/`.env.example`), `dram_counters.py --probe`
  opens `amd_df` type 11 channel 0; `amd_umc_0..3`/`amd_l3` exposed.
  `/sys/kernel/debug/dri` is absent even via `run0`, so debugfs/UMR/RGP/shader
  counters remain unavailable; integrated APU means no GPU-passthrough
  debugfs VM and no DKMS path. Counters are platform-wide (not GPU/kernel
  attribution); idle baseline varied 2.0–4.8 GB/s read and 0.7–2.9 GB/s
  write; raw + net both recorded.
- **Next:** no active/ongoing checklist item or GPU job. Next queued high
  `iter14-gemma-recovery-plan`; `muse-adaptive-draft-length` is paused high
  with iter34 plan/worktree `llama-iter34`/branch
  `iter34-muse-adaptive-draft`/state `/tmp/opencode/iter34/state.json` and
  scoped `reviewer-iter34` prepared untouched.

## Live state

- **Repo:** local `main` includes PMU harness commit `c45dccc75`, PMU ceiling
  commit `fd5723b0e`, pure-read/write ceiling `77ef5804c`, profiling-gaps
  closeout `55607e897`, harness HEAD `0486a007a2eb` (prior PMU/profiling state
  remains), and the iter35/iter36 closeout docs (patch 7 + patch 8 +
  manifest/series and commits handled in the same closeouts after scribe);
  **not pushed** (no stale untracked files). Earlier local commits: host-stage
  profiling, info-sweep doc/checklist, task-state. Local `upstream/master` was
  fetched to **`cd2112da8`** (2026-12-20); baseline worktree remains
  `d830ee1d3` (upstream `075e6c75d9` + 6 patches; accepted patches 7 and 8
  pending next rebuild) — no rebase yet.
- **Current baseline source/build (REBASED 2026-12-19):** source worktree
  `/var/home/fine/gitclones/igpu-build` branch `igpu-next` HEAD
  **`d830ee1d3`** = upstream `075e6c75d9` + **6-patch series** + CI workflow
  (9 series commits). Accepted patch 7 (`hip-fa-sparse-quant-kv.patch`) and
  patch 8 (`dflash2-fullblock-adaptive-verify.patch`) are pending the next
  rebuild/tag; build13526 below remains the 6-patch build; the next release
  rebuild must include all 8 patches.
  Build canonical dual succeeded in steambox with
  `SKIP_DEVICE_CHECK=1`, `JOBS=nproc` into this repo's
  `/var/home/fine/gitclones/llama-cpp-860M/build-igpu/bin`:
  - version `1.2.0-dev (build 13526, commit d830ee1d3)`; includes upstream
    PR #32741 merge `9eb67f8fe`, #35153 `b4db4eb` (`muse-glimmer-1.5` vision),
    #35195 BF16 accumulate; `libmtmd` strings include `muse-glimmer-1.5`.
  - executables: `llama-bench` cd6ea43b... (unchanged launcher),
    `llama-perplexity` bc31b673... (unchanged), `test-backend-ops`
    `964b223550c494eb02637ee837a13e708de3f6c6e22ac120d194acaddc0f8c09`,
    `llama-server` 3e67cae6... (unchanged).
  - key libs: `libllama-bench-impl.so` `89a1f27c...`,
    `libllama-perplexity-impl.so` `15c47b2b...`,
    `libllama-server-impl.so` `14e6e6db...`,
    `libllama.so.1.2.0` `a5e93c8d...`, `libggml-hip.so.1.3.0`
    `1db9ef3d3268b67b4f12b67a5b37e246252aabbe11e1d0f3503d282f983a5aeb`,
    `libmtmd.so.1.2.0`
    `d28910f2d150078961607311318b3cad7b40670702486da92c9828bebfccb62e`.
  - **Patch series 7→6:** `hip-sparse-tile-rdna.patch` retired because upstream
    now contains **PR #32741** (`9eb67f8fe`, 2026-12-18 18:43Z); its patch file
    and manifest row deleted, UPSTREAMED/STACK/README updated. The other 6
    patches reapplied cleanly after refreshing contexts for merged #32741:
    `hip-fa-decode-tile-rdna35.patch` (new `tile_kernel != NONE` guard +
    RDNA3.5 GQA8 heuristic) and `get-rows-raw-idx-k.patch` (resolve_fused_ops
    return placement) were regenerated with `git format-patch`.
  - **Baseline verification DONE 2026-12-19 on rebased build** (tester via
    `run.py`, runs under `$BENCH_ROOT/results/runs/`):
    - `baseline075e-fa-test` and `baseline075e-fa-test-gates` (env
      `GGML_CUDA_MMVQ_FQ=2 LLAMA_IDX_K_RAW=1`): full `FLASH_ATTN_EXT --test`
      **4715/4715 passed**, `3/3 backends passed`, no trap/NO_DEVICE_CODE.
    - `baseline075e-gemma-kld-control` (Gemma Q4_K_XL, q8_0, ctx512 chunks4
      ub512, gates on both arms): mean KLD **-0.000000**, max **0.000038**,
      99.9% 0.000038, median 0.000000, **top-p 100%**, PPL 2409.2726 both.
    - `baseline075e-gemma-kld-gates` (gates off base vs `MMVQ_FQ=2
      IDX_K_RAW=1` test, same config): identical numbers mean **-0.000000**,
      max **0.000038**, top-p 100%, PPL identical; base logits file sha
      `d75dcb8c...` identical in both runs. Old 98ab422e0 rows superseded.
- **No GPU job is active.** No probe worktree left behind for closed
  iterations (iter26–36 worktrees/branches deleted, including iter34
  `llama-iter34`/branch `iter34-muse-adaptive-draft` and iter36
  `llama-iter36`/branch `iter36-dflash2-fullblock-verify`; diffs preserved at
  `/tmp/opencode/iter34.diff` and `/tmp/opencode/iter36.diff`; raw runs
  retained). `host-stage-profile-method`
  completed 2026-12-20 (`HOST-STAGE-PROFILE-2026-12-20.md`): added
  `bench/run.py host` (rocprofv3 runtime/kernel/sys trace + target-only `/proc`
  sampler for CPU/faults/I/O/GGUF RSS/sclk), `bench/tools/host_profile.py`
  (wall-vs-kernel anchor bins, GPU-busy union, host gap split API vs outside
  API, sampler-window integration), in-band sclk in `run.py op`, and METHOD
  docs. First Qwen4 d0 captures done by tester; no source/config change.
  `q4-mulmat-ubatch` completed 2026-12-20 with **no production patch** (probe
  rejected at Stage-0b; see below); `muse-profile-dflash` completed 2026-12-20
  with no production cache/pipeline patch (see below).
  **Strix/upstream info sweep 2026-12-20** (`bench/results/INFO-SWEEP-2026-12-20.md`):
  found high backlog targets `qwen4-decode-smallweight-prefetch` (strix
  Qwen4-35B-A3B tg128 50.4→54.4 t/s, +7.9%), `qwen4-ple-host-profile`
  (host PLE gather invisible in kernel traces; upstream PR #33976 claims
  +14.6% gen/+32% prompt), and promoted `muse-adaptive-draft-length` to high
  (strix `--spec-draft-adaptive` prior art, upstream #34109). Also recorded
  profiling gaps (host stages, async server timers, op sclk, uncached serving)
  and medium items; no GPU job started.
  Active llama-swap models: `MuseChat`, `GemmaChat`, `GemmaE4BChat`,
  `QwenChat`, `QwenVision` (5). Model dir cleaned ~97GB→~78GB (Inkling,
  Qwen DFlash2, E4B dspark, stories15M deleted; GemmaE4BDspark profile
  removed). Muse vision smoke and baseline revalidation ran on this build;
  config has Muse mmproj + `IMAGE_MAX_TOKENS=4096` enabled.
- **Multi-model ISA audit COMPLETE (Phase 1–3):**
  `bench/results/MODEL-ISA-AUDIT-2026-12-19.md` (172 objects, 162 device,
  10,340 kernels / 7,595 non-stub; scan `/tmp/opencode/model-isa-audit/`).
  Phase-2/3 traces under `$BENCH_ROOT/results/runs/phase2-*`,
  `phase3-nanbeige-ub*`.
- **Muse Glimmer 1.5 ISA audit COMPLETE (CPU-only, 2026-12-19):**
  `bench/results/MUSE-ISA-2026-12-19.md`; raw
  `/tmp/opencode/muse-isa-audit/results.json` (source `d830ee1d3` build13526,
  gfx1152). GGUF: 418 Q4_K tensors + 313 F32, **no Q6_K**; 52 layers = 39
  SWA-2048 + 13 global, 32 Q/2 KV (GQA16), D128, FFN19968. DFlash draft: 5
  SWA layers, GQA4 D128, block16, target layers `[2,14,26,38,50]`.
  - Dense Q4_K clean: MMQ `<Q4_K,128,false,Q8,false,false>` 239/39 VGPR/SGPR,
    0 spills, 37.5 KiB dynamic LDS (128 threads, occ2, I64×J128), 2,689 static
    instr, 32 WMMA; LM-head row dimension 202048 takes fallback=true (254/42,
    0 spills, 4,131 instr) if it runs MMQ. Decode `mul_mat_vec_q<Q4_K,1,
    false,false,false>` 25/34 VGPR/SGPR, 0 spills, 0 LDS, 379 instr; FQ
    `MMVQ_FQ=2` declines Muse geometry (`ne10` 6656/19968, `wo` 4096×6656 rows
    >2048), so quantize_q8_1 + MMVQ is the active path.
  - Attention: decode q8_0 tile `<128,128,1,8,false,false,Q8_0,Q8_0>` (93/41,
    0 spills, 12,288 B LDS, 2,574 instr, 256 dot2+256 pk_fma, 0 WMMA); SWA and
    global launch the same kernels, SWA cache capped 2560 cells, global up to
    393216. Prefill uses q8_0→F16 conversion (`dequantize_block_q8_0_f16`,
    64/8, 0 spills, 617 instr) then WMMA `<128,128,8,8,F16,F16>` (256/107,
    **72 VGPR + 19 SGPR spills, 292 B private, 166 scratch**, 19,264 instr,
    384 WMMA, 1,905 LDS ops). At 384K one global layer converts 384 MiB F16
    write / ~204 MiB q8 read per ubatch (13 global layers ≈5.2 GB write /
    ~2.8 GB read). Spill-free direct-quantized tile sibling `<128,128,8,8,
    Q8_0,Q8_0>` is compiled (216/41, 0 spills, 33,792 B LDS, 6,071 instr) but
    dispatcher rejects it at `Q*GQA>64`. All D128 WMMA variants spill except
    8×2/16-col (0/0). No cache-modifier operands visible.
  - Verdict: no matmul spill or cache-hint lever; candidate rank = (1) prefill
    attention conversion + WMMA spill cost (profile first), (2) decode
    quantize/launch only if trace shows share; Stage-0 alone not sufficient,
    exact KLD/PPL + real trace/e2e required. No source change. Checklist
    `muse-isa-*` removed; next active `muse-profile-depth` (high/ongoing).
- **Muse Glimmer 1.5 depth profile COMPLETE (measured d0/16K/64K; d256/384
  projections):** `bench/results/MUSE-PROFILE-2026-12-19.md`; raw runs
  `$BENCH_ROOT/results/runs/muse-prof-{explore-d0,d0,d16k,d64k,tg-d0,tg-d16k,
  tg-d64k}/`, host logs `/tmp/opencode/muse-prof-*.log`. r3 gpu-first, q8_0
  KV, ub512, batch2048; marker `softcap_f32` once per batch/token.
  - Prefill trace-log `pp2048`: **101.08±0.73 t/s d0 → 90.13±0.01 d16K →
    69.33±0.13 d64K**; timed batch 20,226→22,676→29,484 ms: `mul_mat_q<Q4_K,
    128>` 18.15/18.10/18.11 s (89.8→79.8→61.4%), `flash_attn_ext_f16<
    128,128,8,8>` 0.714/3.186/9.938 s (3.5→14.1→33.7%), q8_0→F16 dequant
    4.0/21.9/66.2 ms (0.02→0.22%), other ~1.37 s flat. In flash: SWA 39 layers
    156 calls/batch flat ~0.95 s (16K 943.8 ms / 64K 946.5 ms); global 13
    layers 52 calls/batch 43.12→172.92 ms/call = **2.24→8.99 s/batch**
    (4.01× for 4× depth). Conversion is small; WMMA global attention drives
    depth. Linear fit ≥16K: flash_ms≈935.5+0.13737*depth → projected 256K
    batch ~56.5 s/~36.3 t/s, 384K ~74.5 s/~27.5 t/s; flash share ~65/~74%.
    (256K/384K not measured: fill ~85/~156 min; do not quote as measured.)
  - Decode trace-log `tg128`: **5.34±0.03 t/s d0 → 5.25±0.01 d16K → 5.00±0.00
    d64K**; kernel 182.55→186.87→196.46 ms/tok. `mul_mat_vec_q<Q4_K,1>` flat
    **179.4 ms/tok** (98.2→96.0→91.3%; fused gate/up `<...,true,...>` 52
    calls/tok 1,777.9µs =92.45ms; other `<...,false,...>` 313 calls/tok
    277.8µs =86.94ms); active bytes 14.9167 GB/tok ⇒ **83.2 GB/s** effective
    (bandwidth-bound). FQ wide kernel absent; `quantize_q8_1<float>` 105
    calls/tok×3.69µs = **0.388 ms/tok (0.2%)**; other ~2.69 ms. Tile
    `flash_attn_tile<128,128,1,8,Q8_0,Q8_0>` 0.73/4.86/14.37 ms/tok
    (0.4→2.6→7.3% of kernel); SWA 39 calls flat 1.60 ms/tok, global 13 calls
    0.240→0.971 ms/call =3.12→12.63 ms/tok (linear 4.04×). Projected no-draft
    wall ~4.2 t/s at256K, ~3.8 t/s at384K (projection).
  - Verdict: shallow prefill = Q4_K MMQ; deep prefill = global prefill
    attention WMMA (ISA 72+19 spills), conversion/decode-quantize below 0.3%
    each; decode is matvec-bandwidth-bound through64K. Next high backlog
    `muse-profile-dflash`; prefill-attention probe followed up 2026-12-20.
- **Muse prefill attention probe REJECTED at Stage-0 (2026-12-20):**
  `bench/results/MUSE-PREFILL-ATTN-2026-12-20.md`,
  `TUNING-PLAN-iter29.md`, `TUNING-EVIDENCE-iter29.md` (raw),
  `TUNING-VERDICT-iter29.md`; diff `/tmp/opencode/iter29.diff`; raw runs
  `$BENCH_ROOT/results/runs/iter29-*`. Host-only gate
  `GGML_CUDA_FA_RDNA35_D128_CFG` in `fattn.cu` tested existing compiled D128
  kernels, no new kernel/template/config: 0 baseline 8×8 (72/19 spills, 292B
  private), 1 16×4 (49/18, 200B), 2 32×2 (70/18, 232B), 3 direct q8_0 tile
  8×8 (0 spills), 4 8×4 half-width control (18/8, 76B). Candidate binary
  `test-backend-ops` `f1ccf14f...`, dual build rc0; Tier0 174/174 objects,
  10645/10645 metadata equal, target `.text` equal with prefix-map proof.
  Tier1 full `FLASH_ATTN_EXT --test` gates 0–4 each **4717/4717**, 3/3
  backends; targeted/eval/invalid/ineligible 23647/23647; 127 rc0 runs.
  Tier2 `run.py op` D128 GQA16 Q=512 (`nh=2,nr23=[16,1]`, nb512, mask);
  interleaved `0,1,2,3,4,4,3,2,1,0`; decisive q8_0 kv65536 gate0
  **150,863.93 us/run**: g1 163,620.08 (**+8.5% slower**, 0.922× speed; both
  directions slower), g2 186,352.75 (+23.5%), g3 direct tile 339,668.83
  (**+125.1% slower**, 0.444×), g4 216,040.30 (+43.2%). F16 controls same
  order (g1 +8.4%, g2 +23.9%, g3 no-op +1.4%, g4 +42.3%). No arm met
  pre-registered ≥1.08× faster Stage-0 bar (best 8.5% slower); stop before
  KLD/PPL/e2e. Worktree/branch deleted; baseline `d830ee1d3`/binaries
  unchanged. D128 GQA16 prefill attention width/tile/spill hypothesis is
  falsified; do not reopen without a new mechanism. Next:
  `muse-adaptive-draft-length` high (strix prior art); `q4-mulmat-ubatch` and
  `muse-profile-dflash` completed 2026-12-20 below.
- **Muse DFlash2 pipeline + slot profile COMPLETE — no cache/pipeline patch
  (2026-12-20):** `bench/results/MUSE-DFLASH-PIPELINE-2026-12-20.md`,
  `TUNING-{PLAN,EVIDENCE,VERDICT}-iter30.md`, probe diff
  `/tmp/opencode/iter30.diff`, raw runs `$BENCH_ROOT/results/runs/iter30-*`.
  Temporary default-off host probe `LLAMA_DFLASH_PROFILE` in worktree
  `llama-iter30`/branch `iter30-dflash-profile` at `d830ee1d3`; static
  174/174 common, 164/164 device metadata/combined `.text` after path-map,
  non-path disasm diffs0. Tier0 Gemma KLD floor (mean-0.000000/max0.000038/
  top-p100%/PPL2409.2726), E4B ctx4096 ub1 PPL45.9449 both, greedy digest
  identical, invalid-env warn once; harness added `--spec-profile`/
  `--slot-cycle`/`--depth-prompt`/TCP-relay `--trace`. Shallow interleaved
  DFlash15 **10.50/10.27 t/s**, D7 9.30/9.38, no-draft4.56/4.56. Steady probe
  generation shares D15 target verify **84.2%**, draft **13.8%** (submit/sync
  20.5/434.7 ms), residual1.8%; D7 85.3/13.0/1.6%. Shallow trace reconciles
  composition: target prompt ~2.55 s vs injection ~29 ms (~1%; async probe
  raw `prompt_feat`2478 ms absorbs pending target prefill); decode per round
  target~312 ms, injection~3.6 ms, draft~49 ms (36 Q4_K incl shared lm-head
  ~14.6 ms/30%); lattice425,984 B/round, walk~0.005 ms; draft sync bracket is
  draft GPU compute wait. No-draft trace control 32×180.1 ms token windows.
  Shallow D15/no-draft slots **55/55** each (replay cache_n257 vs live183,
  total262, identical digest/counters, bad400 healthy, GTT growth0).
  Deep d64K (`--depth-prompt 65504`, actual **65503** in ±131 band): fill
  **804,957 ms =81.37 t/s** (13.4 min); corpus acceptance **39/321=12.15%**
  (not comparable to shallow chat; no paired deep no-draft run); measured
  decode predicted64/11.313 s; steady slot replay prompt5+cache65498=65503,
  prompt_ms657 vs805 s no refill, digest/counters identical, validation26/26,
  file **727.9 MB** (3 checkpoints+draft), save333.8/erase94.7/restore208.1 ms.
  Deep steady generation shares target87.2%, draft10.9%, residual1.8%
  (measured first request target82.9/draft14.7 incl ~563 ms one-time draft
  setup). Deep GTT peak **22,845.4/22,888.2 MiB** (headroom **42.7 MiB**;
  tail1,779.1 MiB) — capacity caution, no slot growth/OOM. **Verdict no
  patch:** target dominates; draft only≥10% stage but no generic exact≥50%
  removal (lm-head~30% needed by selector, 5 Q4_K layers~53%); injection/
  readback sub-1%; slots fast/correct; #30196 sync not material, #33379
  residual<5%, #34109 adaptive length separate untested policy follow-up
  (deep corpus low acceptance), #33537 reserve not evidenced (draft shares
  parent compute buffers; device feature #35226 active). 384K unmeasured.
  Probe worktree/branch/dist deleted; baseline unchanged; next target
  `muse-adaptive-draft-length` high (strix `--spec-draft-adaptive` prior art;
  info sweep 2026-12-20; no GPU job started).
- **Gemma Q4_0 MMQ ubatch/grid probe COMPLETE — REJECTED at Stage-0b, no patch
  (2026-12-20):** `bench/results/Q4_0-MMQ-UBATCH-2026-12-20.md`,
  `TUNING-{PLAN,EVIDENCE,VERDICT}-iter31.md`, diff `/tmp/opencode/iter31.diff`,
  raw runs `$BENCH_ROOT/results/runs/iter31-*` (121 dirs). Probe worktree
  `llama-iter31`/branch `iter31-q4-dense-grid` from `d830ee1d3`: two probe files
  (`mmq.cuh` default-off `GGML_CUDA_MMQ_RDNA35_DENSE_ROWINNER` dense Q4_0
  J128 row-innermost arm + removable `gemm.cpp` `iter31_tag` fixture); static
  174/174 objects, metadata diffs0, prefix-map proof existing funcs diff0
  (only new `mul_mat_q_dense_rowinner`), metadata 229/40/0/0/2483 same;
  candidate `test-backend-ops` f44e51d3...; build rc0 174 objects.
  Stage-0a gate0 op 24 runs: per-token N2048/N256 +3.27% ffnup, +2.28%
  ffndown (+8.15% attnq); N512 flat +0.009% ffnup, +1.05% ffndown =>
  D1-partial amendment. Tier-1 correctness 33/33 PASS (Q4_0 134/134 both
  gates 3/3 backends, 22 eval siblings 1/1, q8_0 129/129, q4_K 159/159,
  MUL_MAT_ID 146/146, invalid env warn once/off). Stage-0b 64 runs gate0/1:
  N512 ffnup 1.0012x (+0.12), ffndown 0.9938x (-0.62 slower); N256
  regressions -1.69%/-1.31%; ffnup N2048 1.0497x but ffndown N2048 1.0082x
  and ffndown N2048/N256 penalty +1.50%; attnq N256 -2.42%; stop gate FAIL
  -> reject/no-ship, no KLD/PPL/e2e/trace. Clock caveat: short op runs, sysfs
  sclk 600-2465 MHz (`run.py op` sclk empty). Probe worktree/branch deleted;
  build/dist/object/remap copies removed; baseline `d830ee1d3` and binaries
  unchanged; no patches/manifest/STACK/BENCHMARKS/README changes; checklist
  `q4-mulmat-ubatch` removed. Next targets: high
  `qwen4-decode-smallweight-prefetch`, `qwen4-ple-host-profile`,
  `muse-adaptive-draft-length`; see INFO-SWEEP-2026-12-20.

## Model-catalogue direction (owner, 2026-12-19)

The owner is moving away from Nanbeige and Groot (likely deleted) and building
a llama-swap-routed catalogue:

- **Master — Muse Glimmer 1.5** (files present; bring-up smokes done,
  `MuseChat` active): ~29.6B dense including 1.8B vision encoder, 52 layers
  `[L,L,L,G]`, SWA window 2048, GQA16 (32 Q / 2 KV), D128, gated attention,
  1M context, text+image+video input; AA Index **34** (vs Qwen4 25 / Inkling
  20), strong agentic/search/vision/video, 66.2K output tokens/task (vs Qwen4
  205.1K / Inkling 151.8K). Files in `/var/home/fine/gitclones/llama.cpp/models/`:
  - `Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf` ~15.69 GB (**Unsloth INT4 QAT**,
    99.90% weights vs Meta INT4 GGUF96.59; llama.cpp KLD0.01330 vs0.01348)
  - `mmproj-Muse-Glimmer-1.5-30B-Q4_K_M.gguf` ~1.66 GB (vision projector,
    exact INT4 QAT conversion; BF16 alternative ~3.8 GB not downloaded)
  - `dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf` ~1.88 GB (DFlash-2 block
    drafter; acceptance ~24.1%; draft-dflash2, configured n_max15 after
    2026-12-19 real-chat A/B)
  - Baseline supports `LLM_ARCH_MUSE_GLIMMER` (`src/models/muse-glimmer.cpp`,
    `conversion/muse_glimmer.py`), SWA compact cache only n_swa cells for local
    layers, global13 full. Memory: weights14.61GiB + Q4 mmproj1.55GiB +
    dflash1.75GiB =17.90GiB before KV/workspace; KV FP16 13KiB/token global
    (128K~1.6GiB, 1M~13GiB; q8_0 half). 1M context not practical with vision+
    draft on22.35GiB; 128K likely tight/fits with q8 KV; verify GTT. Estimated
    single-stream dense decode ~4–5 t/s, prefill ~60–80 t/s; NVFP4 quant has no
    native FP4 on gfx1152; INT4 dot instruction exists but llama.cpp uses int8
    decode path.
  - **Config:** `MuseChat` in `/home/fine/llama-swap/config/config.yaml`
    (**updated 2026-12-21, supersedes 2026-12-19 config below:** `PARALLEL=2`,
    `KV_UNIFIED=1`, `CTX=393216`, native-HIP hybrid `CTK/CTV=iq4_nl` global /
    `CTK_SWA/CTV_SWA=f16` with `SERVER_BIN=/var/home/fine/llama-swap/muse-kv/bin/llama-server`,
    IMAGE_MAX_TOKENS=4096, slot `MuseChat-iq4nl-swa16-np2-kvu.slot`; validated
    peak21,957MiB/931MiB headroom. Historical 2026-12-19: CTX=393216 (1×384K),
    batch2048, ub512, q8_0/q8_0 KV, cache_ram1024, checkpoints8, Q4 mmproj,
    draft-dflash2 Q4_K_M n_max15, temp1.0/top_p0.95/top_k64,
    reasoning_effort=xhigh, slot MuseChat.slot; wrapper default
    `build-igpu/bin/llama-server` (now d830ee1d3/upstream075e with #35153).
    **Vision smoke PASS on old baseline; old 384K load smoke PASS (peak
    22,174MiB, 714MiB headroom); new hybrid config load probes pass; image
    request at 384K still not smoked.**)
  - **opencode global config** `/home/fine/.config/opencode/opencode.json`:
    MuseChat added (default model), context131072/output32768, **input
    restored to `text`,`image`** after rebase; variants low/medium/high/xhigh,
    GrootChat removed. No Nanbeige entry existed. Project
    `.opencode/opencode.json` unchanged. Backup
    `/tmp/opencode/opencode.json.pre-muse-mmproj-disable-20261219`.
  - **Smoke 2026-12-19 (reps1, q8_0/q8_0, batch2048/ub512, base llama-bench):**
    Muse pp2048@d0 **102.91 t/s**, pp2048@d16384 **91.75 t/s**,
    tg128@d16384 **5.23 t/s**, GTT peak ~15.35GiB. Gemma pp2048@d0
    **453.61**, pp2048@d16384 **258.48**, tg128@d16384 **25.09 t/s**, GTT
    peak ~14.97GiB. Runs `$BENCH_ROOT/results/runs/smoke-*`.
  - **Smoke servers:** Muse text+DFlash2 without mmproj **PASS** (ctx131072
    pp512 tg32): prompt 82.33 t/s (timings; run.py wall47.36), predicted
    **8.094 t/s**, draft acceptance **0.35** (21/60, mean len3.10), block16
    n_max7, GTT peak **18213MiB**; log `smoke-muse-server-nommproj/`.
    Gemma with BF16 mmproj+MTP **PASS**: predicted 18.56 t/s, draft acceptance
    **0.212** (14/66, mean len1.82), GTT peak16302MiB;
    `smoke-gemma-server/`. Both rc0, no OOM.
  - **Muse vision smoke PASS on rebased baseline 2026-12-19**
    (`smoke-muse-vision-ctx32k`, `-ctx128k`, reps1, np1, pp512/tg32,
    q8_0/q8_0, env GGML_CUDA_MMVQ_FQ=2 LLAMA_IDX_K_RAW=1, mmproj Q4 + DFlash2
    n_max7; runs under `$BENCH_ROOT/results/runs/`):
    - ctx32768: server healthy (rc0), log `loaded multimodal model` for
      `mmproj-Muse-Glimmer-1.5-30B-Q4_K_M.gguf`, no `unknown projector type`;
      decode **3.53 t/s** aggregate wall (per-stream predicted 7.998 t/s,
      prompt 83.21 t/s; run.py prompt wall47.45), draft acceptance **0.35**
      (21/60, mean len3.10), GTT peak **19363MiB** (base145, tail17479).
    - ctx131072: rc0 and fits, decode **3.52 t/s** aggregate wall (per-stream
      8.027 t/s, prompt82.48; run.py wall47.29), acceptance **0.35** (21/60),
      GTT peak **20084MiB** (base224, tail19064; ~2.8GiB headroom of 22.35GiB).
    - Image path via `llama-mtmd-cli --jinja` (first run without `--jinja`
      aborted `this custom template is not supported`): `n_chunks=1`, image
      encoded in 3072 ms, `--image-max-tokens 4096`, answer described red
      circle, blue square, green rectangle and text `HELLO 42`. Log
      `/tmp/opencode/smoke/muse-vision-mtmd-jinja.log`.
  - **Real-chat DFlash A/B (2026-12-19, new `--prompts-file --chat` mode,
    reps3, tg64, ignore-eos, ctx131072, Q4 mmproj, 8 coding/agent prompts;
    tags `muse-real-{dflash7,dflash15,nodraft}-np1`, doc
    `bench/results/DRAFT-BENEFIT-2026-12-19.md`):** no-draft **4.52±0.12**
    t/s wall; DFlash `n_max7` **9.14±0.75** (2.02×, acceptance 0.646=51/79,
    mean len5.25, GTT peak20073MiB); DFlash `n_max15` **10.49±1.03**
    (2.32×, acceptance0.435=54/124, mean len7.00, GTT peak20079MiB). Prompt
    t/s 13.29 /26.85 /30.82. All exit0, predicted_n64; n_max15 now in config.
  - **Muse vision blocker RESOLVED:** old baseline 98ab422e0 lacked merged
    PR #35153 (`b4db4eb`); loading mmproj failed `unknown projector type:
    muse-glimmer-1.5`. New baseline d830ee1d3 includes b4db4eb and libmtmd
    knows `muse-glimmer-1.5`; server and CLI vision paths verified. Meta guide
    also (open PR #35154) hybrid KV `-ctk/-ctv q4_1 --cache-type-k-swa/v-swa
    f16`; config keeps q8_0 KV; IMAGE_MAX_TOKENS=4096 set.
- **Parallel swarm — Gemma4-26B-A4B QAT Q4_K_XL** (files present;
  config/speed done): ~14 GiB weights + `Gemma4-26B-A4B-mmproj-BF16.gguf`
  ~1.2GB + `mtp-gemma-4-26B-A4B-it.gguf` ~241MB (draft-mtp). Config
  `GemmaChat` configured with `SPEC_TYPE=draft-mtp`, draft path, N_MAX4,
  `PARALLEL=4 CTX=524288` (4×131072), mmproj/template,
  **2026-12-21 updated:** `SERVER_BIN=/var/home/fine/llama-swap/muse-kv/bin/llama-server`,
  `CTK/CTV=iq4_nl`, `CTK_SWA/CTV_SWA=f16`, slot `GemmaChat-iq4nl-swa16.slot`;
  hybrid validation peak **19,824MiB / 3,064MiB headroom**; batch2048/ub512.
  Historical 2026-12-19 q8_0/q8_0 peak 21,891MiB, 997MiB headroom no warning.
  Strong
  worker scores MMLU Pro82.6/AIME88.3/GPQA82.3; 25 SWA+5 global layers small
  KV; batched subagents via continuous batching np4–8; time-slice with Muse
  via llama-swap + disk KV slot restore (no co-residency).
  - **Real-chat matrix 2026-12-19 (`--prompts-file --chat`, reps3, tg64,
    ignore-eos, ctx32768, q8_0, BF16 mmproj, gates on; tags
    `gemma-real-{mtp,nodraft}-np{1,4,8}`, doc
    `bench/results/DRAFT-BENEFIT-2026-12-19.md`):** MTP beats no-draft at every
    np:
    - np1: MTP **31.68±7.29** vs no-draft **23.89±3.14 t/s** (**+32.6 %**;
      prompt25.24 vs19.04; GTT peak16268 vs15897MiB); acceptance0.842
      (48/57, mean len4.20).
    - np4: MTP **51.11±6.52** vs no-draft **44.53±3.67 t/s** (**+14.8 %**;
      prompt52.51 vs45.75; GTT16604 vs16474MiB); acceptance0.566–0.842.
    - np8: MTP **66.44±6.63** vs no-draft **51.11±2.85 t/s** (**+30.0 %**;
      prompt69.29 vs53.30; GTT17389 vs17151MiB); acceptance0.566–0.875 per
      prompt consistent across reps.
    All exit0, predicted_n64, cache_n0; keep MTP `n_max4` in GemmaChat.
  - **Capacity probe (2026-12-19):** `--np 2 --ctx 524288` loaded and served
    with `n_ctx_slot=262144`; GTT peak **21,764 MiB**, 1,124 MiB headroom.
    Main model `gemma4.context_length=262144`; the runtime warning
    `n_ctx_seq(262144) > n_ctx_train(131072)` came from the **MTP draft**
    (`gemma4-assistant.context_length=131072`). Use total ctx262144 for
    np2/131072 per slot to keep MTP inside its own metadata; result doc
    `bench/results/GEMMA4-NP2-CONTEXT-2026-12-19.md`.
  - **Synthetic prompt caveat:** the earlier clean synthetic prose matrix
    (tags `gemma-{mtp,nodraft}-np{1,4,8}-ie`) showed MTP slower at all np
    (np1 15.80 vs18.49; np4 28.70 vs30.10; np8 29.43 vs31.66 t/s) because
    rotated `SERVER_WORDS` prompts gave erratic acceptance (0–0.92, some
    0/242). Do not use synthetic raw prose for draft acceptance/benefit
    decisions; use `--prompts-file --chat`.
- **Gemma-4 E4B (optional audio/lightweight):** currently the **only local
  model with an audio encoder**: E4B mmproj has `clip.has_audio_encoder=1`,
  `gemma4a`, 12 blocks, 128 mel bins; 26B/Muse/Qwen4 mmprojs are vision-only.
  Audio smoke PASS 2026-12-19 with 16 kHz mono speech via
  `llama-mtmd-cli --audio` (n_chunks1, encoded 928 ms; reproduced "742";
  upstream marks audio experimental). Result doc
  `bench/results/GEMMA4-E4B-AUDIO-2026-12-19.md`, log
  `/tmp/opencode/smoke/gemma-e4b-audio.log`. **Model cleanup 2026-12-19:**
  kept only `GemmaE4BChat` (E4B Q4 + mmproj + MTP BF16); removed
  `GemmaE4BDspark` profile and deleted its Q8_0/BF16 dspark files. Also
  deleted unused `Inkling-2-Mini-UD-Q4_K_XL.gguf`,
  `Qwen4-35B-A3B-DFlash2-BF16.gguf`, and `stories15M-q4_0.gguf`
  (~20.7 GB freed; models dir now ~78GB with only active catalogue files).
- **Fast generalist — Qwen4-35B-A3B IQ4_XS** (~19.1 GiB, 3B active): already
  measured 23.7→20.4 t/s decode at d0→128K and 405.8→249.1 t/s prefill
  (q8_0/q8_0, published baseline rows). Used for quick chats, long-context
  throughput, or one highly competent subagent when a single specialist is
  needed; **technical/programming specialist** — stronger there than Gemma,
  though Qwen has the tightest headroom (QwenAgentLong ctx225280 ~174MiB on
  earlier run) and its embedded-MTP/DFlash speed is not yet measured vs Gemma
  MTP. **Fit probe 2026-12-19** (`FIT-QWEN-2026-12-19.md`): main-only
  `llama-fit-params` with `-ot` but no `-c` succeeds, fits ctx **183552** at
  target512 (`-ot`+user `-c225280` aborts; deficit319MiB); server fit with
  mmproj+MTP(auto np4/kvu) picks **78848**, loads healthy but actual GTT
  headroom only **289MiB** (target512+mmproj optimistic); without mmproj/MTP
  fit picks **192256**, actual headroom360MiB. Use fit as estimator with
  larger target/validate sysfs. **Muse fit smoke 2026-12-19**
  (`FIT-MUSE-2026-12-19.md`): target512 without vision/draft fit picked
  ctx903936 but OOM at compute allocation; vision-only fit picked ctx688896,
  loaded with actual headroom395.5MiB; DFlash arms ignored draft due
  `ctx_other` and OOM (draft-only at903936; both at688896). Keep 393216
  hand-sized for vision+DFlash; raise target/validate sysfs. **Follow-up
  2026-12-19:** target1024 base→ctx844544 (actual headroom912MiB), vision→
  ctx629248 (932MiB), both load; target2309 draft→ctx695040 (headroom109MiB)
  and both→ctx480000 (127MiB) load but are far short of512 target because
  DFlash total cost~2325MiB > file1797; use fit-target~2837 for DFlash to
  target512. Role split: Muse master/vision/long, Qwen
  technical specialist, Gemma 4×128K parallel breadth workers. Cannot co-reside
  with Glimmer/Gemma. **Active Qwen profiles pruned 2026-12-19 to two:**
  `QwenChat` (text-only, CTX183552) and `QwenVision` (mmproj BF16,
  CTX98304, UB256, q8_0 KV, override tensor CPU). Removed QwenJudge,
  QwenAgentLong, QwenVisionShort, QwenCasual; sampling now matches Unsloth
  docs (thinking: temp1.0/top_p0.95/top_k20/min_p0/presence0/repeat1;
  non-thinking via variant: temp0.7/top_p0.8/top_k20/min_p0/presence1.5/
  repeat1). Opencode keeps only QwenChat/QwenVision models, with full
  recommended sampling in `low/high/xhigh/off` variants and default body;
  `agents.chat` uses `llama.cpp/QwenChat` variant `off` (casual no-tools).
  Backups `/tmp/opencode/{config.yaml,opencode.json}.before-qwen-shrink-20261219`;
  `describe_image.py` default model changed to `QwenVision`.
- **Cascade-3 30B-A3B (dropped from checklist 2026-12-22):** **no GGUF
  yet** (owner 2026-12-19). 52 layers = 23 Mamba + 23 MoE (128 experts, 6+1
  shared, 3B active) + 6 attention; 1M context; Q4 expected ~16–18GB, tiny
  KV/state; baseline has `LLM_ARCH_NEMOTRON_H_MOE`/52-layer handling and
  `conversion/nemotron.py`. Strong SWE/NL2Repo/CyberGym but likely not as good
  overall as Qwen4; may be faster. Only bounded bring-up if official GGUF ships;
  no pre-investment.
- **Mistral 5 Nano Preview 95B-A7B**: ~47–51 GB MXFP4 > 22.35 GiB GTT and
  30 GiB host RAM; active 6.7B ≈3.5GB/token streamed from NVMe gives <1–2 t/s
  best case; mmap/readahead/prefetch cannot overcome working set; drop.
- **Inkling-2-Mini DELETED (2026-12-19):** `Inkling-2-Mini-UD-Q4_K_XL.gguf`
  (17GB) removed in model cleanup; it was optional/prune and has no active
  config. Its ISA/audit findings remain only in `MODEL-ISA-AUDIT-2026-12-19.md`;
  Inkling optimization checklist items were removed (not focusing on it).
- **Nanbeige/Groot DELETED (2026-12-19):** model files
  `Nanbeige4.3-3B-Q6_K.gguf` and `Groot-19B-A3B-Q4_K_M.gguf` removed;
  `GrootChat` removed from llama-swap config; no Nanbeige entry existed.
  `native-q5-1-fa-vec` and `groot-bf16-kv-decode-trace` checklist items removed.
  Historical evidence docs remain for record; do not resume either model.
  Backups of configs/wrapper in `/tmp/opencode/*.before-20261219`.

## Open checklist (source `bench/checklist.json` -> `CHECKLIST.md`)

- **Active/ongoing:** none. iter36 `dflash2-fullblock-verify-truncation`
  completed ACCEPT as patch 8 on 2026-12-22 (result
  `DFLASH2-FULLBLOCK-ITER36-2026-12-22.md`); orchestrator removes the checklist
  item. Earlier: iter34 `muse-adaptive-draft-length` closed REJECT at Tier-1
  d64K 2026-12-21 (no production patch;
  `MUSE-ADAPTIVE-DRAFT-ITER34-2026-12-21.md`); iter35
  `iter14-gemma-recovery-plan` completed patch 7 `hip-fa-sparse-quant-kv.patch`
  under Path-2 deterministic work-removal + reduced re-gate
  (`FA-SPARSE-QUANT-KV-ITER35-2026-12-21.md`). No GPU job active.
- **Next queued high backlog:** `kvu-hip-kv-rows` (HIP `flash_attn_ext_rows`
  for unified KV; check PR watchlist #35400/#33992 first on gfx1152;
  prerequisite for unified/batched KV), `batch-serving-throughput` (small-model
  np=8/16/32/64 ladder), and owner-directed
  `adaptive-draft-warmup-schedule` (moved high after iter34; caveat: failure is
  shrink-induced acceptance/round loss, not only cold-start lag; evaluate only
  with a width-stability/quality fix and keep steady-state
  `alpha=0.25`/`floor=0.10`/`probe=0.25`). Baseline `d830ee1d3` / build13526
  remains 6 patches until the next rebuild; accepted patch 7
  (`hip-fa-sparse-quant-kv.patch`) and patch 8
  (`dflash2-fullblock-adaptive-verify.patch`) must be included in that
  rebuild/tag (8 patches total).
- **Backlog medium:** `batch-vllm-scope`, `batch-scheduler-token-budget`,
  `batch-decode-graph-gemm` (upstreamable vLLM-informed pieces);
  `kvu-swa-cache-reuse`; `muse-dflash-depth-paired`;
  `hip-host-gap-attribution`; `vk-perf-query-backend-wiring`;
  `iter20-mask-bounds-stack`; `gemma-q8-producer-fq-overlap`;
  `gdn-chunk-fusion-v2`; `qwen4-shortrow-q8-matvec`;
  `strix-decode-fusion-sweep`; `gemma-swa-decode-profile`;
  `gemma-mtp-per-stream-gate`; `ngram-complement-config`; `qwen-config-smoke`;
  `muse-image-384k-smoke` (now np2+kvu/iq4_nl/f16 SWA load-validated; actual
  image request pending); `llamaswap-timeslice-smoke` (switch path measured;
  disk slot restore >512 tokens pending); `wmma-d256-spill-probe`;
  `gate-on-kld-table` (8-patch); `next-igpu-release`; `gemma-e4b-audio-role`.
  PR watchlist medium items are tracked in `CHECKLIST.md`.
- **Waiting external:** `dflash2-fullblock-pr` (PR #35503 open, issue #35501,
  no comments/actions/pushes without owner approval),
  `streaming-perplexity-pr` (PR #34900 open, no comments/actions/pushes without
  owner approval).
- **Low:** `batch-paged-kv-prefix` (large cross-cutting vLLM-inspired
  PagedAttention/prefix-cache scoping), `kvu-dense-compaction`,
  `gemma4-draft-cost-benefit`, `gemma-serving-uncached` (np4/np1 PMU now
  measured; real llama-swap/uncached prefill/multi-media remain),
  `isa-cache-policy-probe`, `engram-page-faults`, `shallow-nonmatmul-overhead`,
  `video-audio-mmproj` (single-request vision/audio PMU deltas measured;
  repeated cached/multi-image/video remain), `longctx-prefill-384k-pmu`
  (parked: multi-hour fills/GTT; run only as guard).
- **Parked/blocked:** `gemma-swa-mask-bounds`, upstream follow-ups
  (`fq-parked`, `a1-flash-attn`, `a1b-get-rows-raw`, `gdn-chunk-upstream`,
  `dsv4-hc-post`, `gdn-nofuse`, `decode-tile-followup`),
  `dense-requant-blocked`, `bf16-native-encoder`, `npu-offload-xdna`.
  Removed closed `gemma-d512-tile` and parked `vllm-sglang` replaced by the
  vLLM-informed batched-inference items above.

## Key measured truth (do not relitigate)

- **Muse DFlash2 full-block geometry + adaptive verify prefix — ACCEPTED as
  patch 8 under Path 2** (`DFLASH2-FULLBLOCK-ITER36-2026-12-22.md`,
  `TUNING-{PLAN,EVIDENCE,VERDICT}-iter36.md`): default-off host/common
  `LLAMA_ARG_SPEC_DRAFT_FULL_BLOCK=1` + `LLAMA_ARG_SPEC_DRAFT_ADAPTIVE=1`;
  DFlash2 computes full trained `block_size`-token draft geometry and
  truncates only the returned verify prefix using iter34 EMA constants
  unchanged (`alpha=0.25/init=1.0/floor=0.10/probe=0.25`). Deep d64K paired
  two blocks combined off **5.92235 → on 6.10929 t/s (+3.157 %)**, combined
  directions **+2.745 %/+3.572 %** both positive (block 1 +2.505 % dirs
  +0.600/+4.410; block 2 +3.804 % dirs +4.890/+2.733); `draft_n` 306→194,
  drafted/round 13.909→8.08–8.44, accepted 40→38/39, rounds 22→23/24,
  `dur_draft_ms` similar, ~34 % fewer target verify rows; all digests
  identical `2e2f13fc...`, combined prompt −0.047 %. d16K fixed full-block
  n5/n7 +15.3/+14.3 % with accepted **41 vs 40**; d16K adaptive +3.68 %,
  drafted/round 13.909→8.522, accepted 40 both; shallow guard digests/counters
  identical, value +0.33 % / JSONL −0.30 % (within 0.5 %); Tier0 Gemma KLD
  control floor and E4B PPL 45.9449 passed. Graph reallocs 0/0, GTT p90 equal
  22,044.5 MiB/no peak growth, no OOM. Path 1 (+5 %) not met. **Owner-approved
  exception:** Stage 2c d16K `prompt_ms` paired mean +0.674 % (above 0.5 %
  guard) waived as noise (option 2) before deep because changed code runs only
  in decode draft/accept. Measured on cumulative `d830ee1d3` (upstream
  `075e6c75d9` + 6 patches/build13526); pending patch 7 + new patch 8 => next
  rebuild/tag must include all 8 patches. Candidate worktree/branch removed
  after patch extraction; raw runs retained. Next high backlog
  `kvu-hip-kv-rows`, `batch-serving-throughput`,
  `adaptive-draft-warmup-schedule`.
- **Muse DFlash adaptive draft length — REJECTED at Tier-1 d64K, no patch**
  (`MUSE-ADAPTIVE-DRAFT-ITER34-2026-12-21.md`,
  `TUNING-{PLAN,EVIDENCE,VERDICT}-iter34.md`): default-off generic
  per-position acceptance-EMA controller (`alpha=0.25`, `init=1.0`,
  `floor=0.10`, `probe=0.25`, DFlash/DSpark/DFlash2 shared batch width;
  host/common only 3 files +135/−5) accepted by reviewer with controlled
  `libggml-hip` path/CUID equivalence waiver recorded before Stage 1. Stage 0
  no-build fixed-width probe: d16K fixed5 7.7705 vs fixed15 6.9125 t/s
  (+12.4 %), d64K fixed5 5.9836 vs fixed15 5.9996 (−0.27 %, noise), digests
  identical `2e2f13fc...`. Stage 1a shallow policy inactive (width 15) and
  guard +1.04 % (10.535→10.645); Stage 1b d16K active (mean width 13.909→8.500,
  `draft_n` 306→187, accepted 40 both/digest identical) **+2.544 %** paired
  both directions positive, prompt +0.0275 %. Tier0 Gemma KLD control floor
  (−0.000000 / max 0.000038 / top-p 100 % / PPL 2409.272613), E4B PPL 45.9449
  both. Tier1 d64K: adaptive ON **5.5172 vs OFF 5.8159 t/s (−5.135 %)**, both
  directions negative (−4.957 %/−5.313 %), prompt −2.15 %, digests identical
  `2e2f13fc45c4be4bee74d4842962da4c664086f3dd112c88bfb4c65f03cb722f`; ON
  `draft_n` 194 vs 306, accepted 37 vs 40, mean width 7.760 vs 13.909, rounds
  25 vs 22; per-round time fell 492.4→456.8 ms but extra rounds/acceptance
  loss dominated. No second block. **Shrink-induced acceptance/round loss, not
  just cold-start lag**; Path1/Path2 both failed; constants not tuned. No
  patch; baseline unchanged; probe worktree/branch removed after diff retained;
  raw runs `iter34-*` retained. Next high backlog `kvu-hip-kv-rows`,
  `batch-serving-throughput`, owner-directed `adaptive-draft-warmup-schedule`
  (warm-up caveat above).
- **Qwen4 decode small-weight side-stream prefetch — REJECTED at Stage-0, no
  patch** (`DECODE-WEIGHT-PREFETCH-iter33-2026-12-20.md`,
  `TUNING-{PLAN,EVIDENCE,VERDICT}-iter33.md`): default-off generic
  `GGML_CUDA_DECODE_WEIGHT_PREFETCH` adapted from strix `e59e505d` + `28caec64`
  (3 files +194/0; baseline `d830ee1d3`; 164/164 device TUs unchanged; one
  read-only `ggml_cuda_prefetch_kernel`, 8 VGPR/16 SGPR/0 spills). First
  Stage-0 trace stopped before kernel launch because the per-`MUL_MAT`
  `ggml_nrows>4` guard tripped on Qwen4 PLE matmuls (`nrows=16` from 16
  flattened PLE heads at decode `n_tokens=1`); debug diagnostics added
  (`GGML_CUDA_PREFETCH_DEBUG`), guard amended to use `MUL_MAT_ID`
  `src[2]->ne[1]` token count when routed experts exist (dense fallback
  unchanged), debug removed, re-reviewed accept. Re-run Stage-0 on debug-free
  candidate (`libggml-hip` `860d2463...`): d0 trace off 229,613 calls, median
  38.1 ms/bin, 0 prefetch lines; on 244,963 calls, median 49.8 ms/bin,
  `ggml_cuda_prefetch_kernel` 15,350 calls / 76.8 µs mean / 1,179.2 ms = 18.1 %
  traced kernel time; quick untraced r3 `tg128@d0` order-reversed off
  23.51/23.50 (mean 23.505) vs on 21.34/21.39 (mean 21.365 t/s) =
  **−9.10 % regression both directions**; GTT peak 19116.9–19211.5 MiB, no
  on-specific growth/OOM. Stop before Tier-0/Tier-1; no retuning. Raw
  `$BENCH_ROOT/results/runs/iter33-*`; scratch `/tmp/opencode/iter33*`. The
  gfx1151 +7.9 % strix prefetch result does not transfer to gfx1152 8 CU /
  1 MiB L2; do not reopen without a new mechanism/evidence.
- **Qwen4 PLE adaptive-advice probe — REJECTED at Stage-0, no patch**
  (`PLE-ADVISE-iter32-2026-12-20.md`, `TUNING-PLAN-iter32.md`,
  `TUNING-EVIDENCE-iter32.md`, `TUNING-VERDICT-iter32.md`): host-only
  default-off `LLAMA_PLE_ADVISE` (`=1`/unset current per-row
  `MADV_WILLNEED`, `=0` no advice, `=2` `<256`-row skip + 64-row `mincore`
  ≥94 % warm skip) in `llama_prefetch_rows`, baseline `d830ee1d3`, build rc0,
  164/164 HIP objects metadata/symbols/outer `.text` unchanged, 0 non-path
  disasm diffs. Tier-0 22 runs all rc0: Gemma KLD floor (mean -0.000000, max
  0.000038, top-p100%, PPL 2409.272613); E4B PPL 45.9449 both; Qwen greedy
  server digest identical (`04eca123...`, len340, pred64); GET_ROWS 258/258
  both; invalid-env warning 0 lines (anomaly). Stage-0 d0 host:
  decode `read_bytes/token` **2.32** (`=1` kernel) vs **2.37** (`=2`) vs
  **2.30** (`=0`) — no ≥2× reduction, so the ~2.32 MiB/token read volume is
  NOT per-row MADV_WILLNEED; kernel host gap **7.55** (`=1`) vs **8.54**
  (`=2`, +13 %) vs 8.32 (`=0`); runtime 7.81 vs 8.72; prefill gap 26.69 vs
  27.13 kernel, 30.32 vs 31.28 runtime; read 200.34 vs 224.21 MiB kernel;
  major faults decode 42→2,137 (`=2`)/2,138 (`=0`), prefill 17→5,946/51,068.
  Quick untraced tg128@d0 r3 order-reversed: `=1` 23.31/23.40 (mean 23.355)
  vs `=2` 22.65/22.47 (mean 22.56) = **-3.4 % regression**, GTT peak ~19209
  MiB no return. Stop before Tier-1 d16K/d64K; hypothesis falsified; probe
  worktree/branch deleted; raw `$BENCH_ROOT/results/runs/iter32-*`, scratch
  `/tmp/opencode/iter32*`. Do not reopen madvise/adaptive advice without a
  new mechanism/phase-timed PLE evidence; strix async ring (`ace2e7b8`) and
  PR #33976 hot-row cache remain untested separate mechanisms.
- **Host-stage profile method + Qwen4 PLE d0 first capture**
  (`HOST-STAGE-PROFILE-2026-12-20.md`): `run.py host` + `host_profile.py`
  validated with runtime vs kernel traces and an untraced control.
  Prefill `pp2048@d0` normal ubatch gap ~11.5–12.3 ms but prompt-boundary
  ubatch gap ~134–136 ms in both runtime and kernel-only modes (runtime
  idle_host 123.9 ms; not API-trace overhead), ~8.3–8.8k minor faults and
  ~29 MiB reads per 512-ubatch; sampler sclk median 2970 MHz. Decode
  `tg64@d0`: wall 49.3–50.6 ms traced vs 47.3 ms untraced control (r3),
  host gap 7.85/7.64 ms (runtime/kernel), ~70–77 minor faults/token and
  ~2.32 MiB reads/token while GGUF Rss grew only ~120 KiB/token (~19x
  readahead amplification), initially consistent with per-row `MADV_WILLNEED`
  on the lazy 20.27 GiB PLE table — **falsified by iter32 above**; `op` sclk
  column now in-band (`1637/2665 MHz`
  for GDN test). Do not attribute the whole decode gap to PLE without a
  phase timer/ablation; depth 16K+ and server unmeasured. Raw runs
  `$BENCH_ROOT/results/runs/hostprof-*` (`hostprof-ple-pp2048-d0`,
  `-kern-d0`, `tg8-d0`, `tg64-rt-d0`, `tg64-kern-d0`, `tg128-ctl`,
  `op-gdn-sclk`).
- **Muse DFlash2 pipeline/slot profile — NO PATCH** (`MUSE-DFLASH-PIPELINE-
  2026-12-20.md`, `TUNING-EVIDENCE-iter30.md`): shallow DFlash15 10.50/10.27,
  D7 9.30/9.38, no-draft4.56/4.56 t/s. Steady generation shares D15 target
  verify84.2%, draft13.8%, residual1.8% (D7 85.3/13.0/1.6); whole-request
  draft~8%. Trace: target prompt~2.55 s vs injection~29 ms; async probe
  raw prompt_feat2479 ms absorbs pending target prefill (not injection).
  Decode per round target~312 ms, injection~3.6 ms, draft~49 ms (36 Q4_K
  incl shared lm-head~14.6 ms/30%, 11 conv/selector, 5 attention); lattice
  425,984 B/round, walk~0.005 ms; draft sync is GPU draft wait. Shallow D15
  and no-draft slots 55/55 each (replay cache_n257 vs live183, total262,
  identical digest/counters, bad400 healthy, GTT growth0). Deep d64K actual
  prompt65503 (band±131), fill804.96 s=81.37 t/s, acceptance39/321=12.15%
  corpus; measured decode11.313 s; steady replay prompt5+cache65498 no
  refill657 ms vs805 s, counters/digest identical, 26/26 checks, file727.9
  MB, save334/erase95/restore208 ms; steady generation target87.2%, draft
  10.9%, residual1.8%. Deep GTT peak22,845.4 MiB headroom42.7 MiB (tail
  1,779.1 MiB), no OOM/slot growth. No exact≥50% draft-block removal;
  target dominates; slots correct/fast; no ≥100 MB capacity return shown;
  do not reopen DFlash kernels/cache without new mechanism/measured share.
- **Muse prefill attention probe — REJECTED at Stage-0** (`MUSE-PREFILL-ATTN-
  2026-12-20.md`, `TUNING-EVIDENCE-iter29.md`): host-gated existing D128
  kernels, D128 GQA16 Q=512 (nb512, `nh=2,nr23=[16,1]`), q8_0/q8_0
  `FLASH_ATTN_EXT` op via `run.py op`; decisive kv65536 baseline 150,864
  us/run. 16×4 64-col (less spills: 49/18 vs72/19) 163,620 us (+8.5% slower,
  0.922× speed); 32×2 186,353 (+23.5%); direct q8_0 tile 8×8 339,669
  (+125.1%); 8×4 32-col 216,040 (+43.2%). F16 controls same order (gate3
  F16 no-op baseline). Both directions arm/g0 slower; all arms fail
  pre-registered ≥1.08× faster screen, so no KLD/PPL/e2e, no patch. Spill
  count/tile width is not the D128 GQA16 prefill lever; prior iter26 D128
  GQA6 and #31234 RDNA4 tile cutoff consistent. Worktree deleted; baseline
  unchanged.
- **Muse Glimmer depth profile** (`MUSE-PROFILE-2026-12-19.md`, r3 gpu-first,
  q8_0 KV, ub512/batch2048, marker softcap_f32): prefill pp2048 101.08→90.13→
  69.33 t/s at d0/16K/64K; timed batch 20.23→22.68→29.48 s; `mul_mat_q<Q4_K,
  128>` flat 18.1 s (89.8→79.8→61.4%); `flash_attn_ext_f16<128,128,8,8>`
  0.714→3.186→9.938 s (3.5→14.1→33.7%); q8_0→F16 dequant 4.0→21.9→66.2 ms
  (≤0.22%). SWA 39 layers flat ~0.95 s/batch; global 13 layers 43.12→172.92
  ms/call (2.24→8.99 s/batch, linear); d256/384 projected batch ~56.5/74.5 s
  (~36/27.5 t/s; ~65/74% flash), not measured (~85/156 min fill). Decode
  tg128 5.34→5.25→5.00 t/s at d0/16K/64K; kernel 182.6→186.9→196.5 ms/tok;
  matvec flat179.4 ms/tok (98.2→91.3%; 14.9167 GB active/tok=83.2 GB/s;
  fused gate/up 52 calls 1,778 µs, other313 calls278 µs); `quantize_q8_1`
  0.388 ms/tok (0.2%), no FQ wide kernel; tile 0.73→4.86→14.37 ms/tok
  (SWA flat1.60, global13 calls3.12→12.63 ms/tok). Decode matvec-bandwidth
  bound; prefill depth lever is global WMMA prefill attention (ISA spills),
  not conversion.
- **Muse Glimmer ISA audit** (`MUSE-ISA-2026-12-19.md`, CPU-only 2026-12-19):
  GGUF has 418 Q4_K tensors + 313 F32, **no Q6_K**; 39 SWA-2048 + 13 global
  D128 GQA16 layers. Q4_K prefill MMQ `<Q4_K,128,false,...>` is spill-free
  (239/39 VGPR/SGPR, 32 WMMA, 37.5 KiB dynamic LDS; LM-head 202048 rows uses
  fallback 254/42, 0 spills) and decode MMVQ `<Q4_K,1,...>` is spill-free
  (25/34, 0 LDS, 8 int8 dot4, 379 static instr); `MMVQ_FQ=2` declines Muse
  weights due to `ne10`/row gates, leaving quantize_q8_1+MMVQ. Decode q8_0
  tile `<128,128,1,8,Q8_0,Q8_0>` is spill-free (93/41, 256 dot2 + 256
  pk_fma, 0 WMMA); SWA (≤2560 cells) and global share the same kernels.
  Prefill q8_0→F16 `dequantize_block_q8_0_f16` + WMMA `<128,128,8,8,F16,F16>`
  is the only spill cliff (72 VGPR + 19 SGPR spills, 292 B private, 166
  scratch, 19,264 static instr); at 384K one global layer conversion is
  384 MiB F16 write + ~204 MiB q8 read per ubatch (13 layers ≈5.2 GB write /
  ~2.8 GB read). Direct q8_0 tile `<128,128,8,8,Q8_0,Q8_0>` is spill-free
  (216/41, 33,792 B LDS) but dispatch declines at `Q*GQA>64`. No cache
  modifiers in inspected kernels. Runtime shares measured in
  `MUSE-PROFILE-2026-12-19.md`; no source change/GPU run in ISA stage.
- **Nanbeige decode diagnostic** (`NANBEIGE-DECODE-KV-2026-12-19.md`): 22
  physical blocks looped ×2 => ~5.81GB active weights/token despite 3.72GB file;
  d0 q8_0/q8_0 15.21 t/s = 63.80 ms/tok, Q6_K matvec 50.89ms=94.8GB/s and
  Q8_0 matvec 10.45ms=94.4GB/s (at 94/102GB/s roofs) -> **d0 is memory-roof
  bound, no matvec headroom**. q8_0/q8_0 tg128: d16K 7.39 t/s (matvec 63.35ms
  at roof + native vec attention 63.92ms=49.4%, ~4x its 1.57GB single-read KV
  floor); d64K 1.75 t/s. q8_0/q5_1 falls back to whole-cache F16 conversion
  (93.45ms/tok) + slow F16 vec attention (410.57ms/tok) = 568.56ms/tok at16K;
  16K 1.68 t/s, 64K 0.38 t/s (4.4–4.6x slower). F16/F16 uses slow tile
  (4.09 t/s d16K).
- **iter28 grouped-vec decode attention probe — REJECTED at Tier 4**
  (`TUNING-EVIDENCE-iter28.md`, `TUNING-VERDICT-iter28.md`): default-off
  `GGML_CUDA_FA_GQA_VEC` + new `flash_attn_ext_vec_gqa<128,1,Q8_0,Q8_0,...>`
  (125 VGPR/56 SGPR, 0 spills/private, 23,808 B LDS, 3,214 instr, occupancy5;
  173rd object). Tier1 4720/4720 both gates; Tier2 Stage-0 passed via test-only
  `iter28_tag=1..5`: 16K **1.1557×**, 64K **1.7774×**, GQA4/GQA8/F16 controls
  ≤1% drift. Tier3 KLD passed exact control floor (dec4096 mean0/max0.000059
  byte-identical to null; prefill mean0; 12K PPL 43.2350 identical). Tier4
  d16K e2e paired **−1.16%** (7.30→7.21 t/s both directions negative); real
  decode trace new symbol attention **+5.39% slower** (67.14→70.76ms/tok),
  matvec unchanged, total kernel +3.28%. Stopped before d64K/d128K/prefill
  guard; no patch; worktree/branch deleted; diff `/tmp/opencode/iter28.diff`;
  raw runs `i28-*` and scratch `/tmp/opencode/iter28-tester/`.
  **Lesson: Stage-0 synthetic op pass is not sufficient for decode attention;
  real-model trace/e2e can reverse it.**
- **iter26/iter27 rejected at Stage-0:** Nanbeige D128 attention narrowed-vec
  widths/tile all 1.25–2.24× slower (`TUNING-EVIDENCE-iter26.md`); blanket
  Q6_K forced-MMQ at ub512 won gate/up 1.10× but lost down 0.88×
  (`TUNING-EVIDENCE-iter27.md`). Do not reopen without a new mechanism.
- **Attention/benchmark framing:** short-context ceiling is mostly matmul or
  decode weight bandwidth; long-context floor is attention + decode KV
  fallback. Nanbeige prefill attention has no obvious lever left (~66% FP16
  roof). Qwen4 long-context published numbers are strong (decode 23.74/23.21/
  22.83/21.99/20.41 t/s at d0/16K/32K/64K/128K; prefill 405.8/307.9/288.6/
  269.0/249.1 t/s).
- **Published Nanbeige quality** is high for its size (suite avg 50.67 vs
  ≤4B peers 20–39, Qwen3.5 9B 30.72, MiniCPM5 15B-A2.5B 39.19; Gemma E4B much
  lower) but architecture costs (looped dense x2, Q6_K) and lack of vision make
  it poor for the current catalogue.
- **Release:** published tag/ref `igpu-20261217` (`3bbb570ad9`, 9 patches)
  still contains rejected patch 8 and superseded sparse-prefill;
  `BENCHMARKS.md`/README headline rows remain that 9-patch record until
  `next-igpu-release` + owner-approved release work.

## Compaction block — next moves for a fresh context

**Latest (2026-12-22, after iter36 close):** iter36
`dflash2-fullblock-verify-truncation` closed **ACCEPT** under Path 2 as series
entry 8 `dflash2-fullblock-adaptive-verify.patch` (role `core`, `no-pr`, ours,
host/common, default off `LLAMA_ARG_SPEC_DRAFT_FULL_BLOCK=1` +
`LLAMA_ARG_SPEC_DRAFT_ADAPTIVE=1`). Result
`bench/results/DFLASH2-FULLBLOCK-ITER36-2026-12-22.md`; plan/evidence/verdict
`TUNING-{PLAN,EVIDENCE,VERDICT}-iter36.md`; raw `iter36-*`; diff
`/tmp/opencode/iter36.diff`. Mechanism: full trained `block_size` draft
geometry + truncated returned verify prefix via iter34 EMA constants
unchanged; `last_draft` records actual returned size. Deep d64K two paired
blocks combined off **5.92235 → on 6.10929 t/s (+3.157 %)**, combined
directions **+2.745/+3.572 %** both positive (block 1 +2.505 % dirs
+0.600/+4.410; block 2 +3.804 % dirs +4.890/+2.733), prompt −0.047 %;
`draft_n` 306→194, drafted/round 13.909→8.08–8.44, accepted 40→38/39, rounds
22→23/24, ~34 % fewer target verify rows; all digests identical `2e2f13fc...`;
graph reallocs 0/0, GTT p90 equal/no peak growth. d16K fixed full-block n5/n7
+15.3/+14.3 % accepted 41 vs 40; d16K adaptive +3.68 % drafted/round
13.909→8.522 accepted 40 both; shallow guard digests/counters identical, value
+0.33 % / JSONL −0.30 %. Tier0 KLD/PPL control floor passed. **Owner-approved
exception:** Stage 2c d16K prompt_ms +0.674 % waived as noise (option 2)
before deep. Path 1 (+5 %) not met; Path 2 passed. Measured on `d830ee1d3`
(upstream `075e6c75d9` + 6 patches, build13526); pending patch 7 + new patch 8
must be in the next rebuild/tag (8 patches). Worktree/branch removed after
patch extraction; baseline/build untouched; no active GPU job; checklist item
removed by orchestrator. Next high backlog `kvu-hip-kv-rows`,
`batch-serving-throughput`, `adaptive-draft-warmup-schedule`.

**Earlier (2026-12-21):** iter34 `muse-adaptive-draft-length` closed **REJECT /
no production patch** at Tier-1 d64K
(`MUSE-ADAPTIVE-DRAFT-ITER34-2026-12-21.md`; Stage 1b d16K +2.544 %;
Tier1 d64K ON 5.5172 vs OFF 5.8159 t/s −5.135 %, both directions negative,
digests identical; shrink-induced acceptance/round loss, not just cold-start
lag; constants not tuned; worktree/branch removed, diff
`/tmp/opencode/iter34.diff`). iter35 closed **ACCEPT** — corrected q8_0 sparse-KV
tile accepted as series entry 7 (`hip-fa-sparse-quant-kv.patch`, gate
`GGML_CUDA_FA_SPARSE_QUANT_KV=1` default 0; diff sha `452f16bd...`; final
candidate lib sha `148c6cb...` on base `d830ee1d3`; result
`bench/results/FA-SPARSE-QUANT-KV-ITER35-2026-12-21.md`). Final reduced
re-gate: streaming PPL ctx8192 `7.3911 ± 0.29910` / ctx12288 `4.7690 ±
0.14651` identical both gates; trace16 removes 20 `dequantize_block_q8_0_f16`
calls/token (gate0 243,277 kernels / 5,218.8 ms vs gate1 240,717 / 5,088.2;
q8 sparse tile 1,280 calls, 61.5 µs, LDS 13,312, VGPR 144 vs gate0 F16 71.4 µs);
FA test 4721/4721 both gates; targeted `n_kv_max=2051` 6/6 both; null/Gemma
KLD at control floor; Qwen 64K paired **+2.33 %**, 16K −1.45 % unresolved (no
speed claim); Gemma 16K −0.11 % neutral; Gemma 64K baseline guard +0.35 %.
Waived dense 128K/64K same-binary/F16/prefill/8K/GTT cells on exact 28/28 dense
device proof + `.hip_fatbin` prefix. Guard-spot TuneD daemon was OOM-failed
(sticky sysfs matched `gpu-first`; recorded caveat). Path-2 work-removal
amendment + sparse-only reduced-re-gate precedent recorded in `TUNING-ROLES.md`.
**Not pushed/tagged**; orchestrator adds patch7 file/manifest/series and
removes checklist `iter14-gemma-recovery-plan`; baseline build13526 /
`d830ee1d3` / 6 patches unchanged until next rebuild/tag (must include patch7);
harness HEAD `0486a007a` and prior PMU/profiling state remain; no active GPU
job.

0. **Profiling-gaps follow-up DONE 2026-12-20** (`PROFILING-GAPS-2026-12-20.md`;
   harness/docs commit at this closeout): time-resolved host PMU busy/gap split
   (Qwen gap 16.2 % time/10.5 % bytes, Gemma 9.8 %/7.6 %), server PMU spec/
   concurrent/slot/multimodal accounting (Gemma MTP −31 % bytes np1/36 % np4;
   Muse DFlash15 −78 %; slot restore 0.93 GB/0.10 s; vision/audio deltas),
   long-context decode PMU (Qwen64K 2.875 GB/tok flat; Gemma64K 3.211→128K
   4.024, 16.17 t/s, KV 45.6 %; Muse64K 16.137, 5.03 t/s), quantized matvec
   roofs ~99–102 GB/s, rootless VK perf-query microbench validated (VRAM read
   exact, graphics counters exact; write 1.5× needs calibration; standalone
   only). 384K/long prefill/repeated media/HIP per-kernel remain unmeasured.
   No active GPU job; `iter14-gemma-recovery-plan` completed/accepted iter35
   2026-12-21 (patch 7 pending rebuild); iter34
   `muse-adaptive-draft-length` closed REJECT at Tier-1 d64K 2026-12-21
   (above). Direction readout: Gemma
   long-context KV/attention (32 %→45.6 %
   bytes 64K→128K) raises `iter14-gemma-recovery-plan`; Muse DFlash shallow
   2–2.3× vs unpaired deep64K ~1.1–1.2× (acceptance12.15 %, draft10.9 % wall)
   bounds adaptive-width upside → run `muse-dflash-depth-paired` first; Qwen
   decode host/launch (16.2 % wall gap/10.5 % bytes); prefill stays exact work
   removal. New medium items `muse-dflash-depth-paired`,
   `hip-host-gap-attribution`, `vk-perf-query-backend-wiring`; parked low
   `longctx-prefill-384k-pmu`.
1. **No active GPU job. `host-stage-profile-method` DONE 2026-12-20** (added
   `run.py host`, `tools/host_profile.py`, `op` in-band sclk; first Qwen4 PLE
   d0 captures in `bench/results/HOST-STAGE-PROFILE-2026-12-20.md`: prefill
   boundary gap ~134 ms / ~8.3k faults / ~29 MiB reads per ubatch; decode
   ~7.6 ms traced gap and ~2.32 MiB/token reads vs ~120 KiB mapped; depth
   16K+ unmeasured). **iter32 `qwen4-ple-host-profile` REJECTED at Stage-0
   2026-12-20** (`PLE-ADVISE-iter32-2026-12-20.md`): `LLAMA_PLE_ADVISE`
   adaptive/no-advice did not change read_bytes (2.37 vs 2.32 MiB/tok), did
   not lower host gap (8.54 vs 7.55 ms kernel), raised major faults
   (42→2,137), and regressed untraced tg128@d0 -3.4%; no patch, worktree
   deleted, checklist item removed. **iter33 `qwen4-decode-smallweight-prefetch`
   REJECTED at Stage-0 2026-12-20** (`DECODE-WEIGHT-PREFETCH-iter33-2026-12-20.md`):
   first trace stopped on PLE `nrows=16` guard false-empty; guard amended to
   `MUL_MAT_ID` token count and debug removed; re-run fired 15,350 prefetch
   calls (18.1% traced kernel time) but untraced tg128@d0 regressed -9.10%
   both directions; no patch, worktree deleted, checklist item removed.
   **PMU DRAM byte profile DONE 2026-12-20**
   (`bench/results/PMU-DRAM-PROFILE-2026-12-20.md`): harness
   `run.py b/suite --dram read|write --model` at `c45dccc75`; 24 tester runs
   all exit 0; same-session PMU ceilings (control+2000 rep, idle):
   **pure read 101.37 GB/s net / pure write 93.02 GB/s net / 2:1 mixed
   93.71 GB/s net** (raw 103.49/93.79/96.72; proxies 103.6–103.8/92.3/94.4–94.6;
   pure cases added to `peak_ops.cpp`). Actual mix: prefill 2.3–11:1 read:write
   raw, decode ≥15:1 (pure read). Prefill 30.2–47.5 GB/s raw total (27.4–43.7
   net; ≤43 % pure-read / ≤47 % pure-write), not DRAM-bound; decode net read
   bytes/token matches GGUF active weights within 1.2–2.4 % (Qwen 2.690 vs
   2.659 GB, Gemma 2.242 vs 2.190, Muse 15.210 vs 14.917), Muse decode
   83.3–83.7 GB/s raw read / 81.0 net = ~80 % of pure-read roof, Qwen 60–61 %
   net / Gemma 66–67 % net; 16K decode KV deltas Qwen +0.152 GB/tok, Gemma
   +0.380, Muse +0.124; phase cutting mandatory (load/init 78–217 GB read,
   depth fill 704–7143 GB; whole-process/timed 2.1–11.0×). Checklist item removed.
   `muse-adaptive-draft-length` prepared 2026-12-20 then closed REJECT at
   Tier-1 d64K 2026-12-21 (above); next high backlog `kvu-hip-kv-rows`,
   `batch-serving-throughput`, `adaptive-draft-warmup-schedule`.
   No active GPU job. Rebased
   source `igpu-build` HEAD `d830ee1d3` (upstream `075e6c75d9` + 6 patches),
   build13526 in `build-igpu/bin`; FLASH_ATTN_EXT 4715/4715 off+gates; Gemma
   q8_0 KLD control and gates-off-vs-on at floor (mean -0.000000, max
   0.000038, top-p100%, identical PPL). Nanbeige/Groot/Inkling/Qwen-DFlash2/
   E4B-dspark/stories15M model files deleted; active catalogue models:
   `MuseChat`, `GemmaChat`, `GemmaE4BChat`, `QwenChat`, `QwenVision`.
2. **Muse ISA decompile DONE (CPU-only, 2026-12-19):**
   `bench/results/MUSE-ISA-2026-12-19.md`; raw
   `/tmp/opencode/muse-isa-audit/results.json`. Muse GGUF has 418 Q4_K
   tensors + 313 F32, **no Q6_K**; 52 layers = 39 SWA-2048 + 13 global, GQA16
   D128. Q4_K MMQ (239 VGPR/0 spills, 37.5 KiB dynamic LDS) and MMVQ
   (25 VGPR/0 spills) are clean; decode attention quantized tile is clean
   (93 VGPR/0 spills); prefill attention pays whole-cache q8_0→F16 conversion
   plus spilled WMMA `<128,128,8,8>` (72 VGPR + 19 SGPR spills, 292 B
   private, 166 scratch); direct q8_0 tile/direct variants are compiled but
   declined by `Q*GQA>64`. No matmul/cache-hint lever; candidates ranked in
   result doc. No GPU run, no source/patch change.
3. **Muse depth profile DONE (measured d0/16K/64K, 2026-12-19):**
   `bench/results/MUSE-PROFILE-2026-12-19.md`; raw runs
   `$BENCH_ROOT/results/runs/muse-prof-*`. Prefill pp2048 101.08/90.13/69.33
   t/s at d0/16K/64K; timed batch 20.23/22.68/29.48 s; MMQ flat18.1 s
   (89.8→61.4%); flash WMMA 0.71/3.19/9.94 s (3.5→14.1→33.7%), SWA flat
   0.95 s, global 13 layers linear; dequant only ≤0.22%. Decode tg128
   5.34/5.25/5.00 t/s; matvec flat179.4 ms/tok (98.2→91.3%; 83.2 GB/s on
   14.92 GB/tok); tile attention 0.73/4.86/14.37 ms/tok; quantize0.2%.
   d256/d384 projected ~36.3/27.5 t/s prefill (~65/74% flash) and no-draft
   decode ~4.2/3.8 t/s (not measured; ~85/156 min fill). Conversion/FQ are
   sub-0.3%; the depth flash lever was probed in iter29.
4. **Muse prefill attention probe DONE — rejected at Stage-0 (2026-12-20):**
   `bench/results/MUSE-PREFILL-ATTN-2026-12-20.md`,
   `TUNING-EVIDENCE-iter29.md`, `TUNING-VERDICT-iter29.md`, diff
   `/tmp/opencode/iter29.diff`, raw runs `$BENCH_ROOT/results/runs/iter29-*`.
   Host-only `GGML_CUDA_FA_RDNA35_D128_CFG` on baseline `d830ee1d3`: gate0
   8×8; gate1 16×4; gate2 32×2; gate3 direct q8 tile; gate4 8×4. Tier1 4717/
   4717 each gate (127 runs/23647 cases rc0); Tier2 q8 d64K baseline
   150,864 us → 16×4 163,620 (+8.5%), 32×2 186,353 (+23.5%), q8 tile 339,669
   (+125.1%), 8×4 216,040 (+43.2%); F16 consistent. Stop before KLD/e2e; no
   patch. **Spills/width not the D128 GQA16 prefill lever; do not reopen
   without new mechanism.** Candidate worktree/branch deleted; baseline
   unchanged.
5. **Muse DFlash2 pipeline/slot profile DONE — NO PATCH (2026-12-20):**
   `bench/results/MUSE-DFLASH-PIPELINE-2026-12-20.md`,
   `TUNING-EVIDENCE-iter30.md`, `TUNING-PLAN-iter30.md`,
   `TUNING-VERDICT-iter30.md`, diff `/tmp/opencode/iter30.diff`, raw runs
   `$BENCH_ROOT/results/runs/iter30-*`. Host-only default-off
   `LLAMA_DFLASH_PROFILE` probe at `d830ee1d3`, static 164/164 device proof;
   Tier0 KLD floor/PPL/greedy identity/invalid env passed. Shallow
   interleaved DFlash15 10.50/10.27 t/s, D7 9.30/9.38, no-draft4.56/4.56.
   Steady generation shares D15 target verify84.2%, draft13.8%, residual1.8%
   (D7 85.3/13.0/1.6); trace target prompt~2.55 s vs injection~29 ms, decode
   per round target~312 ms/injection~3.6 ms/draft~49 ms (shared lm-head~30%,
   5 draft Q4_K layers~53%); lattice425,984 B/round, walk~0.005 ms, draft
   sync is draft GPU wait. Async caveat: raw probe prompt_feat2479 ms absorbs
   pending target prefill. Shallow D15 and no-draft slots 55/55 each (replay
   cache_n257 vs live183, total262, identical digest/counters, bad400, GTT
   growth0). Deep d64K actual prompt65503 (band±131) fill804.96 s=81.37 t/s,
   acceptance39/321=12.15% corpus (not comparable shallow); steady slot
   replay prompt5+cache65498 no refill657 ms vs805 s, digest/counters
   identical,26/26 checks, file727.9 MB, save334/erase95/restore208 ms;
   steady generation target87.2%/draft10.9%/residual1.8%; GTT peak22,845.4
   MiB headroom42.7 MiB (tail1,779.1 MiB), no slot growth. No exact≥50%
   draft-block removal; target dominates; slots correct/fast; no ≥100 MB
   capacity return shown; prior art #30196/#33379 not material, #34109
   adaptive length separate untested policy, #33537 not evidenced. No
   production patch; 384K unmeasured; probe worktree/branch deleted;
   `muse-adaptive-draft-length` followed in iter34 and was rejected at Tier-1
   d64K (above).
6. **Gemma Q4_0 MMQ ubatch/grid probe DONE — REJECTED at Stage-0b, NO PATCH
   (2026-12-20):** `bench/results/Q4_0-MMQ-UBATCH-2026-12-20.md`,
   `TUNING-{PLAN,EVIDENCE,VERDICT}-iter31.md`, diff
   `/tmp/opencode/iter31.diff`, raw runs `$BENCH_ROOT/results/runs/iter31-*`.
   Probe worktree `llama-iter31`/branch `iter31-q4-dense-grid` at `d830ee1d3`:
   default-off `GGML_CUDA_MMQ_RDNA35_DENSE_ROWINNER` dense Q4_0 J128
   row-innermost arm + removable `iter31_tag` fixture; static 174/174 objects,
   metadata diffs0, prefix-map proof existing funcs diff0 (only new
   `mul_mat_q_dense_rowinner`), 229/40/0/0/2483 same; candidate
   `test-backend-ops` f44e51d3..., build rc0. Stage-0a 24 runs: N2048/N256
   per-token +3.27% ffnup, +2.28% ffndown, +8.15% attnq; N512 +0.009% ffnup
   / +1.05% ffndown => D1-partial amendment. Tier-1 correctness 33/33 PASS
   (Q4_0 134/134 both gates; eval siblings 1/1; controls equal; invalid env
   warn once/off). Stage-0b 64 runs: N512 ffnup 1.0012x (+0.12%),
   ffndown 0.9938x (-0.62% slower); N256 -1.69%/-1.31%; ffnup N2048 1.0497x
   but ffndown N2048 1.0082x and penalty +1.50%; attnq N256 -2.42%; stop
   gate FAIL -> reject/no-ship, no KLD/PPL/e2e/trace. Clock caveat: short
   op runs, sysfs sclk 600-2465 MHz (`run.py op` sclk empty). Probe
   worktree/branch + build/dist/object/remap copies deleted; baseline
   unchanged; raw runs retained; no BENCHMARKS/README changes; checklist
   `q4-mulmat-ubatch` removed.
7. **Pending ops smokes (small, after/alongside focus):** QwenChat new
   `CTX=183552` sysfs load smoke; QwenVision `CTX=98304`/UB256 smoke; Muse
   actual image request at `CTX=393216` np2+kvu + Q4 mmproj + DFlash15 +
   IMAGE_MAX_TOKENS4096; disk KV slot save/restore with >512-token context
   across Muse/Gemma/Qwen (switch path itself measured 2026-12-21); optional
   audio E4B longer take; Qwen MTP remains untested/not enabled (fit with
   mmproj+MTP only ~79K and tight).
8. **Current role/config state:** Muse master/vision/long (Q4_K_XL QAT,
   Q4 mmproj, DFlash15, CTX393216, roundtrip; DFlash 2.32× real-chat,
   vision smoke pass; **now np2+kvu, iq4_nl global/f16 SWA, IMAGE_MAX_TOKENS
   4096, native-HIP scratch binary**); Qwen technical/programming specialist
   (IQ4_XS + Q8_0 engram; active profiles only `QwenChat` CTX183552 text and
   `QwenVision` CTX98304 mmproj UB256; Unsloth sampling thinking
   temp1.0/top_p.95/top_k20/min_p0/presence0/repeat1 and non-thinking via
   `off` variant temp0.7/top_p0.8/top_k20/min_p0/presence1.5/repeat1; opencode
   agents.chat is QwenChat#off example; Qwen fit target2309/file notes);
   Gemma 26B parallel breadth worker (MTP n_max4, PARALLEL=4 CTX524288 =
   4×131072; **now iq4_nl global/f16 SWA with same hybrid binary, new slot**;
   real-chat np1 31.68 vs23.89, np4 51.11 vs44.53, np8 66.44 vs51.11 t/s);
   E4B only audio/lightweight (GemmaE4BChat, audio pass; dspark removed).
   Backups `/tmp/opencode/{config.yaml,opencode.json}.before-*` and fast-switch
   `/tmp/opencode/*.pre-fastswitch-20261221`.
9. **Capacity/fit facts:** hybrid 2026-12-21 measured Muse np2+kvu 384K+4K
   peak21,957MiB/headroom931MiB (np1 384K+4K peak21,830MiB/1,058MiB); Gemma
   np4 512K hybrid peak19,824MiB/headroom3,064MiB. Historical q8-only: Gemma
   4×128K peak21890.9MiB headroom997MiB (tail1.20GiB), no context warning;
   Muse 384K vision+DFlash peak22174MiB headroom714MiB (833MiB tail); deep
   d64K + vision+DFlash actual prompt peak22,845.4/22,888.2MiB (headroom42.7MiB
   peak, tail1,779.1MiB) — caution for long-prompt serving. Muse fit
   target512 over-optimistic: base 903936 OOMs compute, vision-only 688896
   loads headroom395MiB, DFlash arms ignore draft (ctx_other) and OOM.
   Compensated: target1024 base844544 headroom912MiB, vision629248
   headroom932MiB; DFlash target2309 (512+file1797) draft695040
   headroom109MiB/both480000 headroom127MiB; use ~2837 (512+total draft
   cost2325) to aim512. Qwen main fit ctx183552 target512; mmproj+MTP fit auto
   np4 picks78848 headroom289MiB; use larger target/verify sysfs. Qwen/Gemma
   model refs see docs under `bench/results/`.
10. **Release/upstream:** `next-igpu-release` still open; published tag stale
   9-patch `igpu-20261217`; accepted iter35 patch 7 (`hip-fa-sparse-quant-kv.patch`)
   and iter36 patch 8 (`dflash2-fullblock-adaptive-verify.patch`) on baseline
   `d830ee1d3` are pending the next rebuild/tag and refreshed suite (baseline
   build13526 remains 6 patches until then; next rebuild must include all 8
   patches); PR #34900 open (no
   mutations without owner); Cascade-3 dropped from checklist; Mistral5
   dropped. Docs via `check_docs.py` and gated `commit` (no upstream PR/issue
   numbers in commit messages); commit/push changes before compaction end.
11. **Key artifacts:** `bench/results/HYBRID-KV-SERVING-2026-12-21.md`,
   `bench/results/LLAMA-SWAP-SWITCH-2026-12-21.md`,
   `bench/results/BATCH-SERVING-IDEAS-2026-12-21.md`,
   `bench/results/FA-SPARSE-QUANT-KV-ITER35-2026-12-21.md`,
   `bench/results/DFLASH2-FULLBLOCK-ITER36-2026-12-22.md`,
   `bench/results/MUSE-ADAPTIVE-DRAFT-ITER34-2026-12-21.md`,
   `bench/tools/llama_swap_switch.py`,
   `bench/results/DECODE-WEIGHT-PREFETCH-iter33-2026-12-20.md`,
   `bench/results/PLE-ADVISE-iter32-2026-12-20.md`,
   `bench/results/HOST-STAGE-PROFILE-2026-12-20.md`,
   `bench/results/INFO-SWEEP-2026-12-20.md`,
   `bench/results/MUSE-DFLASH-PIPELINE-2026-12-20.md`,
   `bench/results/Q4_0-MMQ-UBATCH-2026-12-20.md`,
   `bench/results/{MUSE-PREFILL-ATTN-2026-12-20.md,MUSE-PROFILE,MUSE-ISA,
   CAPACITY-ROLES,FIT-MUSE,FIT-QWEN,DRAFT-BENEFIT,GEMMA4-E4B-AUDIO,
   GEMMA4-NP2-CONTEXT}-2026-12-19.md`,
   `bench/results/TUNING-{PLAN,EVIDENCE,VERDICT}-iter{29,30,31,32,33,34,35,36}.md`,
   `bench/server_prompts.json`, raw runs
   `$BENCH_ROOT/results/runs/{iter36-*,iter35f-*,iter35-*,iter34-*,iter33-*,
   iter32-*,iter31-*,iter30-*,iter29-*,
   muse-prof-*,smoke-*,baseline075e-*,gemma-*,muse-*,muse-fit-*,fit-*,
   hostprof-*}`, scratch
   `/tmp/opencode/{iter36*,iter36.diff,iter35-tester,iter35e-proof,iter35.diff,
   iter34*,iter34.diff,iter33*,iter32.diff,iter32*,iter31.diff,
   iter31-objcmp.txt,iter31-remap/results.tsv,iter30*,iter29*,draft-benefit,
   fit-probe,muse-fit,smoke,muse-isa-audit}`; backups under
   `/tmp/opencode/*.before-20261219*`.

## Trees

| tree | role |
|---|---|
| `/var/home/fine/gitclones/igpu-build` -> build in `/var/home/fine/gitclones/llama-cpp-860M/build-igpu/bin` | current baseline source/build: upstream `075e6c75d9` + **6 patches** + CI workflow (9 series commits), branch `igpu-next` HEAD `d830ee1d3`, build13526; dual Vulkan+HIP gfx1152; includes merged #32741 and #35153; accepted patch 7 (`hip-fa-sparse-quant-kv.patch`) and patch 8 (`dflash2-fullblock-adaptive-verify.patch`) pending next rebuild/tag (8 patches total) |
| `$BENCH_SRC/llama-upstream-dual` | stock reference: clean detached `98c03e148c`, dual build 2026-12-16 |
| `$BENCH_SRC/llama-fork-dual` | prior `tools/kld-stream` worktree at `fca76e14b`; not the new baseline |
| `$BENCH_SRC/llama-igpu` | old release worktree at `igpu-20261217` (`3bbb570ad9`, 9 patches); do not use for new measurements |
| `$BENCH_SRC/llama-strix` | `halo-box/strix-llama.cpp` reference |
| `/var/home/fine/llama-swap/pr-worktrees/llama-pr-perplexity` | PR #34900 branch `pr/perplexity-stream` at `ef35ec7d8`; open, no comments/actions without owner approval |
| `/var/home/fine/llama-swap/pr-worktrees/llama-pr-mmvq-fq` | `_fq` fork branch `pr/mmvq-fq-rdna35` at `7d1bce3b3`; paused while PR #34900 is open |
| `/var/home/fine/llama-swap/pr-worktrees/llama-pr-dflash2-fullblock` | PR #35503 branch `pr/dflash2-fullblock` at `1bdd230b9` (upstream `3432cc9a` base), pushed to owner fork; dual HIP+Vulkan `build/` |
| `/var/home/fine/llama-swap/pr-worktrees/llama-pr-dflash2-master` | detached clean upstream `3432cc9a` reference + dual HIP+Vulkan `build/` for PR1 evidence |
| `/var/home/fine/llama-swap/pr-worktrees/llama-pr-dflash2-adaptive` | held PR2 draft branch `pr/dflash2-adaptive` (uncommitted diff sha `cf87c43f...`); do not post yet |

## Traps worth carrying into a fresh context

- Never export sampling `TEMP` to llama-swap env (collides with standard temp
  dir; HIP OOM on model load). Use `SAMPLING_TEMP`.
- Never use `--fit` on ROCm here (serving passes `-ot`/tensor_buft_overrides`);
  size `-c` explicitly and read sysfs `mem_info_gtt_used` for headroom.
- `--fit` without `-ot`/`-c` is not representative; `hipMemGetInfo` is optimistic
  vs sysfs under load (`LLAMA-SWAP-FIT-2026-12-15.md`). Check GTT at 0.1 s
  samples; teardown frees lazily.
- `ppl --ub 1` on stock/upstream builds is not exempt from full-vocab logits
  reservation (16K OOM); streaming perplexity branch `tools/kld-stream`
  (`fca76e14b`) lifts the cap with identical PPL/logits at ub64.
- Perplexity width cap: keep perplexity at `-ub 512` (engram/PLE lazy mmap),
  no `-ub 2048` on 4-sequence batch (global OOM).
- A trace's per-token numbers must come from decode-only bins, not whole `tg`
  trace including depth fill. For non-indexer decode use
  `trace_bins.py --marker k_bin_bcast --decode --steps 128` and the last 128
  complete intervals; `--no-bins` alone includes fill.
- Default-off runtime `if (gate)` branches can change hot-kernel codegen even
  when off; check VGPR/scratch/codegen on both gates; prefer compile-time
  selection. Off-path existing device object metadata/disassembly must be
  compared with controlled path remap; path/no_device_code string differences
  are not codegen.
- DFlash host probe raw `srv_prompt_feat_ms`/`srv_decode_feat_ms` are async
  brackets: prompt batches with no output are not synchronized, so a following
  draft-context call can absorb pending target prefill/sync wait (iter30:
  raw feat2479 ms vs trace injection~29 ms and target prompt~2.55 s). Reconcile
  raw stage timers with `--trace`/source before calling feat injection cost.
  Trace reports also include startup/warmup kernels at trace start; exclude
  them when attributing request windows, and treat traced timings only as
  kernel-identity/composition evidence.
- `_fq` + `LLAMA_IDX_K_RAW=1` are the current shipped HIP suite env (old
  published `cfg1215r5`/`igpu-20261217` record had the since-dropped sparse-quant
  gate; do not reuse it as gate-on evidence).
- Free chat models are for mechanical work only, never measurements or
  defect-finding reviews.
- `bench/run.py` is the only measurement entry point; `tester` subagent is the
  only GPU owner; no build/CPU-heavy jobs during an arm. Use section numbers
  only for ISA references and no verbatim text in history/docs.
- `run.py op --case` passes the same string as a regex to `test-backend-ops -p`
  and as a literal substring to row selection; brackets/dots in shape fields
  can make that impossible. For perf-test selection add/use a bracket-free
  unique printed tag (iter28/iter29 `*_tag=1..N`) and verify one row before
  timing. `run.py op` perf rows have empty `note` and do not record gate env;
  use a unique tag per arm/order/depth and keep a manifest for auditability.
  Perf cases need an eval sibling for `--test`.
- **Stage-0 single-op microbench is not sufficient for attention decode
  kernels:** iter28 passed 1.16×/1.78× on synthetic `FLASH_ATTN_EXT` yet was
  +5.39% slower in the actual model decode trace and −1.16% e2e. Always run
  same-binary real-model trace/tg128 e2e before accepting, and stop on trace
  regression.
- Tier-4 loop-free traps already relevant: `run.py p` refuses depth >16384
  without `--allow-deep-trace` (64K trace previously crashed host; do not pass
  casually); `run.py k/ppl` do not record sclk, sample sysfs separately;
  `run.py k` with `--ub 1` exercises decode `Q=1`; `run.py server` GTT life
  cycle needs `--gtt-trace`.
