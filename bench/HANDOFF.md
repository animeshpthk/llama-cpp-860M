# HANDOFF — current state

Updated **2026-12-18 19:15**.

**Current state (2026-12-18 19:15):** `main` clean/pushed at `cddee4bc8`.
iter22 closed: patch 8 (`hip-fa-sparse-quant-kv`, Gemma HIP q8_0 decode
regression) **rejected/dropped**; split-TU fix failed 128K acceptance, full
revert restores Gemma parity. Patch 8 was removed from the series/manifest/
STACK/suite, and `sparse-prefill` was found superseded by merged upstream PR
#34421 (f0ld closed issue #33836 and dropped the gist patch); it was removed
too. The remaining 7 patches were rebased for upstream master `c000059b` after
upstream split `tests/test-backend-ops.cpp` into `tests/test-backend-ops/*.cpp`
(#35075); all 7 replay cleanly with `git am --3way` on `c000059b`
(`check_docs.py` OK, 7 patches) and **GitHub Actions `igpu rebase check` now
passes** (`run 50307375034`, success). Tag `igpu-20261217` still physically
contains patch 8 and sparse-prefill; the next `igpu` rebuild will not. The
`repo-guardrails` OpenCode plugin is live: `bench/checklist.json` is the source
of truth, `CHECKLIST.md` is generated with priority badges, commits go through
the gated `commit` tool, raw `gh`/`git commit` shell commands are blocked. Host
healthy, `gpu-first`/`performance`, no GPU jobs. Next: regenerate the current
7-patch baseline build, verify Gemma decode parity/KLD, then recon/plan the
D=512 full-attention tile; Q4_0 ubatch is now a bounded high-priority probe
after the roofline re-rank. See the newest compaction block.

Older summary (2026-12-17 04:35): Task 1 COMPLETE: llama-swap HIP root cause fixed,
all 10 profiles + image requests smoke 200 on HIP, `--fit` smoke/RCA closed
(hand-sized flags kept), and near-200K long-context prompt/decode smoke passed;
iter18 BF16 mmproj graph measured (greedy gate fails, hot max-clock encode
+2.78 %, clock-ramp harness fix) and kept experimental default-off, deferred to
Misc/look-later by owner; solid red 256×256 gives `Red` on both gates (upstream
#34457 not reproduced here); **Task 2 quality infrastructure DONE** (run.py KLD
pair env inheritance + streaming per-batch log-softmax in `tools/kld-stream`);
**Task 7 doc-drift checker DONE** (`check_docs.py`); **CHECKLIST §4 serving
DONE** (Gemma-4 E4B QAT Q4_K_XL load smoke; `np=4` × `{kvu0,kvu1}` ×
`{distinct,shared}` matrix via `run.py server --cache-prompt --ignore-eos`,
harness `2f3ad1054`; evidence `bench/results/SERVING-KVU-2026-12-16.md`);
**Gemma-4 draft/mmproj memory accounting DONE** (`bench/results/GEMMA4-DRAFT-MEMORY-2026-12-16.md`:
BF16 MTP downloaded / old Q4_0 MTP deleted / `GemmaE4BChat` points BF16; BF16
dspark downloaded; GTT fixed card1; base+mmproj ~4.11 GiB, +MTP +~0.2, +dspark
Q8 +~1.8, +dspark BF16 +~2.4 GiB); **Gemma-4 E4B base prefill profile DONE**
(`bench/results/GEMMA4-PREFILL-PROFILE-2026-12-16.md`: 0/8K/16K/32K/64K/128K
pp2048, clocks ramped to 3000 MHz; `flash_attn_tile<512,512,8,4>` 11.7% @0 ->
85% @128K, `mul_mat_q` Q4_0 74% @0; 955 -> 162 t/s; charts
`gemma4-e4b-prefill-depth-{throughput,breakdown}-v1.svg`); **SWA investigated**
(genuinely windowed 1024-cell cache/flat, but masked slots not skipped; exact
attention optimization ideas + approximate-rejection recorded in CHECKLIST;
quick `-ub 256/512/2048` accounting check DONE
(`bench/results/GEMMA4-SWA-UB-2026-12-16.md`: SWA 92.6/114.7/135.0 ms for
768/1024/2560-cell SWA cache; confirms masked-slot scanning; `tuned` started
and `gpu-first` active); **iter20 exact mask-bounds tested and REJECTED by
owner** (`TUNING-EVIDENCE-iter20.md`: correctness 4583/4583 both gates, KLD
mean 0/top-p 100 %, exact work removal proven, but d0 +1.01 %/+0.61 % d16K
< 2 % bar; ub sweep 256-4096 max +1.62 % at ub2048; branch/worktree deleted));
iter21 head_dim=512 WMMA validation tested and REJECTED (Tier1 4561/4561 both
gates, decisive op gate-on 1.84x slower than q8_0 tile; evidence
TUNING-EVIDENCE-iter21.md; branch/worktree deleted); **overnight mainline
rebase + benchmark DONE** — igpu moved to tag `igpu-20261217` (`3bbb570ad9`,
base `98c03e148c`, release checklist PASS), full Qwen4+Gemma matrix +
single/multi-stream serving + quality recorded in
`bench/results/IGPU-REBASE-2026-12-17.md` and refreshed
`BENCHMARKS.md`/`README.md`); **Task 3 iter19 closed
no-win** (dense wins 12K/14K, sparse wins 16K/20K; paired 16K dense -1.01 %;
default change dropped); **Task 5 diagnostics DONE** (128K breakdown + pool
retention; Patch A mmproj compute release rejected by owner — plateau-only
saving does not drop peak allocation and image load slightly slower; branch
deleted, worktree restored to `tools/kld-stream`); **Patch B (PR #33992 HIP
kv_rows arm) tested and numerically rejected** (KLD mean 0.015634 / max
0.635719 / top-p 93.405 %, PPL 12K 4.7690 vs 4.7654; branch deleted); Task 0
closed null; A1b accepted, replay CI
green, charts linear/zero-origin, docs audit applied; no benchmark/build job
running. After a compaction read this, then `CHECKLIST.md` (open work). Owners:
`BENCHMARKS.md` numbers, `bench/docs/STACK.md` patches,
`bench/docs/UPSTREAMED.md` merged PRs, `bench/docs/METHOD.md` protocol and
traps, `bench/docs/TUNING-ROLES.md` loop contract (incl. the model-assignment
note), `bench/docs/HISTORY.md` record, `bench/README.md` harness usage.

## Compaction block — 2026-12-18 19:15 IST — 7-patch series, CI green, checklist reranked

- **Repo state:** `origin/main` clean/pushed at **`cddee4bc8`** (`git status`
  clean; branch shows `ahead 273, behind 13469` vs stale local
  `upstream/master` tracking ref — current upstream master fetched separately is
  `c000059b`). Recent commits: `0a7011453` patch-8 removal + suite env cleanup;
  `3629b7e60` checklist rerank; `cddee4bc8` sparse-prefill removal + test-split
  rebase. `origin/igpu` is still release tag **`igpu-20261217`**
  (`3bbb570ad9`, upstream `98c03e148c` + 9 patches) and **still physically
  contains rejected patch 8 and superseded sparse-prefill**; published
  `BENCHMARKS.md`/README matrix is the 9-patch `igpu-20261217` record (needs
  refresh on next release).
- **CI failure diagnosed/fixed:** `igpu rebase check` failed on `0a7011453`
  because it fetches live upstream master, which had moved to `c000059b`:
  1. `#34421` merged (`0dd4d2268`, Vulkan `ggml_internal_top_k_rows`) covers
     issue `#33836`; f0ld closed the issue on 2026-12-17, will drop the
     `sparse-prefill` gist patch, and continues row-list grouping in `#34958`
     with draft PR `#34959`. Removed `patches/sparse-prefill.patch` and its
     series/manifest/STACK/README/RELEASE entries; recorded `#34421` in
     `UPSTREAMED.md` and `HISTORY.md`.
  2. Upstream `#35075` split `tests/test-backend-ops.cpp` into
     `tests/test-backend-ops/*.cpp`. Rebased test hunks of the other patches into
     `attention.cpp`, `fusion.cpp`, `gemm.cpp`, `other.cpp`, `recurrent.cpp`;
     preserved all commit headers/authorship (sparse-tile 9 commits, get-rows 3
     commits, others 1 each).
  - Result: **7 patches** in `patches/series`/`manifest.tsv` (`hip-iter6`,
    `hip-iter7`, `hip-sparse-tile`, `hip-gdn-chunk`, `hip-fa-decode`,
    `hip-mmvq-fq`, `get-rows-raw`), all apply with `git am --3way` on upstream
    master `c000059b` (17 commits), `check_docs.py` OK (7 patches), guardrail
    tests 6/6, and **GitHub Actions igpu rebase check run `50307375034` is
    success**. Docs (`STACK`, `README`, `RELEASE-igpu`, `BENCHMARKS`,
    `HISTORY`, `UPSTREAMED`) and checklist notes updated for 7 patches.
- **Roofline/checklist rerank (before next iteration):** Gemma full profile
  (`fca76e14b`, old build; refresh on current base) shows full
  `flash_attn_tile<512,512,8,4,Q8_0,Q8_0>` = 1.49 s / 42 % @16K, 5.42 s / 73 %
  @64K, 10.55 s / 84 % @128K at ~1.66 TF, vs measured 4.3 TF FP16 GEMM and
  ~5.5–5.8 TF MMQ practical roofs; Vulkan same model is ~+23 % e2e @128K.
  Existing D=512 WMMA path was rejected in iter21 (1.84× slower); no validated
  prefill solution yet. Shallow Q4_0 `mul_mat_q` slows with `-ub` (same
  kernel/config; 1533.5/1565.0/1612.5 ms per 2048 batch at ub 256/512/2048;
  e2e ub256 gain ~+2.3 % d0, depth share falls to 12.5 % @128K); single-op roof
  probe still needed. Exact SWA/full mask bounds (iter20) only +1.01 % d0 /
  +0.61 % 16K -> parked bundle-only. Source evidence:
  `GEMMA4-PREFILL-PROFILE-2026-12-16.md`, `GEMMA4-Q4_0-MMQ-UB-2026-12-17.md`,
  `GEMMA4-SWA-UB-2026-12-16.md`, `TUNING-EVIDENCE-iter20.md`,
  `TUNING-EVIDENCE-iter21.md`, `bench/docs/ROOFLINE.md`.
- **Checklist (`bench/checklist.json` -> generated `CHECKLIST.md`, 21 items):**
  Active order:
  1. `current-base-rebuild` (urgent, release) — rebuild current 7-patch series
     on upstream master `c000059b`, verify apply/build, Gemma HIP q8_0 decode
     parity vs upstream (iter22 stage1 expected ~−0.56 % @64K / 0 % @128K) and
     same-config KLD control; record binary SHA/baseline. **Do this before any
     new measurement.**
  2. `gemma-d512-tile` (urgent, gemma4-prefill) — D=512 Q8_0 full-attention tile
     recon/roof probe; WMMA closed; candidate direct Q8_0 tile config for
     512/GQA4 (RDNA Q8_0 configs stop at 256) or scheduling/config fix; exact
     KLD/PPL gate.
  3. `q4-mulmat-ubatch` (high, gemma4-prefill) — probe Q4_0 `run.py op`/trace
     roof at 256/512/1024/2048 tokens first; measured ceiling modest unless op
     efficiency is worse; generic exact config/scheduling fix.
  Waiting external: `streaming-perplexity-pr` (PR `#34900`, no comments without
  owner approval). Parked bundle-only: `gemma-swa-mask-bounds`. Backlog:
  `gemma4-draft-cost-benefit`, `gate-on-kld-table` (now 7-patch series),
  `next-igpu-release` (7 patches; tag still 9-patch), `shallow-nonmatmul-overhead`
  (new low, elemwise+quant ~15 % d0), `gemma-serving-uncached` (new low),
  `engram-page-faults`; upstreamables and misc parked/blocked unchanged.
- **Host/state:** 2026-12-18 19:14 IST; `llama-swap` health OK,
  `tuned-adm` `gpu-first`, platform profile `performance`, no GPU/build jobs;
  `steambox` running. `build-igpu` is still the old 9-patch `igpu-20261217`
  build; `llama-igpu` worktree remains at `3bbb570ad9`; temp scratch worktrees
  removed; `/tmp/opencode/{rebase_patches.py,newpatches,issue33836-comments.json}`
  scratch remains. No iteration or GPU work started; an earlier planner
  subagent (`ses_d76adf617ffeY6nj63CYXDOuX5`) was launched for q4-mulmat plan
  before the rerank and should be treated as input only / ignored unless useful.
- **Protocol:** all `CHECKLIST.md` edits via `bench/checklist.json` +
  `checklist_*` tools; commits via gated `commit` tool; GitHub reads via
  `github_pr_view`/`github_issue_view`/`github_search`; raw shell `gh` and
  `git commit` blocked.

## Compaction block — 2026-12-18 18:45 IST — iter22 rejected, plugin live

- **Repo:** `origin/main` at **`3ccc95d01`** (clean local main; pushed). Recent
  commits: `daf834e92` repo-guardrails plugin, `4dce13496` bench/checklist.json
  source + deterministic render, `3ccc95d01` priority badges; docs/verdicts
  `7e1a3c534`/`b10d24831`. `origin/igpu` still at release tag `igpu-20261217`
  (`3bbb570ad9`, upstream `98c03e148c` + 9 patches) — still contains rejected
  patch 8; patch 8 removed from repo series on 2026-12-18, no new igpu release
  yet.
- **iter22 verdict (done):** Gemma HIP q8_0 decode penalty is q8_0-only; f16
  parity. Full patch-8 revert restores parity (64K −0.56%, 128K 0.00%).
  Stage-2 dense-loader restore + sparse loader split still failed 64K by ~6.45%
  vs Stage1; H1 diagnostic (`may_use_sparse` q8 dispatch reverted only) restored
  22.48 t/s. Stage-3 split TU (`fattn-tile-sparse-quant.cu`, not committed to
  patches) fixed 64K (gate0 22.54; gate1 22.52/22.40 vs upstream 22.54/22.55),
  passed `FLASH_ATTN_EXT` 4560/4560 both gates and Qwen4 16K gate gain
  +3.38%/ +2.53% (mean +2.95%), but 128K pairs failed the bar: pair1
  A 16.67/17.52 vs B 17.51/17.60 (mean +2.75% upstream); recheck A 17.10/17.10
  vs B 17.21/17.51 (mean +1.52%, one order +2.40%). **Verdict: reject split-TU
  fix and drop patch 8.** Evidence `bench/results/TUNING-EVIDENCE-iter22.md`,
  `TUNING-VERDICT-iter22-final.md` (plus stage1/2/3 verdicts and plan). Qwen 64K
  gate arms, final KLD/PPL, and full acceptance matrix were not run after
  rejection. Scratch worktrees/branches `llama-iter22*` / `iter22-*` remain to
  clean up; `/tmp/opencode/iter22-*` scratch binaries/logs from this session.
- **New strategy doc:** `origin/main` PR from fork `fuzzy-broccoli` added
  `bench/results/OPTIMIZATION-STRATEGY-SYNTHESIS-2026-12-17.md` (`556c19b76`,
  discussion synthesis, not adopted policy): exactness gate, model coverage,
  event-driven full suites, recon → decisive probe → acceptance, proposed
  tick-tock, structured workflow friction ideas, upstreamability policy. Owner
  wants to discuss it and work on the checklist next; sizing: Gemma 131072
  context q8_0 KV ≈1.08 GiB/slot; memory fits ~16 slots with mmproj (~17
  text-only), compute cap untested past np=4; single-stream prefill still
  unoptimized and is the stated priority before multi-stream prefill tuning.
- **Plugin (live in this session, committed/pushed):**
  `.opencode/plugins/repo-guardrails/` (`index.ts`, `checklist.ts`,
  `commit-gate.ts`, `shell-guard.ts`, `github.ts`,
  `guardrails.test.ts`; loaded via `.opencode/opencode.json` `plugins`).
  - **Source of truth:** `bench/checklist.json` (`schema:1`); deterministic
    `CHECKLIST.md` generated (fixed status sections Active / Waiting on external
    review / Blocked / Parked / deferred / Backlog; priority sorted; shields.io
    priority badges: urgent red/critical, high orange, medium yellow, low blue,
    misc lightgrey). Never edit `CHECKLIST.md` by hand; use `checklist_*`.
  - **Tools:** `checklist_read/add/update/remove` (stable slug ids, validated
    enums `status` ongoing|waiting-external|blocked|parked|backlog and
    `priority` urgent|high|medium|low|misc, area/title/notes/refs);
    `commit` (gated message); read-only `github_pr_view`,
    `github_issue_view`, `github_search`.
  - **Guards:** raw shell `gh` and raw shell `git commit` are denied (incl.
    env/command/xargs/bash -c/command substitution); `commit` rejects PR/issue
    numbers (`#123`, `PR 123`, `issue 123`, URLs) before git. Mutating GitHub
    actions are not exposed — owner approval only. Unit tests: 6/6 via
    `node --test .opencode/plugins/repo-guardrails/guardrails.test.ts`.
  - **Protocol going forward:** all CHECKLIST edits via `checklist_*`, all
    commits via `commit` tool, GitHub lookup via `github_*`; raw `gh` blocked.
- **Checklist state:** migrated 16 open items into `bench/checklist.json`;
  current top items: `q4-mulmat-ubatch` (ongoing, urgent),
  `remove-rejected-patch8` (ongoing, high), streaming PR `#34900`
  (waiting-external, medium), backlog items (`gemma4-draft-cost-benefit`,
  `gate-on-kld-table`, etc.), upstreamables parked. Ready for owner/agent to
  refine via tools.
- **Host:** 2026-12-18 18:45 IST; `llama-swap` health OK, `gpu-first`,
  `performance`, no bench/GPU/build jobs; `steambox` restarted/running. Old
  `igpu` worktree `llama-igpu` remains at `3bbb570ad9`; canonical builds still
  `build-igpu/bin` and `llama-upstream-dual/build/bin` (scratch iter22 binaries
  in `/tmp/opencode/`; raw runs under `$BENCH_ROOT/results/runs/`).

## Compaction block — 2026-12-17 04:35 IST — OVERNIGHT COMPLETE

- **Overnight directive done** (`bench/results/OVERNIGHT-PLAN-2026-12-16.md`
  historical): iter20/iter21 rejected, upstream fetched to **`98c03e148c`**,
  9-patch series rebased (patch 5 GDN test context + patch 7 mmvq-fq
  split-header includes), dual builds done, release checklist PASS, full matrix
  run 22:24→03:23 IST with no failures, `igpu` moved to **`igpu-20261217`**
  (`3bbb570ad9`) pushed to origin, docs/charts/benchmarks refreshed before
  deadline.
- **Results (details `bench/results/IGPU-REBASE-2026-12-17.md`):** Qwen4 HIP
  prefill +15.1/+13.9/+34.8/+76.9/+154.7 % at 0/16/32/64/128K, tg128
  +11.2/+17.7/+25.7/+41.0/+64.3 %; Vulkan parity. Gemma-4 E4B prefill parity
  both backends; Vulkan decode parity; Gemma HIP decode gated arm −1.8 % @16K
  to −9.3 % @128K — same-binary gate off/on only +0.5/−0.5 % (not env gates),
  KV attribution q8_0-only (f16 parity), carried q8_0 attention follow-up. Servings parity (Gemma np1
  28.74/28.87 summary decode, np4 distinct 83.58/83.51, shared 82.50/82.75).
  Quality all control floor/top-p 100 %; cross-backend drifts identical in ours
  and upstream. Release checklist: 16K dual/single Vulkan −0.08 %, HIP −1.49 %;
  64K dual Vulkan 228.17/HIP 275.94; 8K PPL identical; FA ops 6194/6194 Vulkan
  4560/4560 HIP both dual/single.
- **Trees:** ours source `/var/home/fine/gitclones/igpu-build` / canonical dual
  build `build-igpu/bin`; stock reference `llama-upstream-dual/build/bin` at
  `98c03e148c`; release single baselines `build-igpu-vk/bin`,
  `build-igpu-hip/bin`; local `llama-igpu` worktree still old until checkout
  tag (see Trees below). Harness changes retained: `run.py b|p --batch`
  (`39a745262`, suite `batch=0` fix `6e3c66286`), check_docs new 4-table
  headline validator; overnight plans archived as
  `bench/suite.ovn-20261216-{qwen,gemma}.json`, live `bench/suite.json` updated
  to build-igpu/new upstream + 32K depth.
- **Follow-ups/open:** CHECKLIST #3 shallow Q4_0 `mul_mat_q` ubatch sensitivity
  (current); Gemma dense HIP decode carried-code regression after gates
  attribution; §6 gate-on KLD table; #6 serving row now backed by overnight
  results; draft cost-benefit/decode; streaming PR #34900 open (no comments
  without owner approval); upstreamability backburner/`_fq` parked.
- **Host:** no GPU/build jobs at 04:45; `llama-swap` health OK; `gpu-first`
  active; GPU card1.

## Compaction block — 2026-12-16 22:22 IST — OVERNIGHT BENCH RUN STARTING

- **Durable plan:** `bench/results/OVERNIGHT-PLAN-2026-12-16.md` (deadline
  2026-12-17 06:30 IST). Read it on resume.
- **Done:** iter21 rejected (see 21:45 block); upstream fetched to
  `98c03e148c`; igpu series rebased/apply clean (patch 5 GDN chunk context and
  patch 7 mmvq-fq split-header includes updated in `patches/`); builds done:
  ours `build-igpu/bin` (source `/var/home/fine/gitclones/igpu-build` branch
  `igpu-next` HEAD `5be683e03` + include working fix), stock upstream
  `llama-upstream-dual/build/bin` (`98c03e148c`), single-backend baselines
  `build-igpu-vk/bin`, `build-igpu-hip/bin`.
- **Running next:** tester executes `overnight_driver.py` with
  `overnight-suite-{qwen,gemma}.json` for Qwen4+Gemma pp2048/tg128 at
  0/16K/32K/64K/128K (ours-hip/ours-vk/upstream-hip/upstream-vk), Gemma
  logits/KLD, Gemma ctx1536 KLD, Gemma server np1/np4/kvu/upstream arms.
  Progress: `$BENCH_ROOT/results/overnight-progress.log`; per-stage logs
  `overnight-<stage>.log`; raw `$BENCH_ROOT/results/runs/ovn-*`.
- **After benchmark:** release checklist `bench/tools/igpu_release.py` with
  dual/vk/hip binaries if time; update docs/BENCHMARKS/README/charts/STACK/
  HANDOFF/HISTORY, check_docs/ruff, commit/push origin main; decide igpu
  push/tag if release checks pass (no upstream push). Host healthy, no busy
  jobs at 22:22.

## Compaction block — 2026-12-16 21:45 IST

- **iter21 REJECTED:** `iter21-wmma-512` (`27a387044`) reviewer-accepted;
  correctness 4561/4561 both gates; op gate `kv=33280,nb=512` gate-on
  313.9 ms vs gate-off 170.7 ms (+83.9% slower, both orders); plan stopped at
  Tier1, no KLD/Tier2. Worktree/branch deleted; raw runs kept; evidence
  `bench/results/TUNING-EVIDENCE-iter21.md`. Next CHECKLIST target:
  shallow Q4_0 `mul_mat_q` ubatch sensitivity (#3).
- **Overnight directive now active (deadline 2026-12-17 06:30 IST):** read
  `bench/results/OVERNIGHT-PLAN-2026-12-16.md`. Next step: fetch upstream
  master, rebase igpu series/build + matching upstream dual build, then run
  full pp2048/tg128 0/16K/32K/64K/128K for Qwen4+Gemma, Gemma single/multi
  server, gates/docs before deadline. No GPU jobs currently; host healthy.

## Compaction block — 2026-12-16 21:20 IST — OVERNIGHT DIRECTIVE

- **Owner asleep; deadline 2026-12-17 06:30 IST. Durable directive + exact
  overnight sequence live in `bench/results/OVERNIGHT-PLAN-2026-12-16.md` —
  read it on resume/compaction.** Summary: finish iter21 (accept/reject/gate),
  rebase `igpu` to latest upstream master (`igpu_update.sh` + release checks),
  build matching upstream dual reference, then benchmark **pp2048 + tg128 at
  0/16K/32K/64K/128K** for **Qwen4 and Gemma-4 E4B** (ours vs upstream, HIP +
  Vulkan), plus **Gemma single-stream (`np=1`) and multi-stream (`np=4`)**,
  all gated checks/KLD/tests, update all docs/charts/BENCHMARKS/README/
  HANDOFF/STACK/HISTORY, commit/push `origin main`; no upstream comments/
  pushes; tester only GPU owner, no builds during measurements.
- **iter21 in progress:** plan `bench/results/TUNING-PLAN-iter21.md`
  (`head_dim=512` RDNA WMMA validation, bounded by prior art #30838 negative on
  RDNA4; env gate `GGML_CUDA_FA_WMMA_512` default off; worktree
  `src/llama-iter21`, branch `iter21-wmma-512` from `89504443d`). Implementer
  subagent was launched at ~21:05 to edit/build `test-backend-ops`,
  `llama-bench`, `llama-perplexity` and run correctness both gates; check
  worktree commit/status/binaries after compaction. Next: fresh reviewer, then
  tester decisive op-perf gate `kv=33280,nb=512` off/on/on/off; stop/reject if
  not faster; if pass continue KLD/PPL/Tier2 per plan.
- **Host:** no GPU measurement running at 21:07 (implementer build only);
  `llama-swap` health OK; `gpu-first` active; GPU card1. `tuned` daemon was
  started 2026-12-16. Streaming PR #34900 open; `_fq` parked; approximate work
  reduction OUT.

## Compaction block — 2026-12-16 21:10 IST

- **State:** iter20 exact masked-block skipping (`KV_min`+`KV_max`, scan at
  `Q->ne[1]=512`, gate `GGML_CUDA_FA_MASK_BOUNDS`) completed and was **rejected
  by owner** after phase 1: correctness 4583/4583 both gates, KLD mean
  -0.000000 / max 5.0-5.6e-5 / top-p 100 %, traces prove removed work (d0 SWA
  -12.2 %, tile -7.9 %, scan +2.1 ms, net flash -22.4 ms), but d0 speed
  +1.01 % (ub512) / d16K +0.61 %, ub sweep 256-4096 max +1.62 % at ub2048 —
  below the 2 % bar. Branch `iter20-fa-mask-bounds` + worktree `llama-iter20`
  deleted; KLD base logits/tmp scratch removed; raw runs/logs/traces kept.
  Evidence `bench/results/TUNING-EVIDENCE-iter20.md`; plan/verdict retained.
  Harness `run.py b|p --batch N` retained (`39a745262`).
- **Next move:** CHECKLIST #2 deep full-attention head_dim=512 (iter21):
  prior-art first, evaluate enabling existing RDNA WMMA path (dispatch gates
  `Q->ne[0] <= 256` at `fattn.cu:1145`; RDNA `fattn-mma-f16.cuh` configs exist
  for `DKQ=512`), account k/v f16 conversion traffic/memory and non-bit-exact
  MMA numerics (KLD/PPL gate), profile 16K/64K/128K. Then #3 shallow Q4_0
  `mul_mat_q` ubatch sensitivity (accounting side observation: Q4_0 matmul
  slows with larger ub; ub256 off ~962.6 t/s fastest d0 vs ub512 ~941).
- **Host/runtime:** no GPU/build jobs; `llama-swap` health OK; `gpu-first`
  active (`tuned` daemon started 2026-12-16); GPU `/sys/class/drm/card1`.
  Streaming perplexity PR #34900 still open awaiting review; no upstream
  comments/pushes without owner approval; `_fq` parked. Approximate attention
  work reduction remains explicitly OUT. Deep 64K/128K + `tg128` phase 2 for
  iter20 not run and not planned. Tonight's benchmark refresh (§6) still
  pending.

## Compaction block — 2026-12-16 18:21 IST

- **Immediate next move (owner says start after compaction): exact Gemma-4 E4B
  attention optimizations in CHECKLIST** — approximate work reduction is
  explicitly rejected by owner 2026-12-16. Exact ideas, priority:
  1. **Per-tile masked-block skipping**: add `KV_min`+`KV_max` (or equivalent
     mask-bound scan) to tile/MMA/vec kernels and enable `scan_mask` at
     `Q->ne[1]=512`. SWA is genuinely windowed (cache `PAD(n_swa+n_ubatch,256)`
     = 1024 cells = 512 window+512 ubatch; flat ~124–127 ms/2048 token across
     depth 0–128K) but kernels scan masked slots; existing `scan_mask`
     (`fattn-common.cuh`/`fattn.cu`) only skips trailing masked blocks and is
     disabled when `Q->ne[1]<1024 && Q->ne[3]==1 && !kv_rows` (our prefill).
     Expected ~2× SWA reduction (~60 ms/2048; ~3 % @0, ~0.5 % @128K) and
     ~half full-attn at d0 only (causal future; negligible deep). Exact
     semantics; needs mask-boundary/wrap/padding tests + KLD/PPL gate.
     Existing `kv_rows` row-list path is slice-union-wide, auto only
     unified/QSA, and HIP rows arm rejected earlier (Patch B).
  2. **Enable/validate RDNA WMMA for head_dim=512**: `fattn.cu:1145` requires
     `Q->ne[0]<=256` for RDNA WMMA; `fattn-mma-f16.cuh` already has RDNA
     configs for `DKQ=512`. Full layers currently fall back to vector
     `flash_attn_tile<512,512,8,4>` (~1.66 TF effective vs 4.3 measured FP16
     GEMM / 12.3 peak). Gate/allow for eligible prefill shape, account f16 K/V
     conversion, KLD/PPL gate, profile 16K/64K/128K.
  3. **Tune RDNA Q8_0 tile config for head_dim=512**: RDNA Q8_0 tile configs
     only up to 256 (`fattn-tile.cuh`), 512 Q8_0 falls back to F16 config;
     add/sweep occupancy/nthreads/nbatch/ncols for gfx1152; op tests + KLD.
  4. **Quick `-ub 256/512/2048` pp2048 profile** to confirm SWA cache/mask
     accounting before/alongside kernel change.
  - **OUT:** top-k/block-sparse/KV eviction/linear/low-rank/SWA substitution/
    approximate precision reductions. MTP/dspark drafts do not help prefill.

- **Streaming perplexity PR #34900 open; await maintainer review; no upstream
  comments/pushes without owner approval.** PR
  https://github.com/ggml-org/llama.cpp/pull/34900 from
  `animeshpthk:pr/perplexity-stream` (`ef35ec7d8` on master `7b923e60a`),
  linked issue #34897; drafts at
  `/var/home/fine/llama-swap/pr-drafts/pr-perplexity-{body,issue}.md`.
  Upstreamability §8 is on the backburner while PR open; `_fq` parked on fork
  `pr/mmvq-fq-rdna35` at `7d1bce3b3`; no tests/re-gate run.

- **Completed this block:** §4 serving matrix + Gemma-4 E4B model load
  (`bench/results/SERVING-KVU-2026-12-16.md`; 4-arm np4 kvu0/kvu1×shared/
  distinct, warm active 88.9–92.5 t/s; harness `2f3ad1054` `--ignore-eos`);
  draft/mmproj memory accounting (`bench/results/GEMMA4-DRAFT-MEMORY-2026-12-16.md`:
  BF16 MTP and BF16 dspark downloaded, old Q4_0 MTP deleted, `GemmaE4BChat`
  config points BF16 MTP, `GemmaE4BDspark` still Q8_0; ctx32768 base+mmproj
  ~4.11 GiB, +MTP +~0.2, +dspark Q8 +~1.8, +dspark BF16 +~2.4 GiB; GTT/SCLK
  fixed to card1 `bf643584b`; spec/mmproj flags `9c216d16d`); base prefill
  profile + charts (`bench/results/GEMMA4-PREFILL-PROFILE-2026-12-16.md`,
  charts `gemma4-e4b-prefill-depth-{throughput,breakdown}-v1.svg`, script
  `bench/charts/plot_gemma4_profile.py`; sparse marker/model/profile harness
  `7b106b950`; full-attn tile 11.7% @0 → 84.9% @128K, matmul Q4_0 73.6% @0,
  SWA flat ~125 ms; 955→162 t/s, sclk max 2994–3000 MHz; 64K/128K traces success).

- **Host/runtime:** no jobs running; `llama-swap` health OK; `tuned.service`
  still down since 14:29 OOM but sysfs `gpu-first` persisted (`performance`,
  boost 1, max 3500000, powersave/balance_power). GPU is `/sys/class/drm/card1`
  (no card0). `llama-swap` config updated to BF16 MTP. Task 1/iter18 BF16
  remains deferred §10. Tonight's full benchmark refresh pending (§6.1 gate-on
  KLD table + one `-np` serving row in BENCHMARKS/README).

## Compaction block — 2026-12-16 11:31 IST

- **Streaming perplexity upstream PR setup + verification correction.**
  Branch `pr/perplexity-stream` in `/var/home/fine/llama-swap/pr-worktrees/llama-pr-perplexity` based on
  current `ggml-org/llama.cpp` master `3f4c934b9534bc311f8cc3ed8259e6c58455ac91`;
  single commit `1dc57773b` (`perplexity : stream log-softmax per batch`,
  only `tools/perplexity/perplexity.cpp`, +88/-50; `Assisted-by: DeepSeek
  V4.1 Flash`; no issue/PR numbers; CPU build rc 0). Upstream
  `skills/code-review/SKILL.md` self-review run twice in fresh context
  (General+Tests+Security): no blocking or will-slow findings after fixing
  nits (KLD `n_rows_buf` hoist, `n_seq_batch` comments); only optional
  `seq=0` cleanup remains. Private drafts:
  `/var/home/fine/llama-swap/pr-drafts/pr-perplexity-body.md` and
  `/var/home/fine/llama-swap/pr-drafts/pr-perplexity-issue.md`; **no upstream push/PR/issue yet,
  waiting owner approval**.
  Key correction: `num_batches` uses `-b` (`n_batch`), not `-ub`; earlier
  `--ctx 512 --ub 64/1` runs had `num_batches == 1` and exercised the
  non-streaming path only. Real streaming (`memD-*`, `-c 2304`/`-c 4096`,
  `--chunks 1 --ub 512`, default `-b 2048` => 2 batches): PPL old==new
  (7.0939, 8.0882); save-all-logits old/new byte-identical 571,651,084 B
  sha `3a95dbda...`; same-binary and old-base KLD control floor (mean
  -0.000009/max 0.000039/top-p 100 %; ctx4096 mean -0.000012/max 0.000004).
  Optional old logits ctx4096 run was interrupted at 11:20 when
  `user@1000.service` failed (signal); `llama-swap` restored via
  `start-llama-swap.sh` supervisor (health 200, supervisor PID alive), user
  systemd unit inactive until owner login/restart. No jobs running.
- **Task 5 Patch B (PR #33992 HIP kv_rows) — numeric reject, branch deleted.**- **Task 5 Patch B (PR #33992 HIP kv_rows) — numeric reject, branch deleted.**
  Fetched upstream PR `4fa283ed4` (+81/-55, 2 files); branch
  `iter19-mem-pr33992-kvrows` at `8f9fcda8e` (cherry-pick `e0092a6de` +
  default-off local gate `GGML_HIP_KV_ROWS=1` in `fattn.cu`). Implementer
  built dual-backend rc 0; reviewer accept (`MEMORY-VERDICT-B-2026-12-16.md`,
  commit `d83b9d0b7`). Ops: `FLASH_ATTN_EXT` 4546/4546 gate 0 vs 4692/4692
  gate 1 (146 kv_rows cases enabled), `ggml_internal_top_k_rows` 57/57 both.
  Tester Tier 1: KLD `-c 4096 --chunks 1 --ub 512` q8_0 same binary
  `GGML_HIP_KV_ROWS=0` -> `=1` = mean **0.015634 ± 0.000763**, median
  0.007511, 99.9 % 0.496727, max **0.635719**, top-p **93.405 %**; PPL(Q)
  8.059838 vs base 8.086957; decode PPL `--ctx 12288 --ub 1` off **4.7690**,
  on **4.7654**. Far above control floor → numeric reject; no Tier 2 speed
  runs; gate-off logs show pre-existing not-supported warning, gate-on shows
  no warning and strong numeric shift. Evidence in
  `MEMORY-EVIDENCE-2026-12-16.md`. Worktree restored to `tools/kld-stream`
  (`fca76e14b`) and rebuilt after owner declined Patch A. Patch C closed with
  the memory plan (D2 shows no separate mask spike).
- **iter19 Task 3 — closed no-win at 16K headline; default change dropped.**
  Plan/implement/verdict/evidence `TUNING-{PLAN,IMPLEMENT,VERDICT,EVIDENCE}-iter19.md`.
  Corrected profile labels: dense->sparse flip at n_kv 8192->8704
  (`4*n_kv_max=8204`), not 10.24K->10.75K (profile doc annotated). Implemented
  `GGML_CUDA_FA_TILE_PREFILL_RATIO` (default 9 on RDNA3.5 prefill `Q->ne[1]>8`,
  `=4` control, `=1000` dense) at `2c940ef` on branch `iter19-fa-sparse-prefill`
  (review accepted). Ops 4546/4546 default and ratio4. Sweep pp2048 -r5 dense
  vs sparse: d12288 +4.32 %, d14336 +5.84 %, d16384 -1.97 %, d20480 -5.73 %.
  Paired 16K 3 order-reversed rounds: -1.65/-0.68/-0.72 % (mean -1.01 %, all
  negative) -> fails 2 % bar and direction. No 64K/decode/KLD run (plan stop
  rule). Patch not shipped; branch deleted; worktree restored.
- **Task 5 memory diagnostics DONE (D1/D2/D3).** `MEMORY-EVIDENCE-2026-12-16.md`;
  plan `MEMORY-PLAN-2026-12-16.md`. D1 128K q8_0: model 18655.56; QSA KV
  1360 + indexer KV 340; RS 63.09; rotation 5.16; compute 571.20; baseline
  115.7; CPU_Mapped 333.44+20752.42 host mmap; accounted 21110.71 vs sysfs
  peak 21387.9 MiB (277.2 unaccounted HIP runtime/allocator). Pool debug vs
  default: peak -31.0 / tail -41.0 MiB (no text pool patch). D3 8K mmproj:
  weights 860.98; mtmd compute 248.10 (+CPU 24.93); main compute 509.95; peak
  21443.8; post-encode plateau 21044.7; pool debug tail -117.2 MiB but encode
  +15.5 %/total +41.1 % (not usable). 128K+mmproj arithmetic 22497.0 of
  22888.2 MiB before encode scratch; no combined 128K ub512 load. **D2**
  `mem128-fill` (103,492 tok, 285.77 t/s) and `mem128-fill-full` (128,642 tok,
  276.60 t/s) both peak **21433.4 MiB** (steady 21431.3), only +45.5 MiB over
  D1 load/2K peak, compute buffer still 571.20; no multi-hundred-MiB mask
  spike beyond the reserved compute buffer; no ROCm errors/OOM. SERVER_CPT=4.5
  under-estimates SHARED_TEXT (~5.46 chars/token).
- **Task 5 Patch A mmproj compute release — owner rejected, dropped.**
  Owner decision 2026-12-16: plateau-only saving does not drop peak allocation
  and makes image loading slightly slower; capacity exception declined. Branch
  `iter19-mem-mmproj-release` at `c78c33b48`
  on `fca76e14b` (7 files +80/-4; reviewer accept, `MEMORY-VERDICT-A-2026-12-16.md`),
  gate `MTMD_RELEASE_COMPUTE=1` (unset/0 off). Adds
  `ggml_gallocr_free_buffers` + `ggml_backend_sched_free_compute_buffers`,
  release after top-level public encode (`mtmd_encode*`/`batch`), re-reserve on
  next encode. Matrix: embeddings img1024 sha `eb42c835...` identical off/on,
  greedy responses identical 4/4 fixed images, `--no-mmproj-offload` identical,
  text KLD control floor -9e-6/max1e-6/top-p 100 %. GTT post-encode plateau
  drop **250.0 MiB** clean rounds (21044.7->20794.7; A/A null 0). Hot encode
  mean +0.38 %/median +0.32 % (flat); total_ms mean +1.47 %/median +2.04 % at
  the 2 % line driven by prompt-eval drift (null A/A +1.24/-0.66 %, rep spread
  ~5 %); cold encode -5.8 %. **Dropped 2026-12-16 by owner** (peak allocation
  unchanged; image load slightly slower); branch deleted, not in
  series/manifest/STACK/upstream.
- **Task 2 quality infrastructure DONE (2026-12-16 early).** `bench/run.py`:
  `merge_env` makes KLD suite pairs/quality runs inherit each build's gate env
  on base/test with pair-env overrides; `logits`/`k` gained `--ub`. Verified
  with a real suite pair (`task2-envfix`: note records both sides' 3 gates;
  KLD max 4.2e-5, top-p 100 %). `tools/perplexity/perplexity.cpp` streams
  log-softmax/KLD per batch for `num_batches > 1` (removes `logits.reserve`
  11.4 GiB at 12K and full-chunk log_probs buffer) on branch `tools/kld-stream`
  at `fca76e14b`; PPL identical old/new at ub512/chunks4 (5.9506), ub64/chunks2
  (4.5767), ub1/chunks1 (4.0502); save-all-logits ub64 byte-identical sha
  `dfe1a164...`; KLD reads old base at ub64 control floor. Evidence
  `bench/results/TOOL-PERFLEXITY-STREAM-2026-12-16.md`. `llama-fork-dual` is
  now on `tools/kld-stream` (`fca76e14b`) with build/bin rebuilt at tip.
- **Task 7 doc-drift DONE (2026-12-16, commit `d03728881`).** Added
  `bench/tools/check_docs.py` (README headline/prefill/decode/A1b/KLD/base vs
  BENCHMARKS; payload list vs series/manifest/STACK; AGENTS + bench/README
  document it). Cleaned drifts: TUNING-ROLES A1 withdrawn memory example,
  DECODE-BUDGET engram attribution correction, manifest/STACK `_fq` 292
  launches/token (was 453), old patch 9 references -> entry 8.
- **iter18 / Task 1 BF16 mmproj — experimental, default-off (2026-12-16).**
  Plan/verdict/evidence: `bench/results/TUNING-{PLAN,VERDICT,EVIDENCE}-iter18.md`.
  Branch `iter18-bf16-mmproj` at `784d22660` (production `0e20ba4dd` +
  `784d22660`, test-only `e1bf075c3`; baseline-dbg `7d5bc543d`); off path
  byte-identical (base==off embeddings sha), `MTMD_BF16_GRAPH` default off and
  not in `suite.json`/series/manifest/upstream. Greedy equality FAILS 4/4 fixed
  images (`img1024` token 5) while off==base exact; on embeddings finite/BF16-
  representable, rel L2 3.64 %, cosine 0.99934, max abs 0.051; text KLD control
  floor −0.000009/1e-6/top-p 100 % (text-only) and ops NORM 108/108,
  NORM_MUL_ADD 102/102, BF16 MUL_MAT 22/22, FA 4546/4546, mtmd tests pass.
  Clock ramp found: cold single-image encode after 18–20 s load runs ~2.3 GHz
  mean; `--warmup-images 1` second image runs steady ~2.95–2.97 GHz. Cold
  encode +4.33 % (3 rounds, noisy; total R3 negative) vs hot encode **+2.78 %**
  (2.62–2.98 % positive both directions) and hot two-image total ~0.3–0.6 %
  (e2e 2 % bar fails; projected 13–16 % encode did not materialize). Owner
  decision: keep patch experimental default-off; official Qwen4 weights BF16
  but cannot run here, F32 baseline not proven gold standard (upstream #34457);
  validate with 20–50 PIL synthetic known-ground-truth images temp=0 gate
  off/on scoring correctness; drop unless equal/better. Harness commit
  `c59f075c8`: `bench/mmproj.py --warmup-images/--clock-trace`, timestamped
  `ClockSampler`, METHOD clock-ramp trap. Quick upstream #34457 repro
  (256×256 solid red `red256.png`, prompt `What is the dominant color... One
  word.`, temp=0): both gate off (`i18-red256-off`) and gate on
  (`i18-red256-on`, BF16 log confirmed) answer **Red**; reasoning text differs
  only slightly — #34457 not reproduced on this tree.
- **A1b / iter16 COMPLETE — accepted and shipped in the series.** Plan/verdict/
  evidence: `bench/results/TUNING-{PLAN,VERDICT,EVIDENCE}-iter16.md`; patch
  `patches/get-rows-raw-idx-k.patch` (3 commits, 16 files +397/−5,
  `patches/series` entry 9), manifest `core` `no-pr` row; `LLAMA_IDX_K_RAW=1`
  added to `bench/suite.json` `ours-hip` env (code default 0, off path
  identical; `bench/suite.cfg1215r5.json` archives the published two-gate plan).
  Series replay verified on upstream/master `603610e1d6` in a fresh no-local
  clone (9 patches, 19 commits); `igpu rebase check` run `49530802303` green.
  No `--push`/tag/igpu rebuild done.
- **A1b result:** HIP decode shipped-gate pairing 64K **+6.4–7.8 %** over 3
  rounds, 16K **mean +2.24 %** over 5 rounds (median +1.77 %, weaker pairing
  below 2 % -> accepted under plan exception: KLD control floor −0.000009 /
  top-p 100 %, PPL ub1 4.7690 identical, trace chain 1.434→0.558 ms/token,
  prefill +0.97/+1.16 %, smaller pooled activation; not a serving-capacity
  claim); 8K no regression (7 rounds median +0.69 %); F16/Vulkan fallback
  flat; Vulkan probe logs not supported/disabled. Op: raw gather 21.22 µs
  (74.1 GB/s), q8_0 indexer 13.82 vs F32 27.84 µs. Test-only `89504443d`
  deduped perf registrations; production commits `699cb10cf` + `4245fa2a5`.
- **Git/state (2026-12-16 10:45):** harness `main` clean/pushed after this
  handoff/docs commit (earlier today: task2 `c18fee5bc`, docs/task7
  `d03728881`, GTT harness `d91b0c70f`, server `--lv` `a38025629`, iter19
  docs/evidence `4d09846b6`, Patch A verdict `637533eda`, Patch B verdict
  `d83b9d0b7`, D2 evidence `e2c915a36`, Patch B reject `2b1c48294`; older
  state in HISTORY). Measured worktree `llama-fork-dual` is on branch
  `tools/kld-stream` at `fca76e14b` (clean; build/bin rebuilt after owner
  dropped Patch A) on baseline `iter16-a1b` `89504443d`; rejected branches
  `iter19-fa-sparse-prefill`, `iter19-mem-pr33992-kvrows` and
  `iter19-mem-mmproj-release` deleted; `iter18-bf16-mmproj` at `784d22660`
  preserved; `llama-upstream-dual` clean `330962f16d`. `/var/home/fine/llama-swap/config/config.yaml` and
  `llama-slot-wrapper.sh` carry the Task 1 machine-local fixes (originals in
  `/tmp/opencode/*.pre-task1`); `llama-swap.service` active via systemd (health
  OK, no model loaded); bundle `libmtmd.so.1` removed. No bench/build/jobs
  running. `igpu rebase check` was green on `92b8860c6` (9 patches, 19 commits
  replay on upstream/master `603610e1d6`); latest `sync-master` on `375fbb4a9`
  green.
- **Docs/charts:** `BENCHMARKS.md`/`README.md` tables show `mean ± 95 % CI`
  (t(0.975,4)*sd/sqrt(5), n=5), suite-default decode column dropped. Charts are
  single-panel per metric with 4 series, CI error bars, **both axes at 0 and
  linear depth axis**, at `bench/docs/plots/cfg1215r5-depth-{pp2048,tg128}-v3.svg`.
  Style/prefs are owned by `AGENTS.md` conventions + `bench/charts/README.md`;
  renderer `bench/charts/plot_depth.py` (`--suffix`), offline fallback documented
  in that README (PyPI unreachable here; `uv.lock` pending). Next suite decode
  ticks are 0/16K/64K/128K (8K dropped) to align with prefill.
- **Docs audit 2026-12-15 (`375fbb4a9`):** `.github/workflows/build-igpu.yml`
  restored to main and `igpu_update.sh` fails loudly if missing; stale
  TUNING-ROLES/skills/hardware/HIP/method/host docs refreshed;
  `tuning-loop`/`pr-gate` skills renamed (no Vulkan-only `vk-` prefix);
  guard/profile/27G/KLD-cap/paths unified; `suite.cfg1215r5.json` snapshot
  added; tracked `peak_ops*` binaries removed; `uv.lock` still pending (PyPI
  unreachable, documented in `bench/charts/README.md`).
- **Task 0 library knobs CLOSED null/inert** (`TUNING-EVIDENCE-iter17.md`):
  `ROCBLAS_USE_HIPBLASLT=1` −0.03 % paired and no env literal in rocBLAS 5.8;
  `GPU_MAX_HW_QUEUES=1` −0.39 %, `=8` +0.85 % (only one direction ≥1 %, above
  max 4) -> keep default 4; `GGML_CUDA_FORCE_CUBLAS` compile-time only (env
  inert, no build). No suite/config change.
- **Task 1 llama-swap HIP FIXED 2026-12-15 (commit `a3a789a2b`):** root cause
  was config env `TEMP=<sampling temp>` colliding with standard temp-dir `TEMP`
  seen by ROCm/libstdc++/libLLVM; HIP failed with `hipMemsetAsync` /
  `hipStreamCreateWithFlags` OOM. Minimal env + `TEMP=1.0` reproduces; config
  env minus `TEMP` or `TEMP=/tmp` loads (`llama-swap-diag4`). Machine-local
  config keys renamed `TEMP` -> `SAMPLING_TEMP`; wrapper passes
  `--temp "${SAMPLING_TEMP:-${TEMP:-1.0}}"` then `unset TEMP`; added missing
  `LLAMA_IDX_K_RAW=1`, fixed wrapper health `curl -fsS`, set all 10 profiles
  `DEVICE=ROCm0`, removed stale bundle `libmtmd.so.1` and added `libmtmd` to
  `rocm_closure.py` DENY. Smoke (`/tmp/opencode/llama-swap-smoke3/`): all 10
  profiles text HTTP 200 sequentially + reload; image requests through
  llama-swap/HIP HTTP 200 (`QwenVisionShort` returned `"pattern"`; GemmaE4B
  exercised image tokens 150 vs 19 text-only, 8-token cap stayed in reasoning).
  Minor logs: `QwenCasual` stale slot restore fallback (HTTP 400 then fresh
  slot); `QwenVision` logged 248 MiB mmproj warmup alloc warning yet loaded
  and served. Evidence `bench/results/LLAMA-SWAP-HIP-2026-12-15.md`.
  `llama-swap.service` restarted clean, health OK, no model loaded; systemd
  user manager healthy (manual supervisor stopped).
- **Task 1 `--fit` smoke/RCA CLOSED 2026-12-15 (commit `aa0cf4672`):** fit
  without `-ot`/`-c` (`-lm mmap -lzm on`) chose `-c 207872 -ngl -1` for
  Qwen4 with 22,228 MiB projection vs 22,233.57 MiB actual incremental GTT
  (+5.57 MiB) and 527.20 MiB sysfs headroom. With `-ot`, fit aborts
  (`tensor_buft_overrides already set by user`; fit.cpp:571) and server logs a
  warning then continues no-op; QwenAgentLong exact flags load at 225280 with
  22,884.48 MiB peak GTT (3.70 MiB headroom at 366 MB desktop baseline).
  UMA reporting: under 11/21 GiB cross-process occupancy `hipMemGetInfo`
  reports 11,884/1,724 MiB vs sysfs free 11,662.8/1,533.3 MiB (only
  ~48–221 MiB optimistic; old "full 22.35 GiB blind" claim not reproduced).
  GemmaE4B mmproj target adds 1,101.80 MiB (1,091.41 GPU + 10.40 CPU) ->
  margin 2,115 MiB; external draft measurement fails `ctx_other` and falls
  back without draft. Groot MTP extra context adds 812 MiB (projected 17,721
  vs actual incremental 17,936.59 MiB). **Decision: keep wrapper `--fit off`
  on ROCm and hand-sized `-c`.** Evidence
  `bench/results/LLAMA-SWAP-FIT-2026-12-15.md`.
- **Task 1 long-context HIP smoke PASSED 2026-12-15 (commit `bf920ce02`):**
  exact profile flags, cold prompt from `corpus-large.txt` sized via
  `/tokenize`, `max_tokens=8`, direct server under `MemoryMax=27G`, baseline
  GTT 111,267,840 B / 24,000,000,000 B, fresh slot dirs, all HTTP 200 no ROCm
  errors/OOM. **QwenAgentLong** (`-c 225280 -ub 256 --cache-ram 0`, q8_0 KV,
  `-ot per_layer_token_embd=CPU`, `-lm mmap -lzm on`): 199,515 prompt tokens
  in 827.19 s (241.20 tok/s) + 8 decode in 382.1 ms (18.32 tok/s); load 16.19
  s; peak GTT 22,713.87 MiB, headroom **174.31 MiB**, VmHWM 19,685,876 kB.
  **GrootChat** (`-ctx 262144`, bf16 KV, `-np 2 --kv-unified`,
  `draft-mtp,ngram-mod`, `--spec-draft-n-max 2`): 199,503 tokens in 1541.72 s
  (129.40 tok/s) + 8 decode in 762.6 ms (9.18 tok/s), load 7.07 s, peak GTT
  18,170.45 MiB, headroom **4,717.73 MiB**. **QwenChat 128K control**
  (`-c 131072 -ub 512 --cache-ram 1024`, q8_0 KV): 125,524 tokens in 453.67 s
  (276.68 tok/s) + 8 decode in 349.9 ms (20.01 tok/s), load 19.10 s, peak GTT
  21,415.02 MiB, headroom **1,473.16 MiB**. All cold (`cached_tokens=0`),
  finish `length` with 8 tokens in reasoning_content. Max viable contexts:
  225,280 QwenAgentLong, 262,144 GrootChat, 131,072 QwenChat; QwenAgentLong
  225,280 stays tight vs desktop GTT drift. Evidence
  `bench/results/LLAMA-SWAP-LONGCTX-2026-12-15.md`.
- **pp2048 0→16K profile (2026-12-16, commit `00b4a368b`; backlog §9):** fresh
  `bench/run.py p prof-pp0-16k` traces at d0/d16K (sha `89504443d`, ROCm0,
  shipped gates; raw `$BENCH_ROOT/results/runs/prof-pp0-16k/`). Steady pp
  ubatch class medians d0 vs d16K: total 1240.7→1720.4 ms (+38.7 %);
  **flash_attn 36.3→411.1 ms (+374.8, ~78 % of slowdown)**, indexer 2.5→27.4,
  top-k 1.2→15.9, elemwise 241→286, matmul/gdn flat. Transition: dense
  `flash_attn_ext_f16` = 181 ms/ub at n_kv 10240; at n_kv≈10752 selector flips
  to sparse `flash_attn_tile` (378 tile + 10.6 combine + 2.2 mask→indices =
  391 ms) then plateaus 405–412 through 20K. `top_k_radix_*` starts at
  n_kv≈6144 (~4–13 ms/ub). Source `ggml/src/ggml-cuda/fattn.cu:1105-1125` /
  RDNA3 heuristic `fattn.cu:387-396` (tuned on gfx908/gfx1100/gfx1201, not
  RDNA3.5). Untested hypothesis: delay sparse tile on RDNA3.5 prefill until
  true break-even -> ~80–100 ms/ub, ~5–6 % e2e at 16K, no 64K regression;
  needs planner/prior-art then paired 16K+64K. Evidence
  `bench/results/PP2048-0-16K-PROFILE-2026-12-15.md`.
- **Next (CHECKLIST):** task 2/3/7 DONE; task 1 deferred to §10 until owner
  override; task 5 diagnostics DONE, Patch A rejected by owner and dropped,
  Patch B (#33992 HIP kv_rows) numerically rejected and branch deleted;
  Patch C closed (D2 no separate mask spike). Next actionable: gate-on KLD
  table §6, serving §4, upstreamables §8. Run approved measurement matrices
  through the **tester subagent** only; never call `vision_describe_image`.

## Where we are

- **Series: 9 patches**, measured baseline upstream `330962f16d` (patch files replay on current upstream/master `603610e1d6`):
  order baseline `fork-dual` at `bb24a6211` (16 commits) and measurement
  branch `iter16-a1b` at `89504443d` (A1b production `699cb10cf`+`4245fa2a5`,
  test-only perf dedupe `89504443d`; both trees clean). Patch files: the
  9-patch series applies cleanly on current upstream/master `603610e1d6`
  (19 commits; replay verified in a fresh no-local clone after refreshing
  patches 5–9 context for upstream common.cuh split #34725, new FA tests and
  cumulative test-file shifts). Backups: `fork-dual-old`
  (`fb7c8e979`), `fork-dual-p9` (`6f7fab1cc`). The Vulkan dequant+transpose
  patch merged upstream (`51071835c`, `UPSTREAMED.md`) and is gone from the
  series; dense tile-quant (`fe1563f36`) is upstream, so **entry 8
  `hip-fa-sparse-quant-kv` is sparse-only** (5 files, +169/−17). **Entry 9
  (`get-rows-raw-idx-k.patch`)**: generic `GGML_OP_GET_ROWS_RAW` + QSA pooled K gather,
  `LLAMA_IDX_K_RAW=1` shipped via `suite.json` (default 0).
  - `hip-sparse-tile-rdna` conflicted with upstream #34513 (moved
    `flash_attn_combine_results` to `fattn.cu`): 4 of 9 commits re-applied at
    the new home; same 27 hunks, +335/−224.
  - `hip-mmvq-fq` gained 2 includes for the header split (+932/−1).
  - Build: rc=0, `FLASH_ATTN_EXT` **4546/4546** both gate arms, `CONCAT`
    **253/253**, sparse q8_0 launch fires with the conversion gone.
- **iter15 closed 2026-12-15 — prefill is at `-ub 512`** (`bench/results/
  TUNING-EVIDENCE-iter15.md`, `TUNING-PLAN-iter15.md`,
  `TUNING-PLAN-iter15-step3.md`):
  - Step 1 op-level: cap `J=16` for routed MoE IQ4_XS ncols ≤ 32 =
    **2.588× / 2.385×** at ncols 32, ncols 16/64 null; wide 256t/I=128 row
    1.06× dropped. Traces: J=32/248-VGPR replaced by J=16/176-VGPR, grid Y
    2048→3072.
  - Step 2 e2e: rejected. `-ub 1024` gate 1 was **+5.45 % f / −8.56 % r** at
    16K and +5.28 % / +1.30 % at 64K vs `-ub 512` (fails the both-orders
    ≥2 % gate; gate-0 ub1024 also order-unstable). Nothing beat `-ub 512`
    reliably; patch reverted.
  - Step 3 coalesced IQ4_XS loader: **1.78× slower** at op pre-gate (3.58 vs
    2.01 ms; trace per-call 3.89 → 6.24 ms). The runtime branch also raised
    gate-0 VGPR 176 → 232 (control op 1670 → 2014 µs). Math was exact (1561/
    1561 both gates, PPL 7.1085 identical) — performance failed. Reverted. No
    model-file repack (b)/(c) per plan.
- **Harness §7 done** (`53a356d6d`, `897f5f389`): `run.py server` (`-np`,
  `--kvu`, `--cache-reuse`, concurrent `/completion`, aggregate/per-stream
  metrics + jsonl), `bench/mmproj.py` (vision entry under `run.py`'s
  `package_busy()` guard), `run.py p` now fails loudly when the model has no
  indexer (no header-only `.txt`/summary), `-r` defaults confirmed (b=3,
  suite=5), `suite.json` has 128K decode; fixed `cmd_suite` missing `args.ub`.
- **Bench refresh `cfg1215r5` DONE 2026-12-15 02:50–05:36** (+ shipped-gate
  decode arm 05:39–05:56), both builds at `330962f16d`, `-r 5`, all four
  dual-backend builds, prefill 0/16K/64K/128K, decode 8K/16K/64K/128K, 8 KLD
  pairs (`BENCHMARKS.md` holds the numbers/commands):
  - `pp2048` HIP vs upstream: 391.1/350.9 (+11.5 %), 298.4/269.2 (+10.9 %),
    267.1/153.1 (+74.5 %), 236.6/96.1 (+146.3 %) at 0/16K/64K/128K; Vulkan
    356.4/281.7/254.6/226.8 vs upstream 360.2/278.5/188.7/154.6.
  - Decode `tg128` shipped gates (`GGML_CUDA_MMVQ_FQ=2
    GGML_CUDA_FA_SPARSE_QUANT_KV=1`, ours HIP): **23.12 / 22.65 / 20.49 /
    17.96 t/s** at 8K/16K/64K/128K vs upstream HIP 20.72/19.78/15.62/12.39;
    ours Vulkan 21.99/21.14/19.62/17.40 vs upstream VK 22.05/21.13/19.58/16.96.
  - KLD vs upstream at control floor both backends (−0.000009 HIP, −0.000000
    VK, top-p 100 %); HIP-vs-Vulkan 0.023563 / 93.039 % identical in ours and
    upstream (a backend difference — see `METHOD.md` cross-backend note).
- **Zest / XDNA NPU**: closed to a reference doc
  (`bench/results/NPU-ZEST-REFERENCE-2026-12-15.md`), CHECKLIST §11; not integrated,
  queued after overnight. Owner: cross-backend KLD drift is unavoidable (even
  Vulkan vs HIP has it); a new backend is judged cross-backend, not on the
  0.000000 same-binary gate.
- **Upstreamability plan (`bench/results/UPSTREAMABILITY-PLAN-2026-12-15.md`);**
  overnight order complete. Top of plan: prepare `_fq` first, A1 after #32741,
  GDN chunk third; do-not-push list covers the external-author patches.

## Next move — after 2026-12-16 09:30 block (10:45)

- **Streaming perplexity upstream setup (owner-requested 11:00):** branch
  `pr/perplexity-stream` in `/var/home/fine/llama-swap/pr-worktrees/llama-pr-perplexity` based on
  current `ggml-org/llama.cpp` master `3f4c934b9`, single commit `4e86887af`
  (`tools/perplexity/perplexity.cpp` sha identical to verified `fca76e14b`),
  upstream `skills/code-review/SKILL.md` self-review no blocking findings;
  private draft PR body `/var/home/fine/llama-swap/pr-drafts/pr-perplexity-body.md`; **opened as
  https://github.com/ggml-org/llama.cpp/pull/34900 (linked issue
  https://github.com/ggml-org/llama.cpp/issues/34897) after owner approval**. Chunk sweep evidence appended
  to `TOOL-PERFLEXITY-STREAM-2026-12-16.md`: correction — `-ub` does not change
  `num_batches`, so earlier ctx512 ub runs were non-streaming path; real
  streaming tests `memD-*` at `-c 2304/4096 --chunks 1 --ub 512` (num_batches=2)
  old==new PPL, byte-identical save-all-logits, KLD control floor old/new base.
- **At 15:30 block start:** Patch A rejected by owner and dropped (worktree
  restored to `tools/kld-stream` `fca76e14b`); Patch B is closed numerically
  (do not retune); D2 shows no separate mask GTT spike so Patch C is closed.
  Next actionable: task 6 gate-on KLD table now that run.py env inheritance is
  fixed and streaming perplexity is on `tools/kld-stream` (`run.py k/logits
  --ub`), then serving §4 (`-kvu` matrix + Gemma4 E4B load check),
  upstreamables §8 (clamping audit first), model experiments §9, misc §10
  (iter18 BF16 deferred by owner until manual override).
- **Bench refresh:** published `cfg1215r5` is pre-A1b baseline; next
  `run.py suite` refresh measures the 3-gate shipped config and updates
  `BENCHMARKS.md`, `README.md` headline and charts (fresh `--suffix`).

## Trees

| tree | role |
|---|---|
| `$BENCH_SRC/llama-fork-dual` | prior measured tree — `tools/kld-stream` at `fca76e14b` on `iter16-a1b` `89504443d`; old base `7b923e60a`, kept for iterative work; current release build is `build-igpu` below |
| `/var/home/fine/gitclones/igpu-build` → `build-igpu/bin` | **current igpu source/build** — tag `igpu-20261217` (`3bbb570ad9`), base upstream `98c03e148c` + 9 patches + CI workflow; dual Vulkan+HIP gfx1152; single-backend release baselines `build-igpu-vk`, `build-igpu-hip` |
| `$BENCH_SRC/llama-upstream-dual` | stock reference — clean detached `98c03e148c`, dual build 2026-12-16 22:00 IST |
| `$BENCH_SRC/llama-igpu` | local igpu worktree checked out at tag `igpu-20261217` (`3bbb570ad9`, branch `igpu`); canonical measured release build is `build-igpu/bin` above |
| `/var/home/fine/llama-swap/pr-worktrees/llama-pr-perplexity` | upstream PR worktree — branch `pr/perplexity-stream` at `ef35ec7d8` on current master `7b923e60a`; pushed to `origin` fork; PR https://github.com/ggml-org/llama.cpp/pull/34900 open; CPU build rc 0; drafts `/var/home/fine/llama-swap/pr-drafts/pr-perplexity-{body,issue}.md` |
| `/var/home/fine/llama-swap/pr-worktrees/llama-pr-mmvq-fq` | `_fq` fork branch worktree — `pr/mmvq-fq-rdna35` at `7d1bce3b3` on master `864f14b86`; cleanly rebased; pushed to `origin` fork; review accepted; tests/re-gate deferred (upstreamability backburner; no PR) |
| `$BENCH_SRC/llama-strix` | `halo-box/strix-llama.cpp` — source of `_fq` and chunked GDN |

## Traps worth carrying into a fresh context

- **Never export sampling temperature as env `TEMP`.** llama-swap config env
  keys are passed straight to `llama-server`; `TEMP` is a standard temp-dir
  variable for libstdc++/ROCm/libLLVM and causes HIP `out of memory` during
  model load / mmproj stream creation. Use `SAMPLING_TEMP` (wrapper maps it to
  `--temp` and unsets `TEMP` before launch). `llama-swap` wrapper config is
  machine-local (`/var/home/fine/llama-swap/{config/config.yaml,llama-slot-wrapper.sh}`).
- **The ROCm bundle must not contain build libraries.** We removed stale
  `libmtmd.so.1` and added `libmtmd` to `rocm_closure.py` DENY; `LD_LIBRARY_PATH`
  shadows `$ORIGIN` (see also the existing libggml/libllama trap).
- **`--fit on` is a warning-level no-op with `-ot`, and sysfs GTT is ground
  truth.** All serving profiles pass `-ot per_layer_token_embd=CPU`; fit
  aborts on user `tensor_buft_overrides` and the server continues with
  hand-sized `-c`. `hipMemGetInfo` does see cross-process GTT here but runs
  ~48–221 MiB optimistic vs sysfs under load, so check `mem_info_gtt_used`.
  Fit without `-ot`/`-c` is accurate (+5.6 MiB incremental on Qwen4); external
  Gemma draft fit measurement falls back without draft (`ctx_other`). Evidence
  `bench/results/LLAMA-SWAP-FIT-2026-12-15.md`.

- A trace's per-token numbers must come from decode-only bins: summing a whole
  `tg` trace includes the depth-fill prefill and inflates per-token costs ~20×.
- `ppl --ub 1` on stock/upstream builds is **not** exempt from the full-vocab
  logits buffer: `n_ctx > n_batch` reserves `n_ctx × n_vocab × 4` (11.4 GiB at
  12,288; only the last half rows written, ~5.7 GiB), 16K OOMs. Branch
  `tools/kld-stream` (`fca76e14b`) streams per batch and lifts the cap (PPL
  identical, logits byte-identical at ub64).
- The engram/PLE is lazy mmap (`TENSOR_READ_LAZY`), not resident RAM; `-ot …=CPU`
  is ignored for it.
- A gate that is "off by default" still compiles: check `test-backend-ops` at
  both gate values. A runtime `if (gate)` branch in a hot kernel can change
  codegen even when off — iter15 step 3 raised gate-0 VGPR 176→232; verify
  gate-off in the trace VGPR/Scratch, prefer `if constexpr`/separate
  instantiation.
- **Perplexity probe-log trap:** `llama-perplexity` default verbosity prints
  `resolve_fused_ops` failure `W` lines but not the success `INFO` line
  (`... enabled`); on-arm confirmation uses absence of mismatch/disabled
  warnings plus changed numerics or `run.py server --lv 4`.
- **Sysfs GTT sampler trap:** `mem_info_gtt_used` frees driver memory lazily
  after a process exits; rapid back-to-back mmproj runs showed baseline shifts
  (115.7 → 259.8 → 384.3 MiB in r6/r7, `MEMORY-EVIDENCE-2026-12-16.md`), so
  read the 0.1 s samples / verify baseline and prefer spaced runs. `tail_median`
  includes process teardown; server `--hold-s 10 --lv 4` gives clean
  post-load/post-request plateaus and buffer breakdown lines (default server
  verbosity 3 hides `load_tensors`/`kv_cache` INFO lines).
- `run.py suite` runs with each build's `env` from `suite.json`; `suite.json`
  now puts the three decode gates (`GGML_CUDA_MMVQ_FQ=2`,
  `GGML_CUDA_FA_SPARSE_QUANT_KV=1`, `LLAMA_IDX_K_RAW=1`) on `ours-hip` so
  future suite refreshes measure the gates-on shipped config; decode depths
  are now 0/16K/64K/128K (8K dropped to align with prefill ticks). The
  published `cfg1215r5` HIP decode rows are the earlier two-gate shipped arm
  `cfg1215r5-ship-tg128-*` (8K row; archived plan `bench/suite.cfg1215r5.json`).
- Free models (`opencode/*-free`, `openrouter` free, Copilot `auto`) are for
  mechanical work only — never a measurement, never a review that must find a
  defect.
