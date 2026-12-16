# Overnight run plan — 2026-12-16 21:07 → 2026-12-17 06:30 IST

Durable owner request / execution checklist (auto-compaction safe). Read this
with `bench/HANDOFF.md` and `CHECKLIST.md` after any compaction.

## Owner directive (2026-12-16, before sleeping)

After finishing/testing iter21, accept, reject or gate it; then **rebase `igpu`
to master and run the benchmark**. Benchmark **`pp2048`** (owner typed
"pp2046"; canonical shape is `pp2048`) and **`tg128` at depths
0 / 16K / 32K / 64K / 128K**. **Add Gemma-4 E4B to the mix**, and benchmark
**single-stream and multi-stream for Gemma**. Add all other gated benchmarks
and required checks, run overnight in one scheduled pass before **06:30
tomorrow (2026-12-17 06:30 IST)**. Figure it out, schedule it, run unattended.

Hard rules still apply: one GPU owner (tester subagent only, via
`bench/run.py`, sequential), no builds/CPU-heavy jobs during measurements,
no `BENCH_ALLOW_BUSY`, `gpu-first` active, 27G guard, clock checks, no upstream
comments/pushes without approval (PR #34900 open), no approximate attention
work reduction, no upstream PR/issue numbers in commit messages, commit docs
on `main` (never source patches on `main`).

## Step 1 — finish iter21 (in progress at 21:07)

- Plan `bench/results/TUNING-PLAN-iter21.md` (`head_dim=512` RDNA WMMA
  validation; prior art #30838 negative on RDNA4; bounded validation; env gate
  `GGML_CUDA_FA_WMMA_512` default off; worktree
  `/var/home/fine/llama-swap/bench/direct/src/llama-iter21`, branch
  `iter21-wmma-512` from `89504443d`).
- Implementer running (session may be interrupted by compaction; check
  worktree commit/status + binaries; build all three targets `test-backend-ops`,
  `llama-bench`, `llama-perplexity` in `build/bin`).
- Then fresh-context reviewer; if accept, tester Tier 1: full
  `FLASH_ATTN_EXT --test` both gates + decisive op perf `kv=33280,nb=512`
  off/on/on/off. Plan stops/rejects if WMMA gate not faster; if it passes,
  run KLD/PPL gates then Tier 2 matrix per plan.
- Outcome: **accept** → add patch to `patches/` + series + manifest (entry 10,
  agent note) and suite env; **reject** → delete worktree/branch, record
  evidence/HISTORY; **gate** → keep default-off and document/suite decision.
  Record raw verdict/evidence files and update CHECKLIST/HANDOFF/HISTORY.

## Step 2 — rebase igpu to latest upstream master

1. `git fetch upstream` in `llama-fork-dual`; capture new `upstream/master`
   sha and compare with current igpu base (`dc63455b8` = old base).
2. Update `bench/sync_upstream.sh` state if needed; verify every patch in
   `patches/series` (`patches/manifest.tsv`) still applies cleanly; if iter21
   accepted add its patch first.
3. Run `bench/igpu_update.sh` (dry run first, canonical dual build via
   `bench/build_igpu.sh`) in `llama-cpp-860M`; it creates scratch worktree
   `/var/home/fine/gitclones/igpu-build` and build `build-igpu/bin` (Vulkan +
   HIP gfx1152). Capture base sha, series count, binary `/bin` shas, CRITICAL:
   run release checklist `bench/tools/igpu_release.py` / single-vs-dual checks
   per `bench/docs/RELEASE-igpu.md` before any push.
4. Build matching upstream-master dual-backend reference
   (`llama-upstream-dual` updated/clean detached at same new base, canonical
   `build_igpu.sh` build) so suite compares same upstream base. Be aware
   builds are CPU-heavy: finish all builds before starting measurements; never
   build beside a measurement.
5. If release checks + benchmark pass and time permits, follow
   `RELEASE-igpu.md`: `igpu_update.sh --push` / tag `igpu-YYYYMMDD` with
   `TAG_NOTE` containing benchmark summary; update `llama-igpu` and HANDOFF
   Trees accordingly. Do not push anything upstream.

## Step 3 — overnight benchmark matrix (tester only, via `bench/run.py`)

All runs use q8_0 KV, `-fa on`, shipped gates on ours
(`GGML_CUDA_MMVQ_FQ=2 GGML_CUDA_FA_SPARSE_QUANT_KV=1 LLAMA_IDX_K_RAW=1`; plus
accepted iter21 gate if applicable), `-r 5`, `gpu-first`, 27G guard, raw runs
under `$BENCH_ROOT/results/runs/<new-tag>/`. Builds: ours = rebased igpu dual
build; upstream = same-base upstream dual build. Backends: ROCm0 + Vulkan0.
Models: Qwen4-35B-A3B UD-IQ4_XS (`BENCH_MODEL` default) and Gemma-4 E4B QAT
Q4_K_XL (`BENCH_MODEL=/var/home/fine/gitclones/llama.cpp/models/gemma-4-E4B-it-qat-UD-Q4_K_XL.gguf`).

Depths for both pp2048 and tg128: **0, 16384, 32768, 65536, 131072**
(5 depths; note 32K added vs old suite). Create plan JSONs (e.g.
`/tmp/opencode/suite_qwen_iter21.json`, `suite_gemma_iter21.json`) with both
ours/upstream × HIP/Vulkan builds and depths; run `bench/run.py suite` with
`--only prefill,tg` first (time-bounded), then quality/logits pairs separately
or included if budget allows. Run Qwen4 first (standard matrix), then Gemma.
Include `--gtt-trace` on high-depth if useful; monitor sclk/health; checkpoint
after every stage/tag; stop before 06:30 and record everything.

Quality/gated checks:
- Qwen4 full suite logits pairs as `bench/suite.json` (q8_0 control + cross
  backend + q4_0 context), or targeted same-binary controls if time-constrained.
- Gemma same-binary KLD/PPL gates (at least ctx512/chunks4, ctx1536/chunks1;
  `--batch 512 --ub 512`; control floor mean 0/max ~5e-5/top-p 100%) and
  Qwen control; record all raw lines.
- Full `test-backend-ops -o FLASH_ATTN_EXT --test` on both builds/backends if
  time; `bench/docs/METHOD.md` gates; decode PPL optional if cheap.
- Release checklist `bench/tools/igpu_release.py` single-vs-dual if not done.

Gemma single/multi-stream serving (after prefill/tg, or interleave to rest
GPU; server uses same run.py guard):
- Single: `bench/run.py server <tag> <gemma-server> --np 1 --ctx 16384 --pp
  512 --tg 128 --reps 3 --kv q8_0 --dev ROCm0 --cache-prompt --ignore-eos
  --prefix distinct` (plus shared if budget; compare with multi).
- Multi: same with `--np 4`, `--prefix distinct` and `--prefix shared`
  (kvu0); optionally `--kvu` arms if time. Run for ours and upstream if time
  permits; use existing `bench/results/SERVING-KVU-2026-12-16.md` commands/env
  and record per-stream vs aggregate, cold v warm, cache hits. Raw logs under
  `$BENCH_ROOT/results/runs/<tag>/`.

## Step 4 — docs/gates before 06:30

- Update `BENCHMARKS.md`, `README.md` headline tables, charts (`plot_depth.py`
  data + `--suffix` if depth set changed; Gemma chart if headlined),
  `bench/HANDOFF.md` Trees/state, `bench/docs/HISTORY.md`, `STACK.md`,
  `UPSTREAMED.md` if patches merged, `bench/suite.json` live env/gate states.
- Run `python3 bench/tools/check_docs.py`, `uvx ruff check bench`,
  `uvx ruff format --check bench` (if needed), `git diff --check`; commit/push
  `origin main`; never post upstream.
- Leave no GPU jobs/busy processes; verify `llama-swap` health and `gpu-first`.
- Mission deadline **2026-12-17 06:30 IST**; checkpoint partial results and
  report even if matrix cannot finish.


## Execution log (append-only)

- 21:40 iter21 rejected (WMMA-512 op gate 1.84x slower); worktree/branch
  deleted; evidence `TUNING-EVIDENCE-iter21.md`.
- 21:47 upstream master fetched: `98c03e148c` (igpu old base stale).
  `hip-gdn-chunk-rdna35.patch` test hunk conflicted with new upstream
  `type_qkv` field; resolved keeping both declarations + `max_nmse_err`,
  `patches/hip-gdn-chunk-rdna35.patch` updated; series applies clean (20
  commits incl CI workflow) in `/var/home/fine/gitclones/igpu-build`
  (branch `igpu-next`, HEAD after patches `5be683e03`).
- 21:48 dual builds running in background inside steambox:
  `build-igpu` (igpu master+9 patches) and `llama-upstream-dual/build`
  (stock `98c03e148c`). Logs:
  `$BENCH_ROOT/results/overnight-build-{igpu,upstream,summary}.log`.
- Prepared suite plans: `$BENCH_ROOT/results/overnight-suite-qwen.json`,
  `$BENCH_ROOT/results/overnight-suite-gemma.json` (depths
  0/16K/32K/64K/128K; ours-hip/ours-vk = build-igpu; upstream =
  llama-upstream-dual; Gemma logits q8_0 pairs + controls).

- 22:01 upstream `98c03e148c` dual build succeeded; igpu candidate first build
  failed compiling `mmvq-fq.cu` because upstream split `common.cuh` into
  `common-{arch,context,launch,reduce,fastdiv,math}.cuh`. Added the split
  includes to `mmvq-fq.cu` and updated `patches/hip-mmvq-fq-rdna35.patch`
  (new-file hunk 897 lines); incremental rebuild `build-igpu` succeeded 22:09
  (`llama-bench`, `llama-perplexity`, `llama-server`, `test-backend-ops` all
  rebuilt). Single-backend `build-igpu-vk`/`build-igpu-hip` builds for release
  checklist started 22:10 in background.
- 22:10 `patches/hip-gdn-chunk-rdna35.patch` updated clean apply; all 9 patches
  apply on `98c03e148c`; current candidate worktree `/var/home/fine/gitclones/igpu-build`
  branch `igpu-next` HEAD `5be683e03` + mmvq-fq include working edit pending
  propagation verification. No measurements started yet.

- 22:21 all builds done on upstream `98c03e148c`:
  - ours igpu: `/var/home/fine/gitclones/llama-cpp-860M/build-igpu/bin` (source
    `/var/home/fine/gitclones/igpu-build`, branch `igpu-next` HEAD `5be683e03`
    + working include fix now in `patches/hip-mmvq-fq-rdna35.patch`; binaries
    22:09)
  - upstream: `/var/home/fine/llama-swap/bench/direct/src/llama-upstream-dual/build/bin`
    (stock `98c03e148c`, binaries 22:00-22:01)
  - single-backend release-check baselines: `build-igpu-vk/bin` and
    `build-igpu-hip/bin` (22:16-22:21)
  - device check with bundle shows ROCm0 + Vulkan0.
- Next: tester subagent runs `overnight_driver.py` (logs
  `$BENCH_ROOT/results/overnight-progress.log`, per-stage
  `overnight-<stage>.log`, raw runs `$BENCH_ROOT/results/runs/ovn-*`).

- **04:45 final:** all done — release checklist PASS, `igpu` moved to tag
  `igpu-20261217` (`3bbb570ad9`) on upstream `98c03e148c`, charts/docs/
  BENCHMARKS/README refreshed and committed; evidence
  `bench/results/IGPU-REBASE-2026-12-17.md`,
  `bench/results/igpu-CHECKLIST-20261217.md`. Gemma HIP decode attribution:
  shipped gates not cause (off/on ±0.5 %), carried-code follow-up in CHECKLIST.
