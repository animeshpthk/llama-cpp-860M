# HANDOFF — current state

Updated **2026-12-11 10:50 IST**. Entry point after a context compaction. Read
this first, then the sections below, `docs/VK-TUNING-HANDOVER.md` and
`HANDOVER.md` (project results and history).

## CURRENT STATE (read first)

- **Open PR #34371**: https://github.com/ggml-org/llama.cpp/pull/34371
  `vulkan: add dequant+transpose fast path for Q5_1/Q5_0/Q4_1/IQ4_NL KV cache`.
  Open, MERGEABLE, blocked pending checks/review, maintainer edits allowed.
  Base `master` `d3178706c4`; head `animeshpthk:kv/fastpath` `c10119e4e5`;
  7 files +160/-15.
- **KV PR evidence:** 64K interleaved pp512 q5_1 106.6 -> 174.6 (+63.9%),
  q4_1 107.4 -> 183.0 (+70.4%), q5_0 100.9 -> 176.4 (+74.9%), iq4_nl
  103.4 -> 177.1 (+71.3%); q8_0 anchor +3.5%. Gemma hd=512 32K: q5_1 +8.7%,
  iq4_nl -1.4%. KLD means around the floor 0.0114: q5_1 0.0126/0.0091,
  q4_1 0.0135, q5_0 0.0095, iq4_nl 0.0120; controls 0. FLASH_ATTN_EXT
  6155/6155. PR body `results/pr-body-kvfast.md`; raw `results/kvfast-raw-dump.txt`.
- **Indexer BT=32 is dead**: #33937 merged (`88405c1af`) and rewrote the shader
  with the 1D k_tile; the 64K gain collapsed to +1.1% and 128K to +0.1%. No PR
  opened; the dead `pr/indexer-bt32` branch and worktrees are removed. Old SHAs
  (b60c864df, 34d59bc3f, d48091ad3, 3339e85ce, bfb16e51c7) are historical.
- **Branches (minimal set, cleaned 2026-12-11):**
  - `master` `d3178706c4` — upstream, tracked 1:1.
  - `main` `d699475c1c` — docs + harness, rebased onto master.
  - `kv/fastpath` `c10119e4e5` — PR #34371.
  - `sparse-prefill` `c0353ffc9d` — one commit off master (kernel gate + test).
  - `igpu` `63dea6ee9` — master + KV PR + sparse; the local run/base branch.
  - `vk/tune4` `63dea6ee9` — tuning branch off `igpu` (iteration 4).
  `igpu/core`, `igpu/full`, `vk-tune` and the redundant `base` branch are
  deleted; local-only `backup/*` tags preserve them. Worktrees: `llama-igpu`
  (base), `llama-tune4` (tuning), `llama-kvfast` (PR), `llama-sparse`,
  `llama-pr-base` (detached control at `d3178706c4`).
- **Bench stack (2026-12-11):** throughput is `llama-bench` pp512/tg128;
  KLD/PPL is `llama-perplexity` via `kld_upstream.sh`; `llama-server` is only a
  `/health` startup smoke. The tester runbook is `run_tuning_evidence.sh` v2
  (old server runner archived at `archive/run_tuning_evidence-server.sh`).
- **KLD cap:** full-vocab `--save-all-logits` holds `n_ctx * n_vocab * 4` f32
  bytes; on this 30 GiB host with the 19 GiB backbone the practical cap is ~4K
  (512 = 0.47 GiB, 4096 = 4.1 GiB, 8192 = 8.1 GiB borderline, 16384 = 15.2 GiB
  OOM). The sparse gate needs 12,306 KV at the default ratio, so 512/4K/8K do
  not fire it. The 16K sparse path is covered by PPL equality + sparse FA cases;
  a forced sparse KLD is `GGML_VK_FA_SPARSE_PREFILL_RATIO=1 --ctx 4096
  --chunks 1` on both arms (numerics-only, not the production shape).
- **Models:** renamed to the real split scheme
  `Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf` (backbone) and
  `-00002-of-00002.gguf` (engram); `--ple` is gone from `config.yaml`,
  `models.ini`, `kld_upstream.sh`, and `prefill_ab.py`.
- **Skills:** `vk-tuning-loop`, `vk-pr-gate` in `~/.config/opencode/skills`.
  The target repo's `skills/code-review/SKILL.md` is a hard pre-PR gate on the
  committed tip.
- **Next:** iteration 4 FA loop on `vk/tune4`; rapid 8K/16K first, then
  64K/128K. Then dense q8_0/q5_K path selection, MoE structural. Watch #34371
  CI/review.
- **Host/model:** 860M gfx1152, 8 CU, UMA 22.35 GiB GTT, 30 GiB RAM, secureblue
  Fedora 45, kernel 7.3.6, RADV Mesa 26.2.8. Qwen4 IQ4_XS 19.11 GiB + Q8_0
  engram (39.36 GiB combined); Gemma4 QAT 13.27 GiB (Q4_0 tensors, hd=512).

## Project state

- **Base `f7c9e791e`.** `master` tracks upstream 1:1 (schedule + a push-to-`main`
  fallback, because the fork schedule was not firing).
- **Branches (2026-12-11 cleanup):** `main` `d699475c1c` (harness, docs, rebased
  onto master); `master` `d3178706c4` (upstream); `kv/fastpath` `c10119e4e5`
  (PR #34371); `sparse-prefill` `c0353ffc9d` (one commit off master); `igpu`
  `63dea6ee9` (master + KV PR + sparse); `vk/tune4` (tuning off `igpu`). The old
  `igpu/core` (`e3957a1be`), `igpu/full` (`a45768ad5`) and `vk-tune`
  (`cba4a8360`) branches are deleted and preserved only by local `backup/*` tags.
- The sparse patch applies independently to current master and is the only
  locally carried kernel patch; there is no upstream PR for it yet.
- **Comments posted, no replies yet:**
  - #33836: https://github.com/ggml-org/llama.cpp/issues/33836#issuecomment-7573085436
  - #30738: https://github.com/ggml-org/llama.cpp/pull/30738#issuecomment-7573464009
- **#33412 rejected:** +2.4% prefill at 64K and +2.4% decode, but -0.5% at 128K
  and KLD mean 0.0125 (max 0.42, top-p 97.94%), above the 0.0114 re-batching
  floor. Do not start from it.
- **Model:** Qwen4-35B-A3B IQ4_XS. 40 used layers, 10 full-attention and 30 GDN
  (1:3); block 40 is MTP and is not executed. `block_count=41`,
  `nextn_predict_layers=1`.
- **Quality gate:** `kld_upstream.sh`. Control (same binary) mean 0, max 4.3e-5,
  top-p 100%, PPL 1.992636; re-batching floor mean 0.011436, max 0.465,
  top-p 97.549%. Stock balanced, `power_dpm=auto`. No power tuning in the repo.

## Tuning history (iterations 1-3, historical)

- **Writer subagent:** idle. Iteration 2 (MoE stream) is **rejected**; the tree
  is clean at `66a923970`, the experiment diff is saved as
  `results/vk-tune2-narrow-tile-rejected.diff`, and the record is
  `results/vk-tune2-summary.txt`. The four-role loop starts at iteration 3.
- Worktree: `src/llama-vk-tune` was removed in the 2026-12-11 cleanup (rebuild
  from the local `backup/vk-tune` tag if ever needed). The old A/B baseline was
  the local keeper build; "keeper" is just the name of the local run branch and
  nothing is archived.
- **Iteration 1** (`66a923970`): MMQ `MUL_MAT_ID` dead-row skip. MoE gate_up
  -11.2% per op (single-op -14.0%), q4_K down -2.4% (single-op -11.0%),
  end-to-end +0.5% (noise), GPU time -1.2%, KLD control-identical, 1518/1518
  tests. Generic, memory-only, no dispatch change.
- **Iteration 2 (rejected, no code):** the 64-byte-burst hypothesis is
  falsified — `amdgpu_top` shows the MoE op reads each weight byte exactly once
  (~36 GB/s duty-corrected vs 29.8 GB/s required), and time tracks unpack cost,
  not bytes. The narrow-BN tile (BM=128, BN=32/64, own `BK_STEP`) was built and
  is numerically inert, but on the server BN=32 loses 12-14% and BN=64 is
  -4.1% on gate_up / +6.6% on down: a wash below the ~1.5% resolution. MoE tile
  tuning is **plateaued**; further gain needs K-parallel/persistent workgroups
  or a matvec-style row streamer.
- **Iteration 3 plan (`results/TUNING-PLAN-iter3.md`):** indexer is 79% of the
  target deficit. Corrected shape: n_kv = ctx/4 = 16,896 pooled blocks (not
  65,536), head dim 128, n_heads 4, n_tokens 512; K is **f32** because
  `ggml_get_rows` materialises the pooled q8_0 cache as f32 (512 B/key), so the
  indexer moves 606 MB/call, 554 MB of it K, at 21.9 GB/s (21% of 105) =
  4.8x off the 5.77 ms roofline. Primary change: **BT 8 -> 32** token tile
  (two pipelines, BT=8 kept for n_tokens < 32), which cuts K 4x and raises ILP
  4x; bit-identical per-(key,token) accumulation, so KLD must be
  control-identical. Expected 50-70% op-level, +5-8% end-to-end at 64K.
  TOP_K (42 ms/block) and TOP_K_MASK (15 ms) are next, not this iteration.
- **Iteration 3 (committed `vk-tune` `c1b7e7377`):** BT=32 token tile for
  LIGHTNING_INDEXER, BT=8 kept for `n_tokens < 32`. 64K prefill 240.4 -> 257.7
  t/s (**+7.2%**), 128K 202.9 -> 225.1 (**+10.9%**), decode 18.91 -> 18.90
  (flat; one base outlier). Isolated op at kv=1088: 3470 -> 1433 us
  (**-58.7%**); server per-op total 18.79 -> 9.81 s (-47.8%), share 7.7 -> 4.0%.
  KLD control-identical at ctx 512 (mean 0, max 4.3e-5, top-p 100%) and at the
  partial-tile ctx 2148 (mean 0, max 5.7e-5 = same-binary control). Tests
  LIGHTNING_INDEXER 264/264, TOP_K 534/534, TOP_K_MASK 38/38. Gemma4/Groot
  regression: no change (they do not build the op; their small prefill gain is
  the iteration-1 MMQ change). Reviewer ACCEPT (`results/TUNING-VERDICT-iter3.md`).
- **Model facts for the PR (GGUF is the source of truth):** `gguf_meta.py` +
  `results/model-inventory.txt`. Unsloth Qwen4-35B-A3B IQ4_XS backbone (dynamic mix) + a separate Q8_0 engram file: 19.11 GiB, 911 tensors,
  35.896 G elems; mix IQ4_XS 10.62 GiB / Q4_K 5.62 / Q5_K 1.36 / Q8_0 0.82 /
  Q6_K 0.52; `general.file_type=30` says BF16 and is NOT descriptive (dynamic
  quant), the tensor mix is authoritative. 41 blocks, 256 experts/8 active,
  indexer 4 heads x 128, top_k 2048. Engram file: Q8_0, 20.27 GiB, 1 tensor
  (`--ple`). Unsloth Gemma4-26B-A4B QAT Q4_K_XL: 13.27 GiB, 658 tensors, Q4_0
  13.21 GiB + F32; `general.file_type=2` (MOSTLY_Q4_0), header 'smart Q4_0,
  QAT-lossless', arch gemma4. Groot is dropped from the
  regression (one-off Qwen3.5-MoE reap, no indexer); Gemma is the regression
  model. The regression runbook now dumps the tested model's GGUF metadata.
- **Upstream merge:** #33937 merged as `88405c1af`; master is now `7de1119fa`.
  The change is ported onto it: branch `b60c864df`, BT=8/32 emitted for both the
  fp16 and fp32 shaders, per-element-size shmem gate, no `!device->fp16` reject.
  Tests 456/456. The old evidence is stale; a fresh llama-bench + KLD pass is
  running as tag `pr2` on `7de1119fa` vs `b60c864df`.
- **DECISION: do not open the BT=32 PR.** After #33937's 1D k_tile, the
  isolated op is 948.8 -> 924.4 us (median, **-2.6%**, inside the 884-958 us
  run spread), 64K is +1.1%, the 128K base repeat is 144.88 vs 145.02
  (**+0.1%**), decode -0.2%. The indexer share is 2.6% of the 64K block.
  #33937 solved the bottleneck; the tile is no longer worth a PR. Keep
  `b60c864df` as a record only; do not use the PR draft.
- **Attribution after #33937 (base):** FA 24.4% at 5.79 TF, q8_0 12.5% at
  3.04 TF, MoE gate_up 12.2%, dense q5_K 11.3% at 3.76 TF, MoE down 7.2%,
  GDN 5.2%, indexer 2.6%. Next target is FA, then the dense q8_0/q5_K path
  selection, then the MoE structural change.
- **Post-#33937 evidence (`pr2`):** 64K 175.01 -> 176.96 (**+1.1%**),
  128K 136.48 (base noisy ±9.26) -> 145.02 (+6.3% unconfirmed), decode
  20.22 -> 20.18 (-0.2%). KLD 512 and 2148 control-identical (max 4.6e-5 /
  5.6e-5). The BT=32 64K win collapsed after #33937's 1D k_tile. Attribution
  on both arms, isolated-op check and a 128K base repeat are running; if the
  indexer share is now small, the PR may not be worth opening.
- **No direct competitor:** a file scan of 400 open PRs found no open PR touching
  `vulkan-shaders/lightning_indexer.comp`; #33993 is CUDA, #33873 is model-level.
- **PR branch:** `pr/indexer-bt32` at `34d59bc3f4` (based on master `758aae5ae`),
  5 files +46/-12, `Assisted-by: DeepSeek V4.1 Flash 1017`, pushed to the fork.
  Not opened.
- **Code-review skill fixes:** shared-memory gate (`supports_op` requires the
  8-token size, dispatch falls back to 8 if 32 does not fit), tests merged into
  one loop with nb=9/31/32/33/63, explicit BT=8 in the generator, `BT <= WG_SIZE`
  guard, comments de-wrapped. Tests 456/456, OP 534, MASK 38. Shape slice:
  kv=4096 nb=33 -38.2%, nb=63 -59.1%, kv=1 nb=512 -54.7% (all q8_0).
- **PR evidence on stock master (no sparse-prefill patch), all llama-bench:**
  64K pp512@d65536 168.07 -> 180.02 (**+7.1%**), 128K pp512@d131072
  129.97 -> 141.40 (**+8.8%**), decode tg128@d65536 18.77 -> 18.79 (+0.1%),
  isolated op 3472 -> 1424 us (-59%). llama-bench loads the two-part GGUF when
  the parts are named -0000N-of-0000M and `-lzm on` (never load it resident:
  it OOMs the session; use a 26 GiB systemd scope). KLD -c 512 control-identical (mean 0, max 4.6e-5,
  top-p 100%); backend suite 2/2 passed; indexer share 11.8 -> 3.7%.
  Gemma4 regression: prefill 425.9 vs 419.9 (one test outlier; first pair
  -0.7%), decode 32.67 vs 32.82 (+0.5%) -> no real change.
- **PR remaining:** isolated op perf on both master binaries
  (`results/pr-op-perf.txt`), rebuild `test-backend-ops` after the test reflow
  and rerun the 3 op tests, then fill the bench table in
  `/tmp/opencode/pr-body-draft.md`. No PR opened without approval.
- **KV-extension decision pending a real baseline:** `run_kv_sweep.sh` is ready.
  Run on the master base (has transpose for q8_0/q4_0 only):
  `BIN=src/llama-pr-base/build/bin/llama-server TAG=kvbase bash run_kv_sweep.sh`
  -> 64K prefill + decode for q8_0/q4_0/q5_1/iq4_nl/q4_1, same binary. If the
  generic types are materially slower there, the non-Q4_0 fast path is a real
  simple PR; if not, it is a GCN1-class win only. Do not reuse the older KV
  matrices as a no-patch baseline (they were run with the patch set in).
- **A/B builds (both 758aae5ae):** base `src/llama-pr-base/build/bin`
  (`build 13169`, commit 758aae5ae), test `src/llama-pr-master/build/bin`
  (`build 13170`, branch 60bc60b14). Tester
  `ses_da06c7fe8ffem5QxnWqH0vIOKa` is running `TAG=pr-master DEEP=1` plus the
  Gemma-only regression.
- **Master moved between the build and the run:** d521ac526 -> 758aae5ae
  (13 commits, including #30738 merged and #32585 FA round-robin split-K, plus
  several Vulkan changes). The first A/B was stopped and discarded; the branch
  rebased cleanly. BASE arm built (rc 0) in `src/llama-pr-base/build`; the
  TEST arm is rebuilding in `src/llama-pr-master/build`, then the tester
  (`TAG=pr-master DEEP=1`) and the Gemma-only regression. The PR numbers must
  come from this pair.
- **FA correction:** FA is **53-66%** of the 12.3 FP16 roofline time-weighted
  (median 59%/47%, deepest dense 67%), not 87%; the 87% was the old 4-token
  last block (10.7/12.3). FA is back in scope: the fork already has UMA/
  FA2-style tuning (`double_block_rows` on UMA RDNA3, `flip` for f16 KV,
  16-col blocks at hsk>=256, split-K/interleave, f16acc), so the first move is a
  sweep of those knobs on the 512x67k q8_0 shape, not a port.
- **Corrected attribution, 64K prefill, median block (36 blocks):**

| op | share | achieved |
|---|---:|---:|
| `FLASH_ATTN_EXT` | 20.3% | 13.3 TFLOPS (87% FP16) |
| `LIGHTNING_INDEXER` | 11.8% | |
| MoE gate_up (`MUL_MAT_ID iq4_xs`) | 11.1% | 3.04 TFLOPS |
| dense `MUL_MAT q5_K` | 9.8% | 3.5 TFLOPS |
| MoE down (`MUL_MAT_ID q4_K`) | 6.6% | 2.57 TFLOPS |
| `GATED_DELTA_NET` | 4.8% | |

  MoE is **17.7%**, bandwidth-bound: 142.6/151.0 MB per op at 56.8/46.3 GB/s
  (128 peak). It is not 1.5% of int8.
- **Decode 64K:** `MUL_MAT_VEC q8_0` 19.9% (142 GFLOPS/s), `q6_K` 16.5% (166),
  `q5_K` 10.7% (268), indexer 8.5%, get_rows 8.1%, MoE 13.7%, FA 2.9% at 7,038.
- **Sparse vs dense prefill:** FA 19.1% at 7.26 TFLOPS vs 22.5% at 5.75. Sparse
  reduces the FA cost; the matvec/MoE class stays the bottleneck.
- **Parser trap:** the last `GGML_VK_PERF_LOGGER` block is the final health/decode
  step. `parse_vk_perf.py` now groups by op type, aggregates the prefill blocks
  and uses the median block; the last block is used for decode only.
  `plot_results.py` writes `results/report.html` (inline SVG, no matplotlib).
- **Target order:** 1) MoE stream efficiency (narrow-BN ID tile `BM=128, BN=32,
  BK_STEP=4` when `rows_per_expert <= 32`; needs its own pipeline); 2)
  `LIGHTNING_INDEXER` + `TOP_K` (14%, growing); 3) dense `q5_K` (9.8%, 14% int8);
  FA out at 87% of peak.
- **Projection:** 15-30% prefill (1.15-1.3x), 20-30% decode. Fusion is a
  second-order 5-10% (MoE FFN, indexer/top_k memory-only; the `#33412` epilogue
  is rejected). The first iteration's op-level 11% is real; the end-to-end is
  small because the op is 11% of prefill.

## Skills (persistent loop)

- `vk-tuning-loop` and `vk-pr-gate` live in
  `~/.config/opencode/skills/<id>/SKILL.md` and are loaded as OpenCode skills.
  Load `vk-tuning-loop` at the start of every tuning iteration and `vk-pr-gate`
  before any upstream PR. They reference this file and
  `docs/TUNING-ROLES.md` as the source of truth.

## Pre-PR gate

Every PR must pass the target repo's `skills/code-review/SKILL.md` on the
committed tip, with matching evidence, before opening. Fix all blocking and
should-fix findings and rerun. This gate caught #33937 and killed the indexer
tile PR; keep using it.

## Plan / implement / review / test loop

Four fresh contexts, file handoff, one GPU owner. Planner (high effort) reads
the handover and attribution, writes `TUNING-PLAN-<iter>.md`; implementer (high)
writes the diff and builds; reviewer (high) checks the plan and diff, writes
`TUNING-VERDICT-<iter>.md`; tester (reasoning off/low) runs the scripted A/B,
KLD and tests, writes `TUNING-EVIDENCE-<iter>.md`, and does no analysis. Loop:
plan -> implement -> review -> test -> plan. Only the tester touches the GPU.
An iteration is committed only after the reviewer accepts and the tester's
evidence matches the plan's accept criteria.

Transitions are a state machine, not a chain: **implement -> plan** when the
work invalidates the plan (hypothesis falsified, mechanism unbuildable, win
below resolution), **review -> implement** on revise, **review -> plan** on
reject, **review -> test** only on accept, **test -> plan** always. Never skip
a state; testing an unaccepted diff burns the one GPU owner.

- Role prompts and artifact contract: `docs/TUNING-ROLES.md`.
- Tester runbook: `run_tuning_evidence.sh` (refuses non-stock profile, port
  18080 in use, or any other bench/gate process). Run it as:
  `BASE_BIN=src/llama-keeper-f7/build-keeper/bin/llama-server
  TEST_BIN=src/llama-vk-tune/build/bin/llama-server TAG=iterN [DEEP=1]
  [OP=MUL_MAT_ID] bash run_tuning_evidence.sh`
- Effort: planner/implementer/reviewer high; tester the lowest reasoning
  variant (`#low` on this provider), prompt forbids analysis.

### Spawning the roles (post-compaction)

Each is a `subagent` call with `agent: "general"`, fresh context, and the prompt
must restate the constraints (stock config, no model-shape hardcoding, no PRs or
comments, KLD gate, one GPU owner):

1. Planner: "Read `HANDOFF.md`, `docs/VK-TUNING-HANDOVER.md`,
   `results/vulkan-attribution*.txt` and the last evidence/verdict. Write
   `results/TUNING-PLAN-<iter>.md` per `docs/TUNING-ROLES.md`. Do not code or
   bench."
2. Implementer: "Implement `results/TUNING-PLAN-<iter>.md` in
   `src/llama-vk-tune`, build, run `test-backend-ops test -o <op>`, report the
   diff and binary path. Do not bench."
3. Reviewer: "Review the plan and the diff per `docs/TUNING-ROLES.md`. Write
   `results/TUNING-VERDICT-<iter>.md`. Do not code or bench."
4. Tester (`#low`): "Run the runbook exactly; do not analyse. Report exit codes
   and artifact paths." Only after it reports do we commit the iteration.

Do not run 1-4 concurrently with the writer; the tester requires an idle GPU.

## Instruments

- Rootless: `amdgpu_top` (DRAM, queue, clocks, power, throttle), `radeontop`
  (steambox `extra`), `vulkaninfo` (steambox, installed), `RADV_DEBUG`.
- `umr`: Arch AUR/source, needs `/sys/kernel/debug` or `/dev/mem`. Debugfs is not
  mounted, `perf_event_paranoid=3`, and distrobox is rootless, so it cannot read
  the host GPU registers. RGP is GPUOpen tarball/AUR; RADV/GPA support is the
  open question; check `VK_AMD_gpa_interface` with `vulkaninfo` when idle.
  Per-CU occupancy requires host root (mount debugfs, run `umr`/RGP on the host).

## Gotchas

- **The last perf block is not the prefill.** Use the median/aggregate; the
  parser fix is in `main` `f5d12bb36`.
- **Rank by the right roofline.** Matvec and the MoE expert stream are
  bandwidth-bound; the FA and the dense GEMMs are compute-bound. The FA is at
  87% of FP16 and out of scope.
- **Stock config only.** No power-profile changes; the personal tuning discussion
  is not in the repo.
- **Do not build during a benchmark arm**, and do not run GPU benches while the
  writer subagent is active.
- **`sync-master` schedule was not firing**; the push-to-`main` trigger is the
  fallback.
- **The custom KLD harness is archived** (`archive/kld-custom/`); the only gate is
  upstream `llama-perplexity --kl-divergence` via `kld_upstream.sh`.

## KV fast-path PR (open)

- **PR #34371**: https://github.com/ggml-org/llama.cpp/pull/34371
  `vulkan: add dequant+transpose fast path for Q5_1/Q5_0/Q4_1/IQ4_NL KV cache`.
  Open, MERGEABLE, maintainer edits allowed, base `master` d3178706c4, head
  `animeshpthk:kv/fastpath` `c10119e4e5` (7 files +160/-15). CI labeler jobs
  passed; the rest are queued/running.
- **Branches freshened:** fork `master` is d3178706c4; the dead
  `pr/indexer-bt32` branch and its worktree are gone, `llama-keeper-pr33412`
  and `llama-pr33412` removed, `git worktree prune` done. Remaining worktrees:
  `llama-base-f7`, `llama-keeper-f7`, `llama-kvfast` (PR), `llama-pr-base`
  (master arm), `llama-vk-tune`.
- **Still to decide:** `vk-tune` (docs + iteration-1 MMQ on old igpu/full) and
  `igpu/core`/`igpu/full` (base f7; #30738/#32585/#33007 now upstream, so a
  fresh sparse-prefill branch off current master, not a blind rebase).
- Next tuning loop: FA (24.4% at ~47% FP16), then dense q8_0/q5_K path
  selection, then the structural MoE change.

## KV fast-path loop (active)

- **Master moved:** `757b728aa` -> `d3178706c4` (11 commits). Only #33779
  (scalar FA narrow KV) touched our paths: `ggml-vulkan.cpp` +3 and
  `tests/test-backend-ops.cpp` +12; no conflict. KV branch rebased to
  `efea217ec`. Both arms are rebuilding at `d3178706c4`; a short FA test +
  interleaved A/B + KLD re-run follows. #30665 (scratch planner) is still open
  but stale (Oct 23); it moves the selection function, not the registration.
  #30738 is merged, so the floor-level KLD trade is accepted as precedent.
- **Evidence at d3178706c4** (branch `efea217ec`, rebased clean over #33779).
  64K interleaved pp512: q5_1 106.6 -> 174.6 (+63.9%), q4_1 107.4 -> 183.0
  (+70.4%), q5_0 100.9 -> 176.4 (+74.9%), iq4_nl 103.4 -> 177.1 (+71.3%);
  q8_0 anchors 174.6/180.8 (+3.5% drift). Gemma hd=512 32K: q5_1 +8.7%,
  iq4_nl -1.4% (within noise); the old +26% was pre-#33779 and is stale.
  KLD q5_1 identical at d317: mean 0.0126 (512), 0.0091 (2148), top-p
  97.3-97.9%, controls 0. KLD for q4_1/q5_0/iq4_nl is running. The f16 scratch
  rounds K/V, same trade as merged q8_0/q4_0. KLD for all four at -c 512:
  q5_1 0.0126, q4_1 0.0135, q5_0 0.0095, iq4_nl 0.0120; controls 0.
  Branch `kv/fastpath` pushed at `c10119e4e5` (base d3178706c4), 7 files
  +160/-15. Commit message and PR body corrected per the final gate (6155 tests,
  d317 numbers, neq1 gate, floor maxima, block layouts) and verified by the
  reviewer. FA log saved as results/kvfast-fa-test-bfb16e51c.log. PR body at
  /tmp/opencode/pr-body-kvfast.md and results/pr-body-kvfast.md. Ready to open
  on explicit approval. Ready to open
  on explicit approval; master may move again, re-check at open time.
- Plan: `results/TUNING-PLAN-kvfast.md`; implementer diff `results/kvfast.diff`
  in `src/llama-kvfast` (`kv/fastpath`, HEAD 757b728aa, uncommitted, 7 files
  +163/-15). Reviewer **ACCEPT** (`results/TUNING-VERDICT-kvfast.md`), with one
  required evidence check: Gemma4 head-size-512 layers with q5_1/iq4_nl at
  d0/d32768, because the plan's -ctk q8_0 control was already fast-pathed.
- R1 fixed: generator condition split to <=120 cols; rebuild rc 0,
  FLASH_ATTN_EXT 6151/6151.
- Base arm `src/llama-pr-base` and test both at 757b728aa. Tester
  `ses_d9f42789bffeCCsMSYkYWWmg11` is running the Gemma check, the Qwen4 64K
  A/B (q8_0 + four targets) and KLD with controls.
- Decision: if a type regresses on Gemma hd=512, drop it (SUBSET) and defer the
  head-size gate. If the A/B holds, commit, run `vk-pr-gate`, then open.

## Branch freshening (after the KV PR loop)

Do this only when no loop/worktree is active:

1. `git fetch https://github.com/ggml-org/llama.cpp.git master`; update the
   fork's `master` (sync service or push) to the current upstream SHA.
2. Delete the dead `pr/indexer-bt32` branch (local + remote) and its
   `src/llama-pr-master` worktree; keep a note of `b60c864df` in the archive.
3. Prune stale worktrees: `src/llama-keeper-pr33412` (rejected #33412) and any
   other unused ones; `git worktree prune`.
4. Keep `src/llama-pr-base` as the master arm and rebuild it at the new master.
5. Decide `vk-tune`: it is docs + iteration-1 MMQ on the old `igpu/full` base.
   Rebase the docs onto current master if the iteration-1 change is still
   wanted; otherwise park it as an archive.
6. Re-evaluate `igpu/core`/`igpu/full` (base f7c9e791e): #30738, #32585 and
   #33007 are now upstream, so the 7-patch set needs a fresh sparse-prefill
   branch off current master, not a blind rebase.
7. Re-run the code-review pre-PR gate on whatever is revived.

## Next actions

1. Implementer `ses_da0e1316affelBStgyyfG7RF9u` is building iteration 3 (BT=32
   indexer tile). When it reports: read `results/vk-tune3-bt32.diff` and its
   test evidence, then spawn the reviewer (high) with plan + diff. Reviewer
   accept -> tester (`#low`) with `TAG=iter3 DEEP=1 OP=LIGHTNING_INDEXER`;
   revise -> implementer; reject -> planner.
2. If the implementer returns implement -> plan (snag), re-plan the indexer
   with the measured blocker; do not start a different optimisation.
3. After the tester's evidence, planner re-ranks: indexer follow-up (q8_0 K
   stream, 4x fewer bytes) or TOP_K (2nd deficit, route k>=256 to radix select),
   then TOP_K_MASK, then dense q5_K.
4. Commit an iteration to `vk-tune` only after reviewer accept plus tester
   evidence matching the accept criteria.
5. RGP/umr only if host root becomes available; otherwise rely on the DRAM and
   op-level timings.
6. Watch #33836 and #30738 for replies; no PR without the user's approval.
