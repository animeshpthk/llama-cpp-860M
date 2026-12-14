# CHECKLIST — scratchpad of open work

**Scratchpad, not a record.** Delete an item when it is done; durable facts,
decisions and numbers go to `HISTORY.md`, `HANDOFF.md`, `BENCHMARKS.md` or
`AGENTS.md` — never here. Reviewed at the end of every session.

Rules of the game: `AGENTS.md`. Canonical runners and measurement traps:
`bench/docs/METHOD.md`. Current state: `HANDOFF.md`. Full plan history:
`bench/docs/HISTORY.md`.

## 0. Matmul bottleneck: measured, and what is left

E1/E2/E4 ran 2026-12-14 (`results/DECODE-BUDGET-2026-12-14.md` has the tables):

- **Decode matvec is at the DRAM ceiling.** Op-level `MUL_MAT` n=1, m=4096,
  k=14336: iq4_xs 330 µs ≈ 100 GB/s, q5_K 91, q6_K 94, q8_0 88, f16 81 GB/s
  against the 102 GB/s measured ceiling. No bandwidth left; only the launch gap
  (iter12 `_fq`) and KV/attention remain.
- **Prefill is small-tile bound, not reuse bound.** Same kernel at n=8 = 1.19
  TFLOPS (42 GB/s), at n=512 = 5.77 TFLOPS (2.3× fp32 peak, WMMA is fine).
  Qwen4's MoE gives 512×8/256 = 16 rows per expert, i.e. the n=8–16 regime.
- **Raising ub does not help: it hurts.** `pp2048@16K`: 304.7 / 294.7 (controls)
  at `-ub 512`, 227.4 at `-ub 1024`, 241.5 at `-ub 2048`. Reuse hypothesis
  refuted.
- **WMMA on/off is a wash**: 64K 266.96/265.41 vs 275.38/266.42, `tg128`
  20.29/20.91 vs 20.25/20.36. Do not disable; the MMA choice is not the lever.

- [ ] **Next measurement: why does ub 1024 lose 25 %?** Per-kernel trace at
      `-ub 512` vs `-ub 1024` (pp2048 @16K, `run.py p`), bucketed by ubatch:
      which family grows, and does the MoE matmul (`ncols_dst=16` → 32) improve
      while attention/GDN/compute-buffer cost grows faster? That decides whether
      the prefill lever is the MoE tile regime or something ub-sensitive outside
      it.
- [ ] Then: fallback levers, in order — `_fq` (decode, iter12, planned),
      KV-conversion narrowing (3.9 % ceiling at 64K), nothing else above 3 %.

## 1. Decode stack + leave-one-out (after `_fq`)

`_fq` stage 2 measured +9.9/+10.6/+8.0 % at 8K/16K/64K (`tg128`, 3 rounds, same
binary). The residual decode budget at 16K: matvec 37 ms (bandwidth-bound,
irreducible), launch gaps ~3.9 ms, KV q8_0->f16 expansion ~1.9 ms, GDN ~1.4 ms,
norms ~0.4 ms, attention ~0.8 ms. Individually the survivors are ~1-3 %, i.e. at
the noise floor:

- [ ] extend `_fq` to Q8_0 at k = 4096 (declined today; stage 1 = 0 gain says the
      big Q8_0 calls are exactly the declined ones), ~+2-3 %;
- [ ] KV native read / convert selected rows only, ~+4-6 %;
- [ ] norm into the matvec prologue (strix `mmvq_kq_group_rms_norm_ok`), ~+1.3 %;
- [ ] rope/cpy/`k_bin_bcast` folded into consumers, ~+1-2 %.

Method: one binary, all gates on, then **one leave-one-out arm per candidate**
(N+1 arms, not N^2), 3 order-reversed rounds, `-r 5`, interleaved; keep a change
only if its marginal effect is >= 2x the paired sd with a stable sign. KLD per
numeric change, then the stack; bit-exact changes (`_fq`) need none.

**MTP: closed on cost/benefit, not on memory** (2026-12-14). The mechanics are
cheap — the draft context is filtered to the MTP block alone
(`llama-model.cpp:3502`: attention + indexer for `il >= n_layer`, no recurrent
state), so its KV is one layer (~8.9 MB at 16K, ~71 MB at 128K) and the head is 6
tensors / 8.7 MB. What kills it is the trade: the draft context still reserves
its full `n_ctx` out of the same pool, acceptance decays as context grows exactly
where long context matters, and in creative/novel text the draft+verify overhead
can *reduce* t/s. Speculation pays only while `acceptance x per-token cost < 1`,
and none of those three is acceptable here. Do not re-propose without a workload
that is short-context and highly repetitive.

## 2. Fusion as a technique, everywhere (prefill)

Map: `bench/results/FUSION-INVENTORY-2026-12-13.md`. One rule per patch, env
gate `GGML_CUDA_FUSE_<name>=0/1`, same-binary A/B at 16K + 64K + decode, KLD at
`-c 512`. Accept >= 2 % e2e or a decode win with no prefill loss.

Why this is the right lever: 16K prefill moves 38 GB/s of the 89 GB/s DRAM
ceiling (43 %), so it is instruction/launch bound, not bandwidth bound
(`results/MEMORY-BW-SOURCES-2026-12-13.md`).

- [ ] 2b. Norm + scalar folding: `rms_norm_f32` + `k_bin_bcast` into consumers.
- [ ] 2c. Producer-side quantization, **stage B only**: an emitter on
      `dsv4_hc_pre` (`mixed`, `ne0 = n_embd`, read directly by 4-5 matmuls per
      layer) writing one shared q8_1 copy. Stage A (upstream #34122, norm·w) was
      ported, measured and reverted: Qwen4 has no eligible edge
      (`results/Q8-PROD-QUANT-2026-12-14.md`). Needs its own plan; the emitter
      sits at the head of the layer chain, so it carries the §2a risk.
- [ ] 2d. f16->f32 conversion pairs (`convert_unary_cont_vec4`, 88 launches/ub).
- [ ] 2e. `cpy_scalar` / `mm_ids_helper<8>` bookkeeping. Low value.
- [ ] 2f. Does Vulkan need any of these rules? `fusion.cu` is CUDA/HIP only.

## 3. Decode tuning — after the collapse fix (7th patch)

HIP decode now reads 20.33 / 20.03 / 18.32 t/s at 8K/16K/64K against Vulkan's
21.28 / 20.92 / 19.18: a consistent 4-5 %, not the old 15 %/55 %.

**The residual is not attention.** At 16K a decode token is **82.5 % MMVQ (~555
single-row matvec launches), 6.1 % quantize, 1.7 % attention, 3.2 % everything
else** (`results/DECODE-BUDGET-2026-12-14.md`); the sparse tile is already the
decode kernel. Order the work 3a → 3b → 3c, with 3f/3e as fallbacks.

- [ ] 3a. `_fq` split: halve the type-8 matvec launches (28,420 -> 14,210).
- [ ] 3b. Grouped single-column matvecs sharing one activation read.
- [ ] 3c. Routed-expert fusion: gate+up+SiLU+reduce in one launch.
- [ ] 3d. Measure what #33868 and the GDN cache fusion already give us at decode
      before adding anything.
- [ ] 3f. The sparse tile is now the decode kernel; check whether `n_kv_max`
      (the selection size) and `V_cols_per_iter` leave throughput on the table at
      16K/64K, and whether the whole-cache f16 conversion can be narrowed to the
      selected rows (it is ~1 ms/token of the ~44 at 16K).
- [ ] 3e. Mine strix's decode commits (kept at `src/llama-strix`, branch
      `gfx1152-retune`): MoE decode fusion, grouped single-column matvecs, fused
      GDN decode chain, Qwen4 fixed-grid short-row matvec. Bisect by area on our
      base; their prefill is behind ours and does not transfer.

## 4. Upstreamable pieces -> one `pr/<name>` branch each — after decode

Only generic changes get a branch; device-specific tuning stays in the series.

| patch | class | action |
|---|---|---|
| `vulkan-fa-kv-dequant-transpose` | Vulkan-generic | #34371 open; needs 2 maintainer approvals + workflow approval. Do not push/comment. |
| `sparse-prefill` | Vulkan-generic gate | PR-able as a small host gate (issue #33836). |
| `hip-sparse-tile-rdna` | RDNA2/3/4 | tracked as PR #32741. |
| `hip-gdn-chunk-rdna35` | RDNA3.5 | PR-able (upstream chunked MMA is gated at >= 2048 tokens and skips `n_head == 4`). |
| `hip-iter7-gdn-nofuse` | HIP regression | test on another AMD part, then PR. |
| `hip-iter6-dsv4-hc-post` | model-family | stays local. |
| future fusion rules | depends | PR per rule only if model-agnostic. |

## 5. Maintenance & parked

- [ ] `sync_upstream.sh` weekly: merged -> retire from series+manifest, changed ->
      refresh, missing -> investigate.
- [ ] Track issue **#17726** (rocBLAS/hipBLASLt gfx1152 f32 GEMM); no local action.
- [ ] Prune worktrees/branches a doc does not reference (12 `src/llama-*` + arms).
- [ ] `results/logs/` is legacy; new runs go to `results/runs/<TAG>/`.
- [ ] `run.py p` silently succeeds on models without an indexer: `trace_bins.py`
      prints `no indexer calls: cannot cut ubatch bins`, `run.py` still exits 0
      and writes a header-only `trace-*.txt` (hit on `gemma4`/`qwen35moe`,
      2026-12-14). Make it fail loudly or fall back to gap-based binning.
- [ ] **iter5.5 Vulkan SoA gather** (never started): 272 B q8_0 row, SoA so `qs`
      is 16 B aligned; attacks gather *instruction* cost. Gate on its E0
      diagnostic (plain load instead of `dequantize4`) before writing anything.
- [ ] Residual ~3 pp of the depth loss; `top_k` radix (~1.8 % of 64K).
- [ ] llama-cpp-python: decided **against** binding (it tests its own vendored
      build). Revisit only if a test needs in-process tensors/logits.

## 6. Release duties

- [ ] Next tag on the next upstream move: `tools/igpu_release.py` ->
      `igpu_update.sh --push`, then update `BENCHMARKS.md` + README headline.
      The GDN port ships in that tag. Do not rebuild `igpu-20261213` (it predates
      the 6-patch series).
- [ ] Weekly: rebase check + `patches/series` replay with `git am --3way`.
