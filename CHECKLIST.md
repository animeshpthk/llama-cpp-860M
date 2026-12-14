# CHECKLIST — scratchpad of open work

**Scratchpad, not a record.** Delete an item when it is done; durable facts,
decisions and numbers go to `HISTORY.md`, `HANDOFF.md`, `BENCHMARKS.md` or
`AGENTS.md` — never here. Reviewed at the end of every session.

Rules of the game: `AGENTS.md`. Canonical runners and measurement traps:
`bench/docs/METHOD.md`. Current state: `HANDOFF.md`. Full plan history:
`bench/docs/HISTORY.md`.

## 0. Decisive measurements — before writing any new matmul kernel

Prefill is at 43 % of DRAM *and* ~40-72 % of ALU peak; decode is at 42 % of DRAM
and ~5 % of ALU (`results/DECODE-BUDGET-2026-12-14.md`). The two phases are
limited by different things and nothing else needs measuring until this is
resolved:

- [ ] E1 ubatch sweep, `pp2048` at `--ub 512/1024/2048` (`run.py b abs … --ub`)
      and `tg128` at 16K with the same. **Flat per-token time = ALU/dequant
      bound; time falling with rows = weight-reuse/DRAM bound.** This is the
      single discriminator; `--ub` already exists in `run.py`.
- [ ] E2 op-level `MUL_MAT`/`MUL_MAT_ID` microbench per weight type (IQ4_XS,
      Q4_K, Q5_K, Q8_0, F16) at n = 1/16/32/128/512 via `run.py op`: effective
      GB/s and ms/call, no model needed (so no memory wall).
- [ ] E3 read the actual MMQ tile for the MoE shape: `ncols_dst=16` in the trace
      is 512×8/256 experts; confirm whether the config is forced by routing or
      chosen by the heuristic, and what `J`/tile the IQ4_XS case takes.
- [ ] E4 **is WMMA good on gfx1152?** It is definitely *compiled in*:
      `__GFX11__` is defined for gfx1152, so `vendors/hip.h:222` sets `RDNA3` →
      `AMD_WMMA_256B_AVAILABLE` → `AMD_WMMA_AVAILABLE`. "Good" is untested.
      A/B with the new `GGML_HIP_NO_MMQ_WMMA` knob (mirrors the CDNA
      `GGML_HIP_NO_MMQ_MFMA`): same series, only the define differs, `pp2048`
      at 16K/64K plus `tg128`. If the int8-dot fallback wins, that is a general
      RDNA3.5 finding and an upstream candidate.
- [ ] Only then: split-K (decode latency) vs multi-ubatch weight residency or
      dequant-path work (prefill).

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
