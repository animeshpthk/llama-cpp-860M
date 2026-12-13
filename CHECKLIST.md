# CHECKLIST — scratchpad of open work

**Scratchpad, not a record.** Delete an item when it is done; durable facts,
decisions and numbers go to `HISTORY.md`, `HANDOFF.md`, `BENCHMARKS.md` or
`AGENTS.md` — never here. Reviewed at the end of every session.

Rules of the game: `AGENTS.md`. Canonical runners and measurement traps:
`bench/docs/METHOD.md`. Current state: `HANDOFF.md`. Full plan history:
`bench/docs/HISTORY.md`.

## 0. Harness and the benchmark standard — DONE 2026-12-13

- [x] `run.py bundle` prints ROCm0 under `env -i`; HIP runs need no container
      (bundle == container to 0.4 %).
- [x] `b`/`op`/`k` reproduce the GDN port (op 3991 vs 1290 us; KLD mean -9e-6).
- [x] Host standard is the `gpu-first` TuneD profile (65 W ceiling, CPU 3.5 GHz),
      mapped onto PPD's `balanced`; `bench/host/`. Prefill +9-15 % over `balanced`.
- [x] `suite --plan bench/suite.json` is the full bench: upstream master vs ours,
      both dual-backend, `pp2048` at 0/16K/64K/128K, `tg128` at 16K/64K, and the
      KLD pair matrix from saved logits.
- [ ] Publish `cfg1214` into `BENCHMARKS.md` + README headline once the CI
      repeats finish (the 3 rows with sd > 1 %).
- [ ] 0c. Port `kld_upstream.sh` / `check_igpu_release.sh` to Python when next
      touched (release gates, not before).

## 1. Fusion as a technique, everywhere (prefill + decode)

Map: `bench/results/FUSION-INVENTORY-2026-12-13.md`. One rule per patch, env
gate `GGML_CUDA_FUSE_<name>=0/1`, same-binary A/B at 16K + 64K + decode, KLD at
`-c 512`. Accept >= 2 % e2e or a decode win with no prefill loss.

Why this is the right lever: 16K prefill moves 38 GB/s of the 89 GB/s DRAM
ceiling (43 %), so it is instruction/launch bound, not bandwidth bound
(`results/MEMORY-BW-SOURCES-2026-12-13.md`).

- [ ] 1a. GDN prefill chain: conv-state concat + conv + SiLU + q/k norm +
      gate/beta -> chunk prep. ~3-4 %. Must gate on chunk eligibility.
- [ ] 1b. Norm + scalar folding: `rms_norm_f32` + `k_bin_bcast` into consumers.
- [ ] 1c. Producer-side quantization: `quantize_mmq_q8_1` (329 launches/ubatch)
      folded into the op that writes the activation. ~2-3 %, also helps decode.
- [ ] 1d. f16->f32 conversion pairs (`convert_unary_cont_vec4`, 88 launches/ub).
- [ ] 1e. `cpy_scalar` / `mm_ids_helper<8>` bookkeeping. Low value.
- [ ] Does Vulkan need any of these rules? `fusion.cu` is CUDA/HIP only.

## 2. Decode — HIP at depth is the worst number we have

`cfg1214` (`tg128`, `pp2048`-clean rows): HIP 15.94 t/s @16K -> **8.58 @64K**,
Vulkan 21.06 -> 19.55. Vulkan is 2.3x ahead at 64K, so HIP decode past the
sparse threshold is now the top decode defect, ahead of the launch-count work.

- [ ] 2a. HIP decode at depth: **profile first, fix second.** Two causes are
      known and only one is the sparse patch, so "gate sparse on n_tokens > 1" is
      a hypothesis, not the plan.
      (i) HIP has always been competitive-or-better at pp and worse at tg than
      Vulkan, independent of sparse; (ii) the sparse tile FA is flat
      ~38-40 ms/call, fine for prefill and expensive per token.
      Measure, in this order: `tg128` at 8K (below the sparse threshold, both
      backends dense) to size the intrinsic gap; then 16K/64K to size the total;
      then one 16K HIP trace (<= 16K limit) bucketed per kernel plus the Vulkan
      perf logger at the same depth, to see which kernels own the per-token
      time. Only then pick: gate sparse on `n_tokens > 1`, a decode-shaped sparse
      kernel, dense + gather, or work the non-attention kernels if the gap is
      already there at 8K.
- [ ] 2b. `_fq` split: halve the type-8 matvec launches (28,420 -> 14,210).
- [ ] 2c. Grouped single-column matvecs sharing one activation read.
- [ ] 2d. Routed-expert fusion: gate+up+SiLU+reduce in one launch.
- [ ] 2e. Measure what #33868 and the GDN cache fusion already give us at decode
      before adding anything.

## 3. Upstreamable pieces -> one `pr/<name>` branch each — after decode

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

## 4. Maintenance & parked

- [ ] `sync_upstream.sh` weekly: merged -> retire from series+manifest, changed ->
      refresh, missing -> investigate.
- [ ] Track issue **#17726** (rocBLAS/hipBLASLt gfx1152 f32 GEMM); no local action.
- [ ] Prune worktrees/branches a doc does not reference (12 `src/llama-*` + arms).
- [ ] `results/logs/` is legacy; new runs go to `results/runs/<TAG>/`.
- [ ] **iter5.5 Vulkan SoA gather** (never started): 272 B q8_0 row, SoA so `qs`
      is 16 B aligned; attacks gather *instruction* cost. Gate on its E0
      diagnostic (plain load instead of `dequantize4`) before writing anything.
- [ ] Residual ~3 pp of the depth loss; `top_k` radix (~1.8 % of 64K).
- [ ] llama-cpp-python: decided **against** binding (it tests its own vendored
      build). Revisit only if a test needs in-process tensors/logits.

## 5. Release duties

- [ ] Next tag on the next upstream move: `check_igpu_release.sh` ->
      `igpu_update.sh --push`, then update `BENCHMARKS.md` + README headline.
      The GDN port ships in that tag. Do not rebuild `igpu-20261213` (it predates
      the 6-patch series).
- [ ] Weekly: rebase check + `patches/series` replay with `git am --3way`.
