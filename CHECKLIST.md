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
      both dual-backend, `pp2048` at 0/16K/64K/128K, `tg128` at 8K/16K/64K, and the
      KLD pair matrix from saved logits; decode ladder 8K/16K/64K.
- [x] Published: `BENCHMARKS.md` rebuilt from `cfg1214r5` (28 rows, `-r 5`,
      `gpu-first`), README headline and HANDOFF updated.
- [x] 0c. Ported: `bench/tools/kld_gate.py` (base logits + `--floor`) and
      `bench/tools/igpu_release.py` (interleaved dual-vs-single, ops, PPL,
      verdict). Both tested; the shell originals are deleted.

## 1. Decode profiling — ACTIVE (decides what §2 and §3 do)

HIP decode is the worst number we publish: `tg128` 18.2 t/s at 8K (dense),
15.9 at 16K and **8.6 at 64K**, against Vulkan's 21.1 / 19.5. Our patches do not
cause it (upstream HIP measures 15.87 / 8.53, i.e. identical). Two causes are on
the table and they need different fixes: the intrinsic HIP-vs-Vulkan decode gap,
and the sparse tile FA cost that grows with depth.

- [x] 1a. Intrinsic gap measured: `tg128` at 8K is 18.1 (HIP) vs 21.2 (Vulkan),
      ~15 %, and identical in both builds (our patches move decode <0.6 %).
      The depth cost is HIP-only and also build-independent: +62 ms/token from
      8K to 64K on HIP, +4 ms on Vulkan. **Because upstream HIP has no #32741
      and still lands at 8.5 t/s at 64K, the sparse patch is not the cause**;
      "gate sparse on `n_tokens > 1`" is dead.
- [ ] 1b. One HIP trace at 16K (`run.py p`, <= 16K limit), bucketed by kernel,
      plus one Vulkan `GGML_VK_PERF_LOGGER=1` decode run at the same depth.
      Look for a HIP cost that scales with KV: indexer/top-k selection, q8_0 KV
      dequant/gather, or the dense FA kernel at depth - not attention sparsity.
- [ ] 1c. Decide from 1a/1b: gate sparse on `n_tokens > 1`, a decode-shaped
      sparse kernel, dense + gather, or work the non-attention kernels if the gap
      is already there at 8K. Write the decision here, then it moves to §3.

## 2. Fusion as a technique, everywhere (prefill) — after §1

Map: `bench/results/FUSION-INVENTORY-2026-12-13.md`. One rule per patch, env
gate `GGML_CUDA_FUSE_<name>=0/1`, same-binary A/B at 16K + 64K + decode, KLD at
`-c 512`. Accept >= 2 % e2e or a decode win with no prefill loss.

Why this is the right lever: 16K prefill moves 38 GB/s of the 89 GB/s DRAM
ceiling (43 %), so it is instruction/launch bound, not bandwidth bound
(`results/MEMORY-BW-SOURCES-2026-12-13.md`).

- [ ] 2a. GDN prefill chain: conv-state concat + conv + SiLU + q/k norm +
      gate/beta -> chunk prep. ~3-4 %. Must gate on chunk eligibility.
- [ ] 2b. Norm + scalar folding: `rms_norm_f32` + `k_bin_bcast` into consumers.
- [ ] 2c. Producer-side quantization: `quantize_mmq_q8_1` (329 launches/ubatch)
      folded into the op that writes the activation. ~2-3 %, also helps decode.
- [ ] 2d. f16->f32 conversion pairs (`convert_unary_cont_vec4`, 88 launches/ub).
- [ ] 2e. `cpy_scalar` / `mm_ids_helper<8>` bookkeeping. Low value.
- [ ] 2f. Does Vulkan need any of these rules? `fusion.cu` is CUDA/HIP only.

## 3. Decode tuning — after §1 names the defect

- [ ] 3a. `_fq` split: halve the type-8 matvec launches (28,420 -> 14,210).
- [ ] 3b. Grouped single-column matvecs sharing one activation read.
- [ ] 3c. Routed-expert fusion: gate+up+SiLU+reduce in one launch.
- [ ] 3d. Measure what #33868 and the GDN cache fusion already give us at decode
      before adding anything.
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
