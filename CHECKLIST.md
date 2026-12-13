# CHECKLIST — scratchpad of open work

**Scratchpad, not a record.** Delete an item when it is done; durable facts,
decisions and numbers go to `HISTORY.md`, `HANDOFF.md`, `BENCHMARKS.md` or
`AGENTS.md` — never here. Reviewed at the end of every session.

Rules of the game: `AGENTS.md`. Canonical runners and measurement traps:
`bench/docs/METHOD.md`. Current state: `HANDOFF.md`. Full plan history:
`bench/docs/HISTORY.md`.

## 0. Stable benchmark setup — ACTIVE (everything else waits on this)

- [ ] 0a. **Bundle the ROCm user-mode stack** so HIP binaries run without the
      container (host has no `/opt/rocm` at all). `bench/bundle_rocm.sh` exists as
      a **draft**: validate that it prints `ROCm0` under `env -i`, trim
      `rocblas/library` to gfx1152 (19 MB of 878 MB), record the ROCm version in
      `info.txt`. Container stays for builds and `rocprofv3`.
- [ ] 0b. **One Python driver under uv** replacing `bench/b.sh` / `p.sh` / `op.sh`
      / `k.sh`: single file, PEP 723 inline deps, same flags, same
      `results/runs/<TAG>/summary.tsv`. Correctness (no quoting bugs, numpy/gguf
      on the host), not speed. Keep `kld_upstream.sh` + `check_igpu_release.sh`
      as bash — they are release gates.
- [ ] 0d. **Stock reference run**: upstream `llama.cpp 1.1.1` (build 12977,
      1579b0254; Vulkan0 + CPU, no HIP) via `b.sh abs --host`, 16K and 64K
      `pp2048`, as the first benchmark on the repaired harness. Then a standing
      duty: re-measure when a change ships and keep the stock row in
      `BENCHMARKS.md` current.

## 1. Fusion as a technique, everywhere (prefill + decode)

Map: `bench/results/FUSION-INVENTORY-2026-12-13.md`. One rule per patch, env
gate `GGML_CUDA_FUSE_<name>=0/1`, same-binary A/B at 16K + 64K + decode, KLD at
`-c 512`. Accept >= 2 % e2e or a decode win with no prefill loss.

- [ ] 1a. GDN prefill chain: conv-state concat + conv + SiLU + q/k norm +
      gate/beta -> chunk prep. ~3-4 %. Must gate on chunk eligibility.
- [ ] 1b. Norm + scalar folding: `rms_norm_f32` + `k_bin_bcast` into consumers.
- [ ] 1c. Producer-side quantization: `quantize_mmq_q8_1` (329 launches/ubatch)
      folded into the op that writes the activation. ~2-3 %, also helps decode.
- [ ] 1d. f16->f32 conversion pairs (`convert_unary_cont_vec4`, 88 launches/ub).
- [ ] 1e. `cpy_scalar` / `mm_ids_helper<8>` bookkeeping. Low value.
- [ ] Does Vulkan need any of these rules? `fusion.cu` is CUDA/HIP only.

## 2. Decode tuning — after fusion

- [ ] 2a. `_fq` split: halve the type-8 matvec launches (28,420 -> 14,210).
- [ ] 2b. Grouped single-column matvecs sharing one activation read.
- [ ] 2c. Routed-expert fusion: gate+up+SiLU+reduce in one launch.
- [ ] 2d. Measure what #33868 and the GDN cache fusion already give us at decode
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
- [ ] Re-baseline `BENCHMARKS.md` after the next tag (HIP moves, Vulkan does not)
      and decide whether Vulkan stays a co-equal target now that HIP leads.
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
