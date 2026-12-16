# CHECKLIST — working list

**Scratchpad, not a record.** Durable facts live in `bench/docs/HISTORY.md`,
`bench/HANDOFF.md`, `BENCHMARKS.md`, `AGENTS.md` and `bench/results/*.md`; this
file holds open work and blockers only. Delete an item when it is done.

Rules: `AGENTS.md`. Method and traps: `bench/docs/METHOD.md`. Loop contract:
`bench/docs/TUNING-ROLES.md`. Current state: `bench/HANDOFF.md`.

Sections keep the 2026-12-16 numbered labels for open backlog work; completed
sections 2, 3, 4, 5 and 7 are removed. Task 1 (iter18 BF16 mmproj) is deferred to
§10 Misc/look at later until the owner manually overrides. Next actionable:
exact Gemma-4 E4B attention optimizations (approximate work reduction is
rejected by owner 2026-12-16; prefill profile + ideas below); tonight's full
benchmarks (§6 gate-on KLD table + one `-np` serving row) remain pending.
Upstreamables §8 is on the backburner while streaming perplexity PR #34900 is
open (owner 2026-12-16).

## Current tasks — priority order

- [ ] **Streaming perplexity upstream PR — open for review (no comments
      without owner approval).** PR https://github.com/ggml-org/llama.cpp/pull/34900
      from `animeshpthk:pr/perplexity-stream` (branch `ef35ec7d8` on master
      `7b923e60a`) linked to issue
      https://github.com/ggml-org/llama.cpp/issues/34897; drafts durable at
      `/var/home/fine/llama-swap/pr-drafts/pr-perplexity-{body,issue}.md`.

## Backlog — lower priority (priority order)

- [ ] **Gemma-4 E4B exact attention optimizations — START NEXT (owner
      2026-12-16; approximate work reduction rejected).** Profile + charts:
      `bench/results/GEMMA4-PREFILL-PROFILE-2026-12-16.md` (`pp2048` at
      0/8K/16K/32K/64K/128K; `flash_attn_tile<512,512,8,4>` full attention is
      11.7 % @0 → 45.9 % @16K → 84.9 % @128K; matmul Q4_0 flat ~1575 ms/2048
      tok, 73.6 % @0; SWA flat ~124–127 ms; 955→162 t/s). Exact ideas, priority:
      1. **Skip fully masked attention blocks (per-tile KV bounds).** SWA is
         genuinely windowed: `llama_kv_cache_iswa` uses cache
         `PAD(n_swa+n_ubatch,256)` = 1024 cells (512 window + 512 ubatch; log
         confirms 1024 cells/20 layers), so SWA is flat vs depth; it does not
         scan 131K. But SWA/per-query valid window is ~512 of 1024 cached cells,
         and the kernels still loop all masked slots. Existing partial:
         `scan_mask`/`KV_max` (`fattn-common.cuh`, `fattn.cu`) skips only
         trailing masked blocks, and is disabled when `Q->ne[1]<1024 &&
         Q->ne[3]==1 && !kv_rows` (our 512-token prefill, one stream, kv_rows
         off). Add per-tile `KV_min` + `KV_max` (or equivalent mask-bound scan)
         to tile/MMA/vec kernels and enable scan at `Q->ne[1]=512`; skip
         leading/trailing all-masked blocks. Exact semantics (skipped blocks are
         all `-inf`), needs mask-boundary/wrap/padding edge tests + KLD/PPL
         gate. Expected: ~2× SWA work reduction (~60 ms/2048 tok; ~3 % @d0,
         ~0.5 % @128K) and ~half full-attention work at d0 only (causal future
         blocks; negligible at depth). Existing `kv_rows`/`get_kv_rows_slices`
         is slice-union-wide, auto-enabled only for unified/QSA, and the HIP
         `FLASH_ATTN_EXT_ROWS` arm was previously rejected (Patch B) — not a
         drop-in.
      2. **Enable/validate existing RDNA WMMA path for head_dim=512.** RDNA
         WMMA dispatch (`fattn.cu:1145`) explicitly requires
         `Q->ne[0] <= 256`, so the 4 full layers fall back to vector
         `flash_attn_tile`; `fattn-mma-f16.cuh` already has RDNA configs for
         `DKQ=512` (`512,512,{8,16,32,64}`). Effective tile rate ~1.66 TF vs
         4.3 measured FP16 GEMM / 12.3 peak. Gate/allow WMMA for eligible
         prefill shapes, account for K/V f16 conversion traffic/memory, KLD/PPL
         gate (MMA accumulation order differs), re-profile 16K/64K/128K.
      3. **Tune RDNA Q8_0 tile config for head_dim=512.** RDNA Q8_0 tile
         configs exist only up to head_dim=256 (`fattn-tile.cuh`), so Q8_0 512
         falls back to the F16 config (`get_config` fallback) — occupancy,
         nthreads, nbatch, ncols untuned for this shape. Add/sweep a Q8_0 512
         RDNA config on gfx1152; `test-backend-ops` + KLD, profile.
      4. **Confirm SWA/cache accounting with a quick `-ub` check** (pp2048
         profile at `-ub 256/512/2048`) before/alongside the kernel change;
         already know SWA cache is bounded 1024 cells and flat vs depth.
      - **Explicitly OUT:** approximate attention work reduction (top-k/
        block-sparse/KV eviction/linear/low-rank/SWA substitution or precision
        reduction) — owner rejected 2026-12-16; do not implement.
      - Note: MTP/dspark drafts do not help prefill; decoding profile /
        draft cost-benefit is the separate item below.

- [ ] **Gemma-4 E4B draft cost-benefit + dense decode profile.** Memory done
      2026-12-16 (`bench/results/GEMMA4-DRAFT-MEMORY-2026-12-16.md`): ctx32768
      np1 q8_0 base+mmproj ~4.11 GiB; +MTP BF16 ~+0.2 GiB; +dspark Q8_0
      ~+1.8 GiB; +dspark BF16 ~+2.4 GiB. Next: sustained warmed base vs MTP
      BF16 vs dspark Q8/BF16 acceptance/speed cost-benefit (require ramped
      `sclk`, discard short-arm timing) and dense decode profile. `GemmaE4BChat`
      config uses BF16 MTP; `GemmaE4BDspark` remains Q8_0 pending cost-benefit.

### 6. Benchmarks

- [ ] **Gate-on KLD table.** Rerun the main KLD table on the current series at
      shapes that actually exercise the decode-only gates (`_fq`, A1 sparse
      quant, A1b). Runner env inheritance is fixed (`c18fee5bc`); streaming
      perplexity on branch `tools/kld-stream` (`fca76e14b`) lifts the logits-cap
      and enables true 12K decode-path full-vocab KLD (`run.py k`/`logits --ub`).
- [ ] Tonight's full benchmark refresh: add **one `-np` aggregate serving row**
      via `run.py server` to `BENCHMARKS.md` / `README.md` (candidate evidence:
      `bench/results/SERVING-KVU-2026-12-16.md`; report cold vs warm steady and
      prefix-hit separately, not one conflated t/s).

### 8. Upstreamables — BACKBURNER while PR #34900 is open

> Owner 2026-12-16: upstreamability is on the backburner for now since one
> upstream PR (#34900) is already ongoing. Do not open/comment without explicit
> owner approval. `_fq` branch is parked on the fork to test later.

- [ ] **`_fq` — parked on fork; test later.** Branch
      `pr/mmvq-fq-rdna35` at `7d1bce3b3` cleanly rebased onto upstream master
      `864f14b86` and pushed to fork `animeshpthk/llama-cpp-860M` (no PR/issue
      yet). Gate cleanup + review fixes accepted (fresh review accept):
      always-on eligible RDNA3.5 decode (Q8_0 plain, Q4_K/Q5_K/Q6_K wide);
      strix credit, `Assisted-by` trailer, no upstream numbers. Not tested
      after rebase; pending: `test-backend-ops` cases, decode-shaped KLD/PPL,
      tg128 A/B vs baseline (`pr/mmvq-fq-rdna35` build rc0 pre-rebase at
      `a866e028a`; baseline `3f4c934b9` build ready). Upstreamability PAUSED
      while PR #34900 is open; no draft/issue/PR for `_fq`.
- [ ] **A1**: open only after `#32741` lands for RDNA3.5; needs the `61-virtual`
      float-sibling compile check, gate dropped/made compile-time, decode-shaped
      PPL/KLD, check `#30792` overlap.
- [ ] **A1b (`get-rows-raw-idx-k`)**: accepted locally 2026-12-15 (evidence
      `bench/results/TUNING-EVIDENCE-iter16.md`); new generic `GGML_OP_GET_ROWS_RAW`
      needs a cross-backend story before an upstream PR — queue after `_fq`/A1.
      Optional Vulkan raw-shader stage 2 remains unstarted (needs its own op
      pre-gate).
- [ ] **GDN chunk**: strix credit + reconcile with upstream's existing chunked
      GDN gates (≥2048, skips `n_head == 4`); KLD shape `--chunks 1 --ub 512`.
- [ ] **After those**: isolate/re-measure `dsv4-hc-post`; `gdn-nofuse` needs a
      second AMD part; decode-tile asks the `#32741` author and re-measures after
      `#31234`. Do not open over `sparse-prefill` (f0ld's gist/issue) or `#32741`
      (author's PR). Full assessment: `bench/results/UPSTREAMABILITY-PLAN-2026-12-15.md`.

### 9. Model experiments

- [ ] **Dense re-quant to ~4.5 bpw: BLOCKED by owner decision (2026-12-14).**
      Lower bpw changes every weight, so no equivalence proof exists. Re-open
      only as a *separate* GGUF with a documented trade, never as a tuning patch;
      same-bits relayout does not fall under this block.
- [ ] **Engram page-fault diagnostic (low priority).** Lazy file-backed mmap is
      already the base default (`TENSOR_READ_LAZY`, `-lm mmap -lzm on`);
      file-backed reclaimable page cache is not RSS. Measure major/minor page
      faults before any footprint decision; do not quote the old ~1.9 ms/token
      (4.3 %) engram attribution — iter14 trace assigned those kernels to
      indexer K gather and sparse-tile listed rows.

### 10. Misc / look at later — reference only

- [ ] **bf16-native encoder (iter18) — deferred by owner 2026-12-16 until manual
      override; keep experimental, gate default off.** Branch `iter18-bf16-mmproj`
      at `784d22660` (production `0e20ba4dd` + `784d22660`, test-only
      `e1bf075c3`); `MTMD_BF16_GRAPH` default off and not in `suite.json`,
      series, manifest, or upstream. Evidence
      `bench/results/TUNING-EVIDENCE-iter18.md`: exact greedy gate fails on
      4/4 fixed images (off == base exact; on embeddings rel L2 3.64 %, cosine
      0.99934, finite); op/KLD controls pass; cold encode +4.3 % but noisy;
      hot max-clock encode **+2.78 %** (2.62–2.98 % positive both directions)
      with two-image total only ~0.3–0.6 % (e2e bar fails). Official Qwen4
      weights are BF16 but cannot be run here as a reference, and the F32
      baseline is not proven gold standard (upstream #34457); drift may be
      expected BF16 rounding across elementwise ops, not a reference fix.
      **Before dropping or upstreaming (only after owner override):** generate
      20–50 PIL synthetic images with known ground truth (colors/shapes/counts/
      text) plus fixed real images, run gate off/on at `temp=0`, score task
      correctness (not text equality); drop if not equal/better, or propose
      upstream with a tolerance gate only if evidence justifies the ~2.8 %
      encode gain. Until then leave the gate off.
- [ ] **vLLM/SGLang**: not a near-term lever (no PyTorch ROCm wheel for
      gfx1152; FA kernels are CDNA-shaped). Revisit only if serving on this box
      matters more than single-stream.
- [ ] **Video/audio (mmproj)**: capacity-bound, not kernel-bound; low priority.
- [ ] **NPU offload (XDNA) — queued reference only.** Amdahl at pp2048@16K:
      dense non-expert matmuls are 32 % of the step; 4–6× on that share gives
      **+31–36 % prefill** (infinite NPU +47 %; experts needed for more).
      Caveats: Zest duplicates weights into BFP16 (~5 GB dense subset; IQ4_XS
      falls back to BFP16, experts need ~34 GB 9-bit copies); copies must fit on
      this UMA box without hurting the engram page cache; Zest is **Vulkan-only**
      (cannot sit next to HIP — would require a Vulkan path); zero-copy shared
      allocation unverified; cross-backend KLD is judged against the same-config
      baseline (owner 2026-12-15), not the 0.000000 same-binary gate. Not
      adoptable as-is; queued bring-up: XRT on this host (amdxdna present, XRT
      absent) → reference plugin against our headers or pin b12109 → paired
      Vulkan+NPU prefill vs Vulkan on Qwen4 (`-ub 2048`, `ZEST_MAX_COPY_GB`
      1/2/4, `ZEST_TRACE=1`) → cross-backend KLD drift. Kill criteria and
      details: `bench/results/NPU-ZEST-REFERENCE-2026-12-15.md`.
