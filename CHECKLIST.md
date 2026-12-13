# CHECKLIST — open work, in priority order

Forward-looking list. The per-release gate stays in
`bench/docs/RELEASE-igpu.md` + `bench/results/igpu-CHECKLIST-<date>.md`; this file
is what we do *next*, so it does not drift. Updated 2026-12-13.

## Measurement discipline

Use the canonical runners, never a hand-written command line
(`bench/docs/METHOD.md` §Canonical runners): `b.sh abs` for an absolute number,
`b.sh pair` for a delta, `p.sh` for attribution, `op.sh` for a single kernel,
`k.sh` for the quality gate. They fix the flags, refuse to start while another
benchmark runs, and write `results/runs/<TAG>/summary.tsv` with the clock, binary
sha and model so runs stay comparable later.

## Constraints that apply to every item

From `AGENTS.md`: no model / layer / expert hardcoding; quality gate is
`llama-perplexity --kl-divergence` against the same-binary control (accept at the
re-batching floor); one GPU owner; `rocprofv3` trace only at <= 16K; no 16K PPL
(OOM); `pp2048` is the headline shape; dual-vs-single resolves to ~3 %, use
order-reversed pairs; `BENCHMARKS.md` + README updated whenever work finishes;
previous art checked before implementing (upstream PRs + `halo-box/strix-llama.cpp`).

## 0. Stable benchmark setup — DO FIRST

Settling the measurement harness is itself a win: it is what makes every later
number comparable, and today running anything on HIP requires our container.

- [ ] 0a. **Bundle the ROCm user-mode stack next to the binaries** (like
      lemonade-sdk/llamacpp-rocm, or the ROCm Python wheels). The host has no
      `/opt/rocm` and no system HIP libs, so a built `igpu` binary currently
      cannot run outside `steambox` - that is a deliverable limitation, not just
      friction. Measured closure of `libggml-hip.so`:
      | piece | size |
      |---|---:|
      | `libLLVM.so` + `libclang-cpp.so` (only for `libamd_comgr`, Tensile JIT) | 167 MB |
      | rocblas + hipblas + hip runtime + ROCr | ~180 MB |
      | rocblas Tensile assets, **gfx1152 only** (150 of 4149 files) | 19 MB |
      | hipblaslt | 5 MB |
      ≈ 370 MB total. `bench/bundle_rocm.sh` -> `dist/rocm/lib` +
      `rocm/lib/rocblas/library`, `RPATH=$ORIGIN/../rocm/lib`, validated by
      running under `env -i`. The kernel driver is the host's, as it already is
      for the container. Keep the container for **builds** (full toolkit) and for
      **rocprofv3** (its own stack - the one case where it earns its keep). Pin
      the ROCm version in the bundle and record it in `docs/RELEASE-igpu.md`;
      re-validate after any driver/kernel update.
- [ ] 0b. **One Python driver under uv** for the dev loop: a single
      `bench/run.py` with PEP 723 inline metadata (`# /// script` /
      `# dependencies = [...]`), subcommands `b abs`, `b pair`, `p`, `op`, `k`,
      wrapping the same fixed flags and the same `results/runs/<TAG>/summary.tsv`.
      Reason is correctness, not speed: the two harness failures so far were bash
      argument bugs (`pkill` matching its own command line, a nested heredoc), and
      the host python lacks numpy so GGUF reads had to go through the container.
      Keep `kld_upstream.sh` and `check_igpu_release.sh` as bash - they are
      release gates and proven.
- [ ] 0d. **Stock reference = upstream `llama.cpp 1.1.1`** (build 12977, commit
      1579b0254), the release build people download: Vulkan0 + CPU + BLAS, no HIP.
      Headline comparisons are `igpu` ROCm0 vs Vulkan0 vs this stock build, all at
      `pp2048` and both depths. Measure it with `bench/b.sh abs --host` (it is a
      host binary; `--host` skips the container). **This is the first run on the
      repaired harness** (0a/0b), and then a standing duty: re-measure whenever a
      change ships. The older stock numbers (`HEAD-65c9b15`, 234.9 / 153.0) are
      superseded and only kept in `DEPTH-VS-STOCK-2026-12-13.md` for the record.
- [ ] 0c. **Evaluate llama-cpp-python** as a test vehicle, then decide. It vendors
      its own llama.cpp and links either that or `LLAMA_CPP_LIB`, so binding it to
      our worktree tests a *different* build than the one we ship, and its pinned
      version drifts from ours. Current tests are CLI (`llama-bench`,
      `llama-perplexity --save-all-logits/--kl-divergence`, `test-backend-ops`)
      plus `llama-server` HTTP, which covers what we do. Recommendation: drive
      `llama-server` over HTTP from Python (OpenAI-compatible) instead of binding,
      and revisit only if a test genuinely needs in-process tensors/logits that
      `--save-all-logits` cannot give.

## 1. Fusion as a technique, everywhere (prefill + decode) — ACTIVE

Map and ranked candidates: `bench/results/FUSION-INVENTORY-2026-12-13.md`.
23 % of prefill is non-matmul small kernels with 34-330 launches per ubatch, so
this is the largest remaining general lever, and most rules help decode too.
Each rule: one patch, env-gated `GGML_CUDA_FUSE_<name>=0/1`, same-binary A/B at
16K + 64K + decode, KLD at `-c 512` against the rule-off arm.
Accept: >= 2 % e2e, or a decode win with no prefill loss, and KLD at floor.

- [ ] 1a. GDN prefill chain: conv-state concat + conv + SiLU + q/k norm + gate
      softplus + beta -> chunk prep. ~3-4 %. Reference: strix `prep2`/`scan2`
      input side. Has to gate on chunk eligibility (their code aborts otherwise).
- [ ] 1b. Norm + scalar folding: `rms_norm_f32` (1.5 s) + `k_bin_bcast`
      mul/add (1.0 s) into consumers. ~2 %.
- [ ] 1c. Producer-side quantization: `quantize_mmq_q8_1` (2.0 s, 329
      launches/ubatch) folded into the op that writes the activation. ~2-3 %,
      and it is the same win in decode.
- [ ] 1d. f16->f32 conversion pairs (`convert_unary_cont_vec4`, 88
      launches/ubatch). ~1.2 %. This is the dtype artefact, not a missing
      hardware format (int8 dp4a, f16/bf16 dot2 and WMMA are all in use).
- [ ] 1e. `cpy_scalar` / `mm_ids_helper<8>` bookkeeping. ~0.8 %, low priority.
- [ ] Question worth answering while in here: `fusion.cu` is CUDA/HIP only. Does
      Vulkan need any of these rules, or does its own graph code already do them?

## 2. Decode tuning — after fusion

Baseline 15.95 t/s at 16K. strix is 18.70 (+17 %) by fusion and launch-count
reduction, not by a faster kernel (`bench/results/STRIX-OPS-2026-12-13.md`):

- [ ] 2a. `_fq` style split: halve the type-8 matvec launch count (28,420 ->
      14,210).
- [ ] 2b. Grouped single-column matvecs sharing one activation read
      (`mmvq_kq_group_wide`, `mul_mat_vec_fq_group`).
- [ ] 2c. Routed-expert fusion: gate+up+SiLU+expert reduce in one launch
      (`mmb_routed_glu` + `mmb_routed`).
- [ ] 2d. Confirm what we already have: #33868 (conv-state + prologue fusion) and
      the GDN cache fusion are in-tree; measure them at decode before adding.

## 3. Upstreamable pieces -> one branch each — after decode

Pattern already proven with `#34371`: one `pr/<name>` branch holding only that
change, numbers + KLD in the commit message, so opening a PR is a rebase plus one
test run in the release checklist. **Not everything needs a PR** — device-specific
tuning stays in `main`/`igpu` as a patch.

| patch | class | action |
|---|---|---|
| `vulkan-fa-kv-dequant-transpose` | Vulkan-generic | **PR #34371 open.** Blocked on 2 maintainer approvals (ruleset: `approvals=2`) + a maintainer approving the 10 gated workflows. jeffbolznv is `CONTRIBUTOR`, so his APPROVED review does not count. Do not push/comment unless asked. |
| `sparse-prefill` | Vulkan-generic host gate | PR-able as a small gate for an existing kernel path (issue #33836). Needs a stock+gate A/B to state the gain cleanly. |
| `hip-sparse-tile-rdna` | RDNA2/3/4 generic | tracked upstream PR #32741; keep following, do not duplicate. |
| `hip-gdn-chunk-rdna35` | RDNA3.5 generic | PR-able: upstream has a chunked GDN MMA path but gates it at `n_tokens >= 2048` and it does not cover `n_head == 4`. KLD + numbers ready. |
| `hip-iter7-gdn-nofuse` | HIP device/regression | looks like a real regression ("no prologue fusion for multi-token non-replay launches"); test on another AMD part, then PR. |
| `hip-iter6-dsv4-hc-post` | model-family specific | keep local unless the pattern generalizes. |
| future fusion rules | depends | PR per rule only if model-agnostic. |

## 4. Parked / lower priority

- [ ] Residual ~3 pp of the depth loss (selection + FA row-gather locality
      suspect). Needs an untraced probe at d = 16/32/48/64K or a 64K-capable
      instrument; we already know the curve saturates by 48K.
- [ ] `top_k` radix family (~2.8 pp of the depth loss, ~1.8 % of 64K). Worth
      pairing with 1c since both are activation-traffic kernels.
- [x] Indexer kernel: closed, near roof (40-46 % of the 2.45 TF f32 peak);
      harness kept in `bench/tools/ixbench`.
- [x] Strix tree transfer: closed, do not adopt (slower prefill at every depth).
- [x] Wave knob (`GDNC_SCAN_WAVES`): settled 2026-12-13. 16 interleaved 16K
      runs, `pp2048`: waves 1/4/6/8 all within 1.5 % (means 278.19 / 277.96 /
      275.73 / 273.88; W=8 ranged 267.1-280.6). The op-level 1.4x (6 -> 4) does
      not surface at the model level. Ship 4 (power-of-two, fast cluster, no
      spills at 4/6/8). The W=4 "clock did not ramp" hypothesis is dead: all four
      values have identical occupancy (34 KiB LDS -> 1 block/CU), so there is
      nothing for the governor to see differently. Do not re-run.
- [x] Runner language: settled - see 0b (correctness, not speed; the tracing
      hit is per-dispatch inside the traced process, ~11 % at 16K with 119k
      dispatches, and language-independent). 

## 4b. Maintenance & tracking (do not let these rot)

- [ ] `bench/sync_upstream.sh` weekly (and before every rebuild): merged -> retire
      the patch from `patches/series` + `manifest.tsv`, changed -> refresh, missing
      -> investigate. This is the only thing that keeps the series honest; #34371
      is the next one likely to merge.
- [ ] Track **issue #17726** (rocBLAS/hipBLASLt gfx1152 f32 GEMM). Filed upstream,
      do not duplicate, no local action until it moves.
- [ ] Worktree / branch hygiene: 12 `src/llama-*` worktrees plus the `arm-*` arms.
      Prune anything a doc does not reference; `bench/cleanup_branches.sh` exists.
      Keep `llama-igpu` (release), `llama-gdn` (GDN work), `llama-latest` (stock
      A/B). Removed 2026-12-13: `llama-p2test` (temporary replay test).
- [ ] `results/logs/` is legacy: new runs go to `results/runs/<TAG>/` with
      `summary.tsv`. Rotate or compress the old logs rather than growing that dir.
- [ ] **iter5.5 Vulkan SoA gather** (never started, still queued from HANDOFF):
      the q8_0 row is 272 B (`f16 d[8]` + `int8 qs[256]`); the proposal is an SoA
      row layout so `qs` is 16 B aligned and one 16 B load covers 16 elements,
      attacking the *gather's instruction cost* - not bytes, which §4 already
      ruled out. Gated behind its own E0 diagnostic: swap `dequantize4` for a
      plain load and see whether FA drops to the f16 floor (~37.8 ms at 16K). If
      it does not, the layout rewrite will not pay. E1 (SoA scratch) is
      PR-shaped, E2 (global KV SoA) is fork-only. Only relevant if Vulkan sparse
      prefill is tuned again; the host gate already shipped (+14.8 % at 64K).
- [x] FA byte-side work (in-place dequant, SoA): **closed**, superseded by
      `FA-BACKEND-GAP-2026-12-12.md` §4, which ruled bytes out on *both* backends
      (Vulkan: doubling the row size costs 2.5 %; HIP: invariant to KV type
      through the f16 scratch). What is still unmeasured there is a per-call
      HIP-vs-Vulkan comparison on the *sparse* FA kernels at 16K/64K - the doc's
      3.1 vs 4.73 TF numbers are the pre-#32741 dense kernel.
- [ ] After the next tag: re-baseline `BENCHMARKS.md`. HIP moves (+4.8 % at 16K,
      +4.0 % at 64K from the GDN port), Vulkan does not, so the HIP-vs-Vulkan
      table and the README headline both change. Also decide whether Vulkan stays
      a co-equal target now that HIP leads at both depths.

## 5. Release duties

- `igpu` is a rolling autobuild: upstream/master + `patches/series` (now **6**
  patches), tagged. Docs pin tags, not the branch.
- [ ] Next tag on the next upstream move:
      `bench/check_igpu_release.sh` -> `bench/igpu_update.sh --push`, then update
      `BENCHMARKS.md` + README headline. The GDN port ships in that tag.
- [ ] Weekly: rebase check (CI workflow) + `patches/series` replays on current
      upstream/master with `git am --3way`.

## 6. Measurement traps (do not re-derive)

- Per-call times from a single trace drift ~1.8x between runs; bucket by ubatch
  instead (36 depths, no cross-run drift).
- The box throttles to ~2.36 GHz after long sessions (~5 % absolute, `sclk`
  2.6-2.7 GHz fresh). Log the clock with every run and prefer paired deltas.
- `pp2048` is the headline; `pp512` over-reports the amortized rate.
- Sparse attention engages above ~9.5K KV; below that the dense path is cheaper.
- Stock upstream loses 34.9 % from 16K to 64K; we lose ~10 %
  (`bench/results/DEPTH-VS-STOCK-2026-12-13.md`). The flat curve is the sparse
  patches, not tuning.
