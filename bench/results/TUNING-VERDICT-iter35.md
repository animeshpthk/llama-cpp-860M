# TUNING-VERDICT — iter35 (revised-diff verdict, Stage-3e ODR/bias/head128-test fix)

**Verdict: ACCEPT the revised diff for Stage-3e-3/Stage-3e-4 GPU re-verification.**
The Stage-3e plan/hypothesis is sound and the revised diff fixes the prior
**Blocking** ODR defect and the **Medium** predicate/test gaps. No Blocking or
Medium findings remain in the diff itself. Final candidate acceptance is still
**not** granted: all pre-Stage-3e evidence and the earlier Stage-3e artifacts are
invalid for this library; the mandatory Stage-3e-3 screen and Stage-3e-4 matrix
must run on the new candidate/stream libraries and pass before closeout.

Diff reviewed: `/tmp/opencode/iter35.diff`, sha256
`452f16bdfd9911a8150525dd8055d060f41a9971359d0e29803b57616871d25c`
(6 files, +339/−3), worktree
`/var/home/fine/llama-swap/bench/direct/src/llama-iter35` branch
`iter35-gemma-recovery` (base `d830ee1d3`, uncommitted). Candidate
`libggml-hip.so.1.3.0` sha
`148c6cbff1979ccadca6afb0e127d9e472088c510a1899f05952de20a15f7e16`
(confirmed equal in `iter35-build`, candidate dist and stream dist). Proof
`/tmp/opencode/iter35e-proof/SUMMARY.md` and files. Stream dist differs from
candidate dist only in `libllama-perplexity-impl.so`; tool source restored
byte-identically. Previous verdict reviewed diff `8ab6a98d…` / lib
`ef91e267…`; those artifacts and all earlier Stage-3/3b/3c/3d/3e numbers remain
invalid and must not be mixed with the new run.

## 1. Plan conformance and fix verification — PASS

- **Blocking ODR/COMDAT fix — VERIFIED.** `GGML_CUDA_FA_SPARSE_QUANT_OCCUPANCY_OVERRIDE`,
  the `thread_local`, and the `common.cuh` append are gone (worktree grep finds
  only the new explicit parameter). `launch_fattn` now has a trailing
  `const int max_blocks_per_sm_override = 0` at declaration/definition
  (`ggml/src/ggml-cuda/fattn-common.cuh:750`) and applies it after the real
  occupancy query (`fattn-common.cuh:947`:
  `GGML_ASSERT(max_blocks_per_sm > 0); if (max_blocks_per_sm_override > 0) max_blocks_per_sm = max_blocks_per_sm_override;`).
  All other callers (`fattn-tile.cuh`, `fattn-vec.cuh`, `fattn-mma-f16.cuh`,
  `fattn.cu`) omit it and therefore compile the same single template body with
  literal 0; the sparse launcher passes it explicitly
  (`template-instances/fattn-tile-sparse-quant.cu:180-181`). Proof
  `launch-fattn-clean-proof.txt` shows all defining objects for each of the four
  q8 specializations `launch_fattn<128|256,1,4|8,block_q8_0,block_q8_0>` have
  identical `.text.<sym>` SHA-256 and length (8336 B), and the linked library
  has exactly one weak `W` symbol each (393 total `launch_fattn` symbols, 0
  duplicates). Host churn is fully explained: linked symbol check shows 393
  removed symbols are all old-signature `launch_fattn`, 393 added are the same
  specializations with the explicit trailing `int`, plus 44 new sparse-TU/
  helper/kernel symbols; 23971 unchanged symbols preserve relative order; no
  non-`launch_fattn` symbol was removed.
- **Override semantics — VERIFIED from source and disassembly.** Sparse launch
  passes `ggml_cuda_fattn_tile_get_occupancy(F16,F16,DKQ,DV,ncols2,cc)`
  (`template-instances/fattn-tile-sparse-quant.cu:176-181`), which is the F16
  RDNA table row occupancy: 8 for head128/ncols4,8 and 6 for
  head256/ncols4,8 (`fattn-tile.cuh:290-292,303-305`). `sparse-host-disasm.txt`
  confirms the RDNA3.5 (`cc > 0x100100f`) paths push `%rax = 8` for both
  head128 calls and `%rax = 6` for both head256 calls, with stack order
  `override, async=0, warp_size=0x20, use_sparse=1, stream_k=0, need_f16_V=0,
  need_f16_K=0`. Dense q8 caller `launch_fattn<256,1,8>` pushes trailing
  override 0 (`dense-q8-call-site.txt` / `dense-q8-dkq256-host-disasm-all.txt`
  all dense call sites show zero trailing stack args except warp_size=32).
  Linked `launch_fattn<256,1,8>` disassembly
  (`launch-fattn-256-1-8-linked-disasm.txt`) loads the 13th parameter from
  `0x320(%rsp)` after `hipOccupancyMaxActiveBlocksPerMultiprocessor`, tests
  `>0`, and writes it into `max_blocks_per_sm` (`0xac(%rsp)`), affecting the
  non-stream grid/`parallel_blocks` selection
  (`fattn-common.cuh:1000-1033`).
- **Predicate parity and bias — VERIFIED.** The predicate now rejects
  `dst->src[5] != nullptr || ggml_flash_attn_ext_has_bias(dst)`
  (`template-instances/fattn-tile-sparse-quant.cu:80`). Gate0 returns
  `BEST_FATTN_KERNEL_NONE` for non-indexed bias at `fattn.cu:916-918`; rejecting
  all bias (including indexed) is a safe subset restriction that makes gate1
  fall back to the identical baseline path, consistent with the plan gate
  ("no kv_rows/bias") and with no gate1/gate0 divergence. The rest of the
  predicate matches gate0's quantized decode sparse-TILE selection
  (`fattn.cu:1126-1143`): `Q->ne[1] <= 2`, q8/q8 type, head `(128,128)`/
  `(256,256)`, block/strides, `max_bias/logit_softcap == 0`, `gqa_opt_applies`
  incl. non-quantized stride `%16`, `gqa_ratio % 2 == 0`, `n_kv >= 8192` on
  RDNA via `fast_convert`, `gqa_tile_min` with `GGML_CUDA_FA_TILE_DECODE`
  default 8, `ncols2` selection identical to
  `launch_fattn_tile_switch_ncols2` (NVIDIA `gqa_limit` formula retained),
  config-row existence checks (q8 RDNA + F16 RDNA + F16 AMD), and
  `ggml_cuda_flash_attn_ext_tile_shall_use_sparse`. Gate-off predicate returns
  false before touching any new path; `fattn-tile.cu` dispatch
  (`:91-97`, `:147-152`) returns to exactly the baseline branch. No
  model/layer/expert hardcoding; all constants are arch/config-table driven.
- **Config revert / dense isolation — VERIFIED.** Diff touches
  `fattn-common.cuh` only for the new loader and trailing parameter; dense
  loader/config tables and `fattn.cu` are untouched. `fattn-tile.cuh` only adds
  the guarded declarations (`:1446-1452`). Proof: dense gfx1152 device
  ELFs/disasm/meta/symbols 28/28 identical, `fattn.cu.o` device identical,
  baseline `.hip_fatbin` exact byte prefix (appended 167,808 B, only new sparse
  TU device data). Restored Q8 sparse metadata matches expected (LDS
  10752/12288/11008/13312, VGPR 110/137/112/138, spills 0).
- **CMake/build — VERIFIED.** `ggml/cmake/common.cmake:133-137` appends the new
  TU only for `GGML_HIP` + `q8_0-q8_0`, compiles it once with
  `-DGGML_CUDA_FA_Q8_0_Q8_0=1`, and it is linked last
  (`build-ninja-sparse-quant.txt`, `build-ninja-fattn-tile.txt`). Non-q8 HIP
  configure/build rc=0 with no sparse TU and no `Q8 macro=1`. Vulkan-only
  non-HIP configure/build rc=0 with no sparse TU/Q8 macro. Canonical
  `build_igpu.sh` dual HIP+Vulkan build rc=0; both `libggml-hip` and
  `libggml-vulkan` present in build and dist (`dual-build-check.txt`,
  `non-hip-vulkan-build.txt`).
- **Head128 tests — VERIFIED.** `tests/test-backend-ops/attention.cpp:1890-1892`
  adds head128 deep q8 cases at `kv=16384`, `nb=1`, `n_kv_max=2051`: GQA8
  (`{8,1}`) selects ncols2=8 and GQA12 (`{12,1}`) selects ncols2=4, both with
  `n_kv >= 8192` fast-convert and `shall_use_sparse` true on RDNA3.5. Combined
  with the earlier head256 GQA8/GQA12/F16 cases (`:1884-1889`), all four sparse
  q8 instantiations are exercised by the test matrix.
- **Symbol-order/proof artifact cleanup — VERIFIED.**
  `lib-symbol-order-check.txt` now reports accurate removed/added/unchanged
  accounting with no bogus `NEW` labels; `launch-fattn-clean-proof.txt` gives
  per-specialization hashes and unique linked symbols.

## 2. Findings by severity

### Blocking
None.

### Medium
None.

### Low / informational (do not block Stage-3e-3)

- **`/tmp/opencode/iter35e-proof/launch-fattn-call-semantics.txt:4-64`**:
  the filtered snippets show `mov $0x2,%eax` beside `push %rax`, which is
  confusing because those are the non-RDNA fallback blocks; the actual RDNA3.5
  path is `mov $0x8,%eax` at `0x1079`/`0x10ee`-class branches (head128) and
  `mov $0x6,%eax` at `0x10ab`/`0x1178`-class branches (head256) in
  `sparse-host-disasm.txt`. The raw disassembly supports the claimed 8/6 values;
  regenerate the summary snippet with the controlling branch context if this
  file is kept as evidence.
- **Scratch dist paths**: proof used `/tmp/opencode/iter35-dist` and
  `/tmp/opencode/iter35-ppl-stream-dist`, whereas the plan Stage-3e commands
  name `iter35e-dist` / `iter35e-ppl-stream-dist`. Tester must use the actual
  rebuilt stream path and record the `148c6c…` lib sha on both; do not reuse
  old `ef91e267…` numbers/artifacts. The plan's Stage-3e-3/4 commands must be
  adjusted to the actual path or the stream dist copied/labeled accordingly.
- **`template-instances/fattn-tile-sparse-quant.cu:137-139`**: after the
  `GGML_CUDA_CC_IS_RDNA3_5(cc)` early return, the `!RDNA3_5 ? 12` branch is
  dead; harmless parity code, no change needed before the GPU screen.
- **`template-instances/fattn-tile-sparse-quant.cu:25-31`**: duplicate static
  `GGML_CUDA_FA_TILE_DECODE` cache vs `fattn.cu:1133-1136`; both read once at
  startup and env is static in the harness, so no practical mismatch.
- **`template-instances/fattn-tile-sparse-quant.cu:105-106` / `:1-4`**:
  `memcpy` relies on transitive `<cstring>`; `<climits>/<cstdlib>` added. Minor
  include hygiene only.
- **Head128 occupancy/grid**: the override uses the F16 table occupancy (8 for
  head128) regardless of actual Q8 kernel occupancy; that matches the plan
  arithmetic/grid intent and cannot cause a correctness error, but the GPU
  trace/guard matrix must confirm the head128 cases select/launch as expected
  (tests now cover them). Note the Stage-3e-4-1 trace check is only specified
  for the head256 GQA8 Qwen shape; consider checking head128 grid/metadata in
  the targeted test trace if time permits.
- **`ggml/src/ggml-cuda/fattn-common.cuh:947`**: one-line `GGML_ASSERT(...); if (...)`
  is stylistically dense; no functional issue.

## 3. Stage-3e-3 / Stage-3e-4 required sequence (all prior evidence invalid)

Only after this ACCEPT may the tester run on the new libraries
(`libggml-hip` sha `148c6cbff1979ccadca6afb0e127d9e472088c510a1899f05952de20a15f7e16`
verified on both candidate and stream dists, stream diff only
`libllama-perplexity-impl.so`, tool source restored). Same rules: `bench/run.py`
only, one GPU owner, `gpu-first`, `MemoryMax=27G`, no CPU-heavy jobs, no
`BENCH_ALLOW_BUSY`, no OOM/collateral service kill.

1. **Stage-3e-3 screen (one gate1 ctx8192 streaming run)** against the repeated
   gate0 control `[1]7.3911,` / `PPL = 7.3911 +/- 0.29910`:
   run gate1 with `--ctx 8192 --batch 2048 --ub 1 --chunks 1 --kv q8_0 --dev ROCm0`
   and `GGML_CUDA_MMVQ_FQ=2 LLAMA_IDX_K_RAW=1 GGML_CUDA_FA_SPARSE_QUANT_KV=1`
   on the rebuilt stream dist; confirm streaming path in log (`n_ctx=8192`,
   `batch_size=2048`, `n_seq=1`, `num_batches>1`), new lib sha, no OOM/kill.
   Pass requires the printed line/PPL identical at 4 dp to gate0. Because the
   old gate0 control was recorded on a different library and gate0 device code
   is proven unchanged, also establish same-lib gate0 identity in the
   Stage-3e-4-2 bracket before final acceptance. Fail with unchanged `7.3940` =>
   predicate did not change selection (stop, audit); fail with another value =>
   arithmetic/occupancy issue (stop, do not run matrix).
2. **Stage-3e-4-1 trace16 (`iter35e-trace16-g{0,1}`)**: confirm 1280 sparse q8
   decode calls, grid `(32,48,2)` (`parallel_blocks=12`), workgroup `(32,4,1)`,
   restored LDS `13312` / VGPR near 138–144 / scratch 0,
   `dequantize_block_q8_0_f16<true,true>` absent on gate1, no
   `flash_attn_stream_k_fixup` launches, q8 sparse tile mean back near ~58.5 µs
   and strictly below 75 µs with R4 net work removal positive. If grid Y stays
   14 or tile timing does not recover, stop/re-plan.
3. **Stage-3e-4-2 ctx8192 same-binary bracket `g0,g1,g1,g0`**: all four printed
   per-chunk/PPL numeric lines identical at 4 dp, rc=0, no OOM/service kills,
   lib sha unchanged.
4. **Stage-3e-4-3 ctx12288 bracket `g0,g1,g1,g0`**: all four printed numeric
   lines identical at 4 dp (expected gate0 `4.7690`-class, not old `4.7672`),
   rc=0, no OOM/service kills, row-list/full-cache conversion path behavior
   checked. Any digit drift rejects.
5. **Stage-3e-4-4 full matrix on this exact library**: both-gate
   `FLASH_ATTN_EXT --test` (expect 4719/4719, includes the new head128 deep q8
   cases), targeted `n_kv_max=2051` 4/4 both gates, null + Gemma KLD at control
   floor, trace16 work-removal, Qwen wall d8/d16/d64 order-balanced (only
   `<-3.0 %` bracketed block mean rejects; `±3.0 %` unresolved drift), Gemma q8
   `g0-vs-baseline` 64K/128K and `g1-vs-g0` 64K/128K, Gemma f16 64K, prefill
   guards, invalid-env/GTT, and record the dual HIP+Vulkan build.
6. **Acceptance criterion**: project bar per `bench/docs/TUNING-ROLES.md` /
   Stage-3 (a)–(g): deterministic work removal + bit-exact/same-binary KLD and
   PPL identity + wall non-regression band; all prior Stage-3/3b/3c/3d/3e
   evidence is stale for this library and must not be cited for final
   acceptance. Hard stop 06:30; if 3e-4-2/3e-4-3 exactness pass but the full
   matrix cannot finish, stop/report blocked with no partial acceptance.
