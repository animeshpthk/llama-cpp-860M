# TUNING-PLAN — iter20

## Target

Exact Gemma-4 E4B attention optimization #1 (owner-approved 2026-12-16):
**per-tile leading + trailing KV mask bounds (`KV_min` + `KV_max`), and enable
the existing mask scan for `Q->ne[1] = 512` prefill**. Approximate work
reduction (top-k, block-sparse, KV eviction, linear/low-rank, SWA
substitution, precision reduction) is explicitly **OUT**.

Measured target numbers (Gemma-4 E4B QAT Q4_K_XL, q8_0 KV, shipped gates
`GGML_CUDA_MMVQ_FQ=2 GGML_CUDA_FA_SPARSE_QUANT_KV=1 LLAMA_IDX_K_RAW=1`,
`bench/results/GEMMA4-SWA-UB-2026-12-16.md`, `gpu-first`, sclk max 2996-2997
MHz, per 2048-token prefill):

- `-ub 512` (production; SWA cache 1024 cells): total **2146.3 ms**
  (940.87 ± 3.00 t/s); `flash_attn_ext_f16<256,256,16,4>` (20 SWA layers)
  **114.73 ms** (80 calls), `flash_attn_tile<512,512,8,4>` (4 full layers)
  **126.65 ms** (16 calls), all flash **248.18 ms = 11.6 %** of prefill;
  `mul_mat_q` Q4_0 1578.48 ms = 73.6 %.
- SWA time scales with the `-ub`-dependent SWA cache: 92.60 → 114.73 →
  135.02 ms for 768 → 1024 → 2560 cache cells, confirming masked cells are
  scanned. At production `-ub 512`, `Q->ne[1] = 512`, `Q->ne[3] = 1`,
  `kv_rows` off, so `scan_mask` is **off** today
  (`ggml/src/ggml-cuda/fattn-common.cuh:935-936`), and the existing kernel
  only supports a trailing `KV_max` bound anyway (`fattn.cu:8-81`).
- Depth profile (`GEMMA4-PREFILL-PROFILE-2026-12-16.md`): full-attention
  tile is 11.7 % @d0 → 45.9 % @16K → 84.9 % @128K; SWA is flat ~125 ms.
  Exact masked-block skipping is therefore a d0 lever for SWA and causal
  trailing full-attention blocks; deep-context exact attention work remains
  ideas #2/#3 (`head_dim=512` WMMA and Q8_0 tile config) in CHECKLIST.

## Prior art

Searched 2026-12-16 (upstream `master`, open PRs/issues, merged history,
`halo-box/strix-llama.cpp`; no matching implementation is available to port):

- **Upstream `master` and merged history:** only
  `launch_fattn_mask_to_KV_max` / trailing `KV_max` exists (merged as the
  whole-tile scan/stream-K work of
  https://github.com/ggml-org/llama.cpp/pull/29435, already in our base:
  `fattn.cu:8-81`, `fattn-common.cuh:935-952`, `fattn-tile.cuh:985-1010`,
  `fattn-mma-f16.cuh:1999-2005`, `fattn-vec.cuh:275`). There is **no
  `KV_min`** and no leading mask bound in `git grep` or
  `git log HEAD..upstream/master -- ggml/src/ggml-cuda/fattn*.cu*` (only a
  header split). Verdict: extend the existing primitive; do not duplicate
  PR #29435.
- **PR #28943 (CLOSED, not merged): "hip : skip fully masked KV tiles in
  WMMA Flash Attention"** —
  https://github.com/ggml-org/llama.cpp/pull/28943 . It classifies blocks
  (all-masked / all-zero / general) inside the WMMA path only, with a more
  complex control flow; it is not in the tree and has no measured gfx1152
  comparison. Verdict: **precedent only, not carried**; the generic
  `KV_min`/`KV_max` bounds in tile/MMA/vec are smaller, cover the SWA MMA
  kernel and the full-attention tile kernel, and keep the existing
  scan/compact splitting untouched.
- **PR #34480 (OPEN): row-sparse Flash Attention** —
  https://github.com/ggml-org/llama.cpp/pull/34480 . Different sparse-row
  path, not dense all-masked tile skipping; not adopted (also out of the
  owner's exact scope).
- **PR #29220 (merged, Metal): fixed mask pre-pass OOB boundary for
  non-multiple-of-8 batch** — https://github.com/ggml-org/llama.cpp/pull/29220 .
  Lesson: a mask pre-pass must never read past the mask's valid query rows.
  Our scan condition already requires
  `mask->ne[1]/ncols1 >= ntiles_x` (`fattn-common.cuh:935-936`), and the plan
  keeps that guard and adds padded-tail coverage.
- **`halo-box/strix-llama.cpp`:** no matching flash-attention mask-bound
  PR/commit found; no RDNA3.5 implementation to port.

Because no open/merged generic leading-bound implementation exists, the
homegrown extension is justified; it is exact (skips only blocks whose mask
entries are all `-inf`) and reuses the existing scan/compact scheduling.

## Change

Worktree: fresh `$BENCH_SRC/llama-iter20` (recommended
`/var/home/fine/llama-swap/bench/direct/src/llama-iter20`), branch
`iter20-fa-mask-bounds` based on `89504443d` (`iter16-a1b`). Do **not**
modify or rebuild `$BENCH_SRC/llama-fork-dual` (`tools/kld-stream` at
`fca76e14b`). Tool commit `fca76e14b` may be cherry-picked for KLD only if a
quality shape needs the streaming tool; the planned ubiquitous shapes below
fit the stock cap, so it is optional. Build with the canonical
`bench/build_igpu.sh` dual-backend configuration.

Env gate (default **off** during the iteration, same-binary A/B):

- `GGML_CUDA_FA_MASK_BOUNDS=1` enables both the leading bound and the
  threshold change; unset/0 reproduces today's path (exact same work and
  output). Read once with the repo's cached `getenv` pattern (e.g.
  `static const bool fa_mask_bounds = []{...}();` in
  `fattn-common.cuh`). After acceptance, ship the way other gates do: code
  default 0, add `GGML_CUDA_FA_MASK_BOUNDS=1` to `bench/suite.json`
  `ours-hip` env (`bench/suite.json:14-18`).

### 1. Scan kernel: `ggml/src/ggml-cuda/fattn.cu:8-81`, declaration and launch in `fattn-common.cuh:755-756, 935-952`

Extend `flash_attn_mask_to_KV_max<ncols1>` to emit both bounds (e.g.
`flash_attn_mask_to_KV_bounds<ncols1>` taking `int * KV_min_ptr, int *
KV_max_ptr`):

- Keep the exact existing trailing scan (`fattn.cu:29-56`): starts at
  `(iter_k-1)*FATTN_KQ_STRIDE` and walks down until a 256-column block has a
  finite/non-`-inf` value in any of the `ncols1` query rows; result is the
  exclusive token bound (`block_index+1)*256`, or `0` if every block is
  all-masked.
- Add the symmetric leading scan from `0` upward over the same
  256-column blocks/`ncols1` rows until the first block that is not
  all-masked; result is its token start (`block_index*256`). If trailing
  found none (all masked), set both bounds to `0` without a second pass.
- Reuse the existing `isinf` test/shared `buf_iw` barrier pattern
  (`fattn.cu:22-46`) and the same `mask` base offset
  `fastmodulo(sequence, ne33)*s33 + jt*ncols1*s31` (`fattn.cu:20`), so
  `mask->ne[3]`/shared masks (`ne33`), `s31`/`s33` strides, wrapped SWA
  caches, and `kv_rows` mask columns are all handled exactly as today.
- The scan condition stays memory-safe and unchanged in form:
  `!bias_indexed && !use_sparse && mask && mask->ne[2] == 1 &&
  mask->ne[1]/ncols1 >= ntiles_x && n_kv_cols % FATTN_KQ_STRIDE == 0`, plus
  the threshold clause changed under the gate to
  `Q->ne[1] >= (fa_mask_bounds ? 512 : 1024) || Q->ne[3] > 1 || kv_rows`.
  The `mask->ne[1]/ncols1 >= ntiles_x` guard means partial last query tiles
  read only allocated mask rows (including padded mask rows are tested
  conservatively; they can only prevent a skip, never cause an unsafe one).
  Odd `n_kv_cols` remain gated off. `use_sparse` remains excluded so
  `KV_max_ptr`'s sparse-index list semantics and the
  `KV_max_ptr + iter_j*ne33*ne11` offset in
  `fattn-mma-f16.cuh:1949-1951` are untouched.
- Host allocation in `launch_fattn` (`fattn-common.cuh:808, 947`): add
  `ggml_cuda_pool_alloc<int> KV_min(pool);`; allocate `ne_KV_max` and launch
  the two-output scan only when `scan_mask && fa_mask_bounds`; otherwise
  pass `nullptr` for `KV_min` (gate-off and existing non-scan path remain
  byte-for-byte behaviorally identical). Keep `KV_max` semantics exactly as
  they are (tokens upper bound for dense; list/counts for sparse).
- Main kernel signature (`fattn_kernel_t` in `fattn-common.cuh:44-67`):
  add `const int * KV_min` next to `const int * KV_max`; update the one
  launch call (`fattn-common.cuh:1075-1100`, KV_max at line 1082) and all
  three kernels' `GGML_UNUSED_VARS` lists. Gate-off codegen must be checked
  in the trace (VGPR/scratch); if the extra runtime pointer changes the
  decode path's registers, use a separate template specialization or keep
  the null check outside all inner loops.

### 2. Tile kernel: `ggml/src/ggml-cuda/fattn-tile.cuh:773-1179`

- Add `KV_min_ptr` parameter; `KV_min = KV_min_ptr` (null when sparse/scan
  off). Look up `k_VKQ_min = KV_min ? KV_min[sequence*gridDim.x+blockIdx.x]
  : 0` alongside `k_VKQ_max` (`:985-986`). `gridDim.x == ntiles_x` here
  (stream_k is always false for tile launches, `fattn-tile.cuh:1204,
  1220-1283`).
- In both main-loop branches (`ncols2 == 1 || use_sparse` at `:987-1002`
  and the `ncols2 > 1` branch at `:1003-1010`), skip iterations whose
  `k_VKQ_0 < k_VKQ_min` (all keys below `min` are masked; `min` and
  `max` are 256-aligned and all tile `nbatch_fa` configs are 32/64/128,
  so block iterations align; keep `use_sparse` path unchanged with
  `KV_min == nullptr`).
- Empty/all-masked tile: loops naturally run zero iterations; `VKQ` starts
  zero, `KQ_sum` zero and `KQ_max = -FLT_MAX/2`, so the existing output path
  (`:1114-1165`) writes `fattn_normalize(0,0) = 0` for `gridDim.y == 1`, and
  parallel-block combine handles zero rowsum (`fattn.cu:124-162`: max stays
  -FLT_MAX/2, all scales 0/1 with zero numerator -> 0). Sinks still add the
  denominator before normalizing (`tile.cuh:1084-1112`). Verify this in
  tests rather than assuming.

### 3. MMA kernel: `ggml/src/ggml-cuda/fattn-mma-f16.cuh:1845-2078` (`flash_attn_ext_f16`) and `:1164-1435` (`process_tile`)

- Add `KV_min_ptr` parameter/alias; keep sparse `KV_max` handling
  (`:1883-1884, 1949-1951, 2000-2005`) unchanged.
- For **non-rotate** path only (`constexpr bool rotate = ... > 1` at `:1967`;
  on RDNA3.5 `CP_ASYNC_AVAILABLE` is not defined so `nstages = 0`,
  `rotate = false` for every measured kernel; multi-stage NVIDIA rotation
  keeps today's trailing-only behavior, still exact): compute
  `kb0_min = (KV_min && !rotate) ? KV_min[sequence*iter_j + jt] / nbatch_fa
  : 0` (index uses `iter_j`, not `gridDim.x`, matching existing `KV_max`
  lookups at `:2003,2005,2056,2058`; RDNA configs constrain `nbatch_fa` to
  32/64, all divide 256).
- In both call sites (`while` body `:1999-2018` and final partial path
  `:2053-2065`), apply `range_start = max(kb0_start, kb0_min)` and the
  existing trailing `kb0_stop` trim for the call to `process_tile`, without
  changing the block's original `kb0_start`/`kb0_stop` used for `kbc`
  progression or the `needs_fixup`/`is_fixup` template flags.
- **Empty range after trimming** (all assigned blocks are masked leading or
  trailing, or the whole tile is all-masked): preserve the existing
  `process_tile` contract (`:1372` always executes its last iteration) by
  passing a single fully masked block index instead of a valid block:
  e.g. `[0,1)` when the range is leading-empty (`kb0_min > 0` or all-masked
  `KV_max == 0`) or `[kb0_max, kb0_max+1)` when trailing-empty
  (`kb0_max < iter_k`). A masked block contributes exact zero (all `-inf`
  softmax weights, `KQ_rowsum = 0`) and writes the required zero partial/
  fixup meta/data under the original flags. For non-empty ranges no extra
  iteration is added. (If the implementer prefers a cleaner explicit
  zero-write path in `process_tile`, it must reproduce the same zero/meta
  writes for every `np>1` / `is_fixup` / `needs_fixup` combination; the
  masked-dummy approach is the smaller, lower-risk diff.)
- Do not touch `process_tile`'s rotation/nstages>1 branch for `KV_min`; it
  is not used on RDNA3.5 and avoids re-deriving the rotated
  `nkb_pre`/`nkb_post`/`kb0_max` scheduling (`:1351-1355, 1373-1435`).

### 4. Vec kernel: `ggml/src/ggml-cuda/fattn-vec.cuh:22-45, 275-284`

- Add `KV_min_ptr`; compute `k_VKQ_min = KV_min ? KV_min[sequence*gridDim.x
  + blockIdx.x] : 0`, matching the existing index at `:275`.
- In the loop (`:282-284`) skip chunks whose start+`nthreads` (128 keys)
  lies below `k_VKQ_min` (`continue`; the for-increment still advances
  K/V/mask pointers). All-masked tile leaves zero accumulators and zero
  rowsum; the existing output/combine/sink path (`:419-553`) normalizes to
  zero. Decode with `Q->ne[1]=1, Q->ne[3]=1` never satisfies the scan
  condition, so its work is unchanged.

### 5. Tests: `tests/test-backend-ops.cpp`

Add targeted cases (and register them in both eval and perf lists where
appropriate; link with the existing `test_flash_attn_ext` helpers
`:11113-11398, 16680-16694, 16777-16787`):

- Gemma target SWA shape: head 256/256, `nh=2`, GQA 4 (`nr23={4,1}`),
  `kv=1024`, `nb=512`, q8_0 KV (and F16 sibling), SWA window 512 with
  `pos_shift=0,129` so leading/trailing masked 256-blocks, partial blocks,
  and circularly wrapped cache slots are all exercised at `Q->ne[1]=512`
  (target MMA `<256,256,16,4>` shape).
- Gemma target full-attention shape: head 512/512, `nh=2`, GQA 4,
  `kv=2048`, `nb=512`, q8_0 KV (and F16), causal-style mask with leading
  valid blocks and trailing fully-masked 256-blocks (target tile
  `<512,512,8,4>` shape).
- Deterministic `KV_min`/`KV_max` patterns: (a) all rows have full
  leading and trailing masked 256-blocks; (b) row-varying sliding window
  (each row's visible 512-wide interval shifted, so per-Q-tile bounds
  differ); (c) all-masked query tile (e.g. first 8/16 rows all `-inf`,
  rest valid) -> those rows must be exactly 0; (d) a single all-masked row
  in valid tile; (e) padded partial Q tail: `nb=515` with
  `mask_padded=true` (mask rows padded to 544, scan condition true) and
  `nb=515` unpadded (scan condition false, gate-off path control);
  (f) odd `n_kv_cols` (e.g. `kv=1000`, `nb=512`) and odd cache length
  confirm scan stays off and existing reference matches.
- Shared/broadcast masks with `nb=512`: extend `test_flash_attn_ext_mask_shared`
  (`ne33=1` shared, `ne3` sequences) and include a head-mask case
  (`mask->ne[2] != 1`) to prove scan exclusion; existing `test_flash_attn_ext_swa`
  with `nb=512, kv=1024/1280` and existing stream-K / `kv_rows` cases stay.
- All new cases must pass on CPU reference with `--test` both gate off and
  gate on. Existing full `FLASH_ATTN_EXT` correctness suite count must not
  drop (current base: 4546/4546 before new cases).

## Expected gain

Derived from the measured `ub512` profile, not from the cell fraction:

- **SWA** (`114.73 ms/2048 tok`, 80 calls): the scan bound granularity is
  `FATTN_KQ_STRIDE = 256` tokens (4 cache blocks in the 1024-cell SWA
  cache). Each `ncols1=16` Q tile sees a 512-wide window expanded over 16
  consecutive queries = 527 cells. In a 1024-cell ring the valid window
  touches 3 blocks most of the time and 4 blocks when its start is in the
  last ~14 cells of a block; the all-masked complement (497 cells) can
  therefore contain at most **one** full 256-block. When the window wraps
  around the physical ring the fully masked block can be an **interior**
  block (valid prefix + valid suffix), which leading+trailing bounds cannot
  skip. So the exact skippable fraction is **≤25 % of KV-block iterations**
  (often ~12-25 % depending on head/ring phase), not 50 % of cells. The
  ub256→ub512 regression fit (92.60→114.73 ms for 768→1024 cells) leaves
  only ~4-5 % fixed per-call/Q overhead (~5 ms of 114.73), so SWA kernel
  saving ≈ `0.12..0.25 × 0.95 × 114.73` = **13-27 ms** (central ~20 ms).
- **Full-attention tile** (`126.65 ms/2048 tok`, 16 calls): at d0 the four
  512-token ubatches have caches of 512/1024/1536/2048 cells (2/4/6/8
  256-blocks). For each ubatch, 32 of the 64 `ncols1=8` query tiles have
  the last current 256-block fully masked (32 blocks skipped), out of
  64×2 + 64×4 + 64×6 + 64×8 = 1280 block-iterations across the 4
  ubatches → **128/1280 = 10.0 %** of KV-block iterations. At
  `126.65 × 0.10 ≈` **12.7 ms** (minus small fixed Q/output portion, order
  11-13 ms). At depth the saved blocks are constant per ubatch while total
  blocks grow with `n_kv`, so the fraction falls as `~1/n_kv` (<1 % at
  16K, <0.2 % at 128K).
- **Total d0 estimate:** `13-27 + 11-13 =` **24-40 ms** on 2146.3 ms =
  **1.1-1.9 % e2e**, central **~1.5 %**. The earlier ~50-60 ms/≥3 % SWA
  estimate assumed skipping ~50 % of cells; 256-block granularity and ring
  wrapping make that a cap, not the expectation.
- **Scan/launch overhead:** one extra small launch per `FLASH_ATTN_EXT`
  call (96 calls/2048 tok at d0) and mask reads ≈ `Q × n_kv × 2 B` per
  call (≈100 MB/2048 tok at d0 → ≤1 ms; ≈2 GB at 128K → ~20 ms against
  10.5 s full tile, <0.2 %). Kernel scan reads are coalesced by existing
  block layout; benchmark trace must show the net is positive and overhead
  bounded.
- **Confidence:** the mechanism is exact and the removed iterations are
  countable; the d0 speed bar is tight against the 1.1-1.9 % arithmetic
  (upper end reaches 2 % only if production SWA masks are mostly
  non-wrapping and fixed overhead is small). That is why the matrix below
  includes a trace proving block/time reduction and why a <2 % result is a
  legitimate reject, not something to explain away.

## Test matrix

Tester only (one GPU owner), `bench/run.py` only, `systemd-run --user
--scope -p MemoryMax=27G -p MemorySwapMax=0` enforced by `run.py`; check
no busy llama/rocprof process and `gpu-first` active before starting; no
builds/CPU-heavy work beside a measurement; record in-run sclk mean/max.

Model override: `run.py k/logits/ppl` have no `--model` flag (`run.py:926-961`,
`1649-1779`); `benv.py` gives exported env precedence (`benv.py:9,58-70`), so
export
`BENCH_MODEL=/var/home/fine/gitclones/llama.cpp/models/gemma-4-E4B-it-qat-UD-Q4_K_XL.gguf`
for the Gemma arms. For `run.py p`, pass the same path via `--model`.
All arms use q8_0 KV, `-fa on`, `ROCm0`, shipped gates
`GGML_CUDA_MMVQ_FQ=2 GGML_CUDA_FA_SPARSE_QUANT_KV=1 LLAMA_IDX_K_RAW=1`.
Same binary
`$BENCH_SRC/llama-iter20/build/bin/` for control (`GGML_CUDA_FA_MASK_BOUNDS=0`)
and test (`GGML_CUDA_FA_MASK_BOUNDS=1`).

1. **Correctness (`test-backend-ops`, both gate values):**
   ```bash
   IT=/var/home/fine/llama-swap/bench/direct/src/llama-iter20/build/bin
   for g in 0 1; do
     bench/run.py op iter20-fa-off-$g "$IT/test-backend-ops" FLASH_ATTN_EXT \
       --test --dev ROCm0 --env GGML_CUDA_FA_MASK_BOUNDS=$g
   done
   ```
   plus focused `--case` runs on each added bounds/SWA/all-masked/padded/
   wrap/q8_0 case for both gates; require pass count = total (including
   new cases) on both arms. Record any existing `FLASH_ATTN_EXT` divergence
   vs base as a blocker.
2. **KLD/PPL same-binary gates (q8_0 both arms, same `-c`, `--batch`,
   `--ub`, `--chunks`, corpus):**
   - Gemma target shape, `-c 1536 --chunks 1 --batch 512 --ub 512` (three
     512-token ubatches at positions 0/512/1024, SWA cache 1024 wraps,
     leading+trailing bounds and full causal trailing bounds exercised):
     ```bash
     BENCH_MODEL=/var/home/fine/gitclones/llama.cpp/models/gemma-4-E4B-it-qat-UD-Q4_K_XL.gguf \
     bench/run.py k iter20-gemma-kld1536 "$IT/llama-perplexity" "$IT/llama-perplexity" \
       --ctx 1536 --chunks 1 --batch 512 --ub 512 --kv q8_0 --dev ROCm0 \
       --env-base GGML_CUDA_MMVQ_FQ=2 --env-base GGML_CUDA_FA_SPARSE_QUANT_KV=1 \
       --env-base LLAMA_IDX_K_RAW=1 --env-base GGML_CUDA_FA_MASK_BOUNDS=0 \
       --env-test GGML_CUDA_MMVQ_FQ=2 --env-test GGML_CUDA_FA_SPARSE_QUANT_KV=1 \
       --env-test LLAMA_IDX_K_RAW=1 --env-test GGML_CUDA_FA_MASK_BOUNDS=1
     ```
     Stock tool memory reserve is ~`n_ctx × n_vocab × 4` only when
     `num_batches > 1` (`tools/perplexity/perplexity.cpp:520-532`); at
     Gemma vocab (~256K) and ctx 1536 this is ~1.6 GiB, well under 27G;
     no streaming tool cherry-pick needed. If deeper Gemma KLD is later
     wanted, cherry-pick `fca76e14b`.
   - Gemma routine AGENTS shape: same command with `--ctx 512 --chunks 4
     --batch 512 --ub 512` (ctx512/batch512 keeps `n_seq=1`, so each
     chunk's ubatch is exactly 512 tokens; `--batch 2048` would make four
     sequences in one decode batch).
   - Qwen4 regression gate (default `BENCH_MODEL`): `run.py k` at
     `--ctx 512 --chunks 4 --batch 512 --ub 512 --kv q8_0 --dev ROCm0`
     gate off vs on; generic change also affects dense Qwen prefill at
     `Q->ne[1]=512`.
   - Decode PPL (same-binary, gate off/on) optional/cheap check on Qwen:
     `run.py ppl ... --ctx 12288 --ub 1 --chunks 1`; expected bit-exact.
   - Gate floor: mean KLD 0.000000, max ~4.3e-5, top-p 100 % on every
     shape (exact expectation; verify, do not assume).
3. **Speed matrix (same binary, gate off control vs gate on; `pp2048` and
   `tg128`, q8_0, Gemma `BENCH_MODEL`):**
   - Primary order-reversed pairing at **d0** and **d16K**: four `run.py b
     abs` invocations per depth in A/B/B/A order (separate tags,
     `--reps 5`), e.g.
     `bench/run.py b abs iter20-d0-off1 "$IT/llama-bench" 0 --pp 2048 --tg 0 --kv q8_0 --dev ROCm0 --reps 5 --env GGML_CUDA_FA_MASK_BOUNDS=0 --env ...`
     then `on1`, `on2`, `off2` (repeat reversed B/A/A/B if needed to reach
     stable sclk max ≥2990 MHz and CI ≤1 %).
   - Depth ladder **0/16K/64K/128K** (`--d` 0,16384,65536,131072) using a
     plan JSON `/tmp/opencode/iter20-suite.json` with two builds (same
     binary, `label` off/on, env arrays including
     `GGML_CUDA_FA_MASK_BOUNDS=0/1`), `kv: q8_0`,
     `depths: [0,16384,65536,131072]`, `tg_depths:
     [0,16384,65536,131072]`, run
     `bench/run.py suite iter20 "$IT/llama-bench" --plan
     /tmp/opencode/iter20-suite.json --only prefill,tg --reps 5`
     (alternates arm order across depths; use the A/B/B/A runs above as the
     primary d0/d16K paired evidence); `tg128` at all four depths checks
     decode no-regression (scan is disabled at decode; verifies the extra
     null pointer does not change codegen).
   - If budget forces a trim, do not drop d0/d16K paired rows or tg128 at
     16K/64K; 64K/128K prefill rows are for deep no-regression and scan
     overhead.
   - **Owner request (2026-12-16): ubatch sweep, `-ub` 256 → 4096.** At d0
     run same-binary gate-off vs gate-on order-reversed pairs (`--reps 5`)
     for `-ub` 256, 512, 1024, 2048, 4096, holding `--batch 4096` on every
     arm. `llama_context` clamps `n_ubatch = min(n_batch, n_ubatch)`, so
     `run.py b --batch 4096` is required or `-ub 4096` would silently run
     as 2048. The SWA cache grows with `n_swa + n_ubatch` while the valid
     window stays 512, so bounds skipping may scale with `-ub`; report each
     ub point's gate-off/on pair and sclk, and if budget permits repeat the
     sweep at d16K for at least 256/512/2048/4096. Use `run.py b abs` with
     `--ub N --batch 4096`; do not change existing `--batch` defaults for
     the primary matrix.
4. **Traces to prove removed work (`run.py p`, rocprofv3, marker
   softcap_f32, family Gemma marker once per batch):**
   - Paired gate off/on at **d0** and **d16K** (`-r 3`, `--pp 2048 --marker
     softcap_f32 --model <gemma path>`), and paired at **128K** with
     `--allow-deep-trace` if session budget permits (the 128K trace alone
     is ~8-9 min per arm; d0/d16K are the decision evidence).
   - Expect SWA `flash_attn_ext_f16<256,256,16,4>` and full
     `flash_attn_tile<512,512,8,4>` timed bins down; confirm scan kernel
     time/launch overhead and that no new kernel appears inside timed bins
     beyond the expected mask-bounds scan. Report per-kernel mean timing
     and call counts, plus sclk.
5. **Optional op perf:** `bench/run.py op ... FLASH_ATTN_EXT --case "<new
   target shape params>"` for the Gemma SWA/full cases gate off/on to show
   per-kernel µs/run drop independently of e2e.

## Accept criteria

Per `bench/docs/TUNING-ROLES.md` §What counts as an accept:

1. **Quality (mandatory, both gate arms):** same-binary KLD/PPL gates
   exactly at the control floor — mean 0.000000, max ~4.3e-5, top-p 100 % —
   on Gemma `-c1536 --chunks1 --batch512 --ub512`, Gemma `-c512 --chunks4
   --batch512 --ub512`, and Qwen4 `-c512 --chunks4 --batch512 --ub512`,
   q8_0 KV both arms. Decode PPL identical if run.
2. **Correctness (mandatory):** `test-backend-ops -o FLASH_ATTN_EXT --test`
   full pass on both gate off and gate on, including all new bounds, SWA
   wrap/shift, all-masked, partial/padded tail, odd `n_kv`, shared/broadcast
   and q8_0 cases.
3. **Speed (primary):** `pp2048` at **d0**, order-reversed paired mean
   gain **≥2 % e2e** over the same-binary gate-off control (both paired
   orders positive; sclk max ≥2990 MHz or repeat). The gain is expected to
   be shallow/depth-dependent: at d16K/64K/128K require **no regression**
   (paired delta within ±1 % / CI; scan overhead not eating the baseline),
   and `tg128` no regression at 0/16K/64K/128K.
4. **Removed-work proof (mandatory):** trace shows SWA and/or full tile
   timed-bin drop and fewer 256-block iterations; scan kernel + extra
   launches bounded (<~2 ms/2048 tok at d0, <0.3 % at 128K); no CPU/GPU
   overhead regression (no extra host loop/copy, no VGPR/occupancy change
   on the gate-off decode path).
5. **Exception conditions:** none claimed under TUNING-ROLES' capacity
   exception — this change is bit-exact and strictly removes GPU work but
   frees no GTT/VRAM capacity and adds a small scan launch. It is accepted
   only if the ≥2 % d0 speed bar and all mandatory gates hold. If d0 is
   <2 % (even if bit-exact/removed-work), the reviewer/planner verdict is
   reject/no-ship unless the owner explicitly waives the bar after seeing
   the evidence.
6. **Post-accept (not before):** add the diff to `patches/` as the next
   series entry (entry 10 after the current 9; do not edit the series from
   this planner step until accepted), one line in `patches/manifest.tsv`
   (`no-pr` plus justification, since upstreamability is backburnered while
   PR #34900 is open and upstream PR/comment requires owner approval), add
   `GGML_CUDA_FA_MASK_BOUNDS=1` to the `ours-hip` env in `bench/suite.json`,
   update `bench/docs/STACK.md` / `bench/docs/HISTORY.md`, and per AGENTS
   rule 9 update `BENCHMARKS.md` and the README headline/table rows with
   the shipped-gate refresh numbers/flags/date/base in the same session.
   Do not open or comment on any upstream PR without owner approval; do not
   cite upstream PR/issue numbers in commit messages.

## Risks and falsifiers

- **Ring-wrapped SWA masks put the all-masked block in the middle** of the
  1024-cell physical cache (valid prefix + valid suffix); `KV_min`/`KV_max`
  cannot skip a middle block. This is the main risk to the 2 % bar and is
  why the bound estimate is 12-25 % of SWA blocks, not 50 %. Falsifier:
  trace shows <~20 % SWA KV-loop drop, or d0 e2e <2 %. No hacky middle-gap
  scan in this change; report back to planner.
- **256-block granularity** caps SWA skip at ≤1 of 4 blocks (527-cell
  union < 2×256 complement); even an unwrapped window never removes half
  the blocks. Falsifier: measured kernel time drop inconsistent with
  removed block count.
- **Scan overhead / extra launch at depth** (mask reads `Q × n_kv × 2 B`
  per call, one scan launch per FA call) could offset the small deep
  gain. Falsifier: d16K/64K/128K paired regression, or trace scan kernel
  time > overhead budget. Next plan would revisit threshold/gating
  generically (never a model-shape hack).
- **MMA stream-K/fixup trimming:** leading trim must preserve original
  `needs_fixup`/`is_fixup` flags and must not process a valid block in an
  empty stream-K segment; dummy masked-block handling must write zero
  meta/data for every split. Rotation multi-stage (`nstages>1`) is left
  untouched (target RDNA3.5 has `nstages=0`, `rotate=false`) to avoid
  re-deriving its wrapped scheduling. Falsifier: any `test-backend-ops`
  mismatch on non-uniform stream-K shapes, non-finite output, or KLD
  deviation at fixup shapes.
- **All-masked output / sinks / parallel combine:** skipped tile must
  write zero, not uninitialized or stale fixup values; MMA `process_tile`
  assumes a last iteration and tile parallel combine assumes rowsum 0
  normalizes to 0. Tests include all-masked tile/row/sink cases on both
  tile and MMA shapes. Falsifier: NaN/nonzero on all-masked rows or KLD
  mismatch.
- **Padded/partial query rows and mask OOB:** scan must read only
  allocated mask rows (`mask->ne[1]/ncols1 >= ntiles_x` guard) and treat
  padded rows conservatively. Falsifier: padded `nb=515` test mismatch or
  memory/validation error; odd `n_kv_cols` must leave scan off.
- **Gate-off codegen:** adding a runtime pointer parameter to
  `fattn_kernel_t` can change RDNA register allocation even when null
  (iter15 precedent: runtime gate raised VGPR 176→232). Falsifier: decode
  `tg128` regression or trace VGPR/scratch increase on gate-off; mitigation
  is a separate template instantiation/`if constexpr` path if observed.
- **Model/tool cap trap:** `run.py k` has no `--model`; forgetting
  `BENCH_MODEL` silently runs Qwen4. With stock perplexity tool, avoid
  large `n_ctx` KLD (`n_ctx × n_vocab × 4` reserve); use ctx 1536/batch
  512 or cherry-pick `fca76e14b` only if needed. `llama-bench` adds model
  load each `b abs` invocation; keep depth fills/thermal state matched and
  record sclk max, discard rows below ramp/max-clock expectation.
- **Shallow-only gain:** even if d0 reaches 2 %, at 16K/64K/128K the full
  tile dominates and the bound skip shrinks as `~1/n_kv`; do not expect
  deep e2e gains and do not extrapolate d0 to depth.

## Next if it fails

Do not improvise a new mechanism in the iteration branch. Return to
planner with raw evidence and re-rank:

- If d0 gain is between ~1 % and 2 % (or <2 % due to wrapped/interior SWA
  blocks) and all quality/tests pass: reject per the speed bar; report the
  measured removed-work fraction and choose the next exact attention target
  from CHECKLIST: **#2 enable/validate existing RDNA WMMA path for
  `head_dim=512`** (full tile is 84.9 % @128K / 45.9 % @16K and currently
  falls back to `<512,512,8,4>` tile; `fattn.cu:1145` excludes `Q->ne[0] >
  256` from WMMA dispatch) or **#3 tune Q8_0 tile config for
  `head_dim=512`** (RDNA Q8_0 tile configs stop at 256 in
  `fattn-tile.cuh`), both planned as separate arms with their own KLD/PPL.
- If SWA gains are eaten by scan/launch overhead or ring-wrap neuters the
  bound: report that exact finding; if a future generic approach is
  proposed (e.g. finer bound granularity or multiple ranges), it needs a
  fresh prior-art check and plan, not an inline tweak here.
- If `test-backend-ops` or KLD fails on stream-K/all-masked/padded cases:
  send back to implementer to fix the bound/empty-range handling (same
  plan, no scope change); if rotation/stream-K cannot be made exact without
  a larger rewrite, narrow the enablement to the exact non-rotate path
  supported by evidence and re-plan; never ship a numerical deviation.
