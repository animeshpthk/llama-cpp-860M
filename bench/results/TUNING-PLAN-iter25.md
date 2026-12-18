# TUNING-PLAN — iter25

## Target

**Gemma-4 E4B deep prefill on HIP: the dense Q8_0/Q8_0 `head_dim=512` GQA-4
full-attention tile (`flash_attn_tile<512,512,8,4,Q8_0,Q8_0>`), specifically
its in-tile Q8_0 K/V loader.** This iteration is narrowed to **one non-config
mechanism**: replacing the generic byte-strided q8_0 dequant loader with a
warp-coalesced 32-bit loader for dense Q8_0/Q8_0 half2 tile kernels, behind an
env gate default off. No config retune of the D=512 row, no WMMA retry, no
ncols arm, no q8_0→f16 conversion in this branch.

Why this is still the largest remaining deficit (number, not opinion):

| depth | total ms / pp2048 | full `flash_attn_tile<512,512,8,4,Q8_0,Q8_0>` ms | share | pp2048 t/s |
|---:|---:|---:|---:|---:|
| 0 | 2122.3 | 127.5 | 6.0 % | 955.2 |
| 16K | 3534.4 | 1489 | **42.1 %** | 575.7 |
| 64K | 7453.6 | 5417 | **72.7 %** | 273.8 |
| 128K | 12592.7 | 10547 | **83.8 %** | 162.2 |

(`bench/results/GEMMA4-PREFILL-PROFILE-2026-12-16.md`, Gemma-4 E4B QAT
Q4_K_XL, q8_0 KV, `-ub 512`.) The tile grows linearly (~80 ms per 1K depth)
while matmul (1575–1589 ms), SWA (~127 ms), elemwise (~240 ms) and quantize
(~84 ms) are flat. At 128K it is 10.55 s of 12.59 s and effective ~1.66 TF
against the measured FP16 practical roof 4.3 TF / q8_0 MMQ 5.5–5.8 TF.

**Diagnostic (2026-12-18):** one-rep `run.py server` `-np` scaling at
pp8192@d0 on the baseline gave aggregate prompt t/s **824.3 / 827.4 / 846.9**
for np 1 / 2 / 4 (prompt_n ~6663/stream; sclk mean rose 2100→2687 MHz), i.e.
flat. Single-stream prefill already fills the issue/occupancy slots; adding
streams does not lift throughput. Raw: `$BENCH_ROOT/results/runs/np-scale-d0-pp8192-np{1,2,4}/`.

Static baseline metadata (`bench/results/RDNA35-ISA-ROOFLINE-2026-12-18.md`,
`bench/results/TUNING-EVIDENCE-iter24.md`, HEAD `98ab422e0`):

- **Q8_0/Q8_0 D=512 tile:** 167 VGPR, 0 spills, 0 B private, 59,392 B LDS,
  12,999 static instructions: 2,048 `v_dot2_f32_f16`, 4,096
  `v_pk_fma_f16`, 659 LDS ops, 537 `s_waitcnt`, 26 `s_barrier`, **0 WMMA**.
- **F16/F16 same-shape sibling:** 176 VGPR, 0 spills, same 59,392 B LDS, same
  2,048 dot2 + 4,096 pk_fma counts, **11,118 static instructions**.
- Q8_0 adds **+1,881 static instructions (~+16.9 %)** over F16 for dequant,
  yet on the decisive op q8_0 is **169,036.59 us/run** vs F16 **173,693 us**
  (q8_0 is 2.7 % faster despite the extra instructions).

The baseline q8_0 loader (`ggml_cuda_fattn_load_tile_dequant`, from merged
#31234) does, per 8-value chunk,
`ggml_cuda_memcpy_1<8,2>(qs, x[ib].qs + iqs)` — **four 2-byte loads** because
the `block_q8_0` row pitch is only 2-byte aligned — plus a separate 2-byte
`x[ib].d` scale load, then scalar `make_half2` conversion/multiply. Per thread
per 128-row KV-tile iteration the D=512 ncols=32 config executes 64 such chunks
(32 K + 32 V), i.e. ~320 loader load instructions plus scale/convert work. The
loader is the largest non-math instruction block in the hot loop; the kernel is
not bandwidth-bound (Vulkan/FA-BACKEND-GAP ruled out bytes; F16 doubles KV row
bytes yet the isolated op is only 2.7 % slower), so load-instruction count,
L1/L2 transaction inefficiency and latency stalls are the falsifiable target.

## Prior art

Checked 2026-12-18 (read PRs/commits; no writes, comments or pushes):

1. **PR #31234, merged `fe1563f36` (2026-12-14)** —
   https://github.com/ggml-org/llama.cpp/pull/31234 — “CUDA: use q4_0 and q8_0
   K/V in the tile kernel”. This is the current baseline loader path:
   `flash_attn_load_tile_dequant` + `dequantize_V_q8_0<half,8>` in
   `fattn-common.cuh`, with config rows only up to D=256; D=512 q8_0 reaches
   the tile via the F16-fallback config row. The PR author explicitly noted
   RDNA3 was not measured. **Need in worktree:** verify
   `git merge-base --is-ancestor fe1563f36 HEAD` in the baseline worktree
   before relying on this loader's exact lines; if absent/different, return to
   planner.
2. **PR #30792, open (rebased/narrowed 2026-12-16 to f16-K/q8_0-V)** —
   https://github.com/ggml-org/llama.cpp/pull/30792 — native q8_0 KV in the
   flash-attn tile kernel; its q8_0 loader discussion (comments Oct 19–26,
   Nov 25, Dec 10) is the prior art for the native in-tile loader now in
   #31234. Reported gfx1151 decode gains (+19.0 % @16K, +61.9 % @64K) are for
   routing decode to the native TILE path instead of VEC/f16 scratch, not for
   the coalesced loader on D=512 prefill; not directly adoptable as a prefill
   win.
3. **`ftulabs/momonga-llama.cpp` commit `33989fc` (2026-11-18)** —
   https://github.com/ftulabs/momonga-llama.cpp/commit/33989fc07db1548c359adeacf3cd9c6f05a3b8b9
   — carries a **warp-coalesced q8_0 KV tile loader** on top of #30792:
   `uint32_t` loads + `__shfl_sync` + magic-bias half conversion
   (`__byte_perm`, `-1152` half bias), reported **REG 73, STACK 0 at DKQ=128**
   and q8_0/q8_0 `tg128` **19.52 → 22.88 tok/s @d4096, 15.33 → 19.09 @d8192,
   10.74 → 14.06 @d16384 (+30.9 %)** with `PPL=2.5998 ± 0.04013` unchanged.
   Caveats: measured on **sm_72 Volta (NVIDIA)**, and the fast path only
   specialises `J=64` and `J=128` decode tile widths. It is therefore **not
   adopted as-is**; it supplies the mechanism (coalesced word loads, shuffle
   scale distribution, exact int8→half magic-bias conversion) that this plan
   generalises to the D=512 prefill tile widths (`J=nbatch_K=64` for K,
   `J=DV=512` for V) and measures on gfx1152. No RDNA3.5 measurement of this
   loader exists.
4. **Issue #30838, open** — https://github.com/ggml-org/llama.cpp/issues/30838
   — the D=512 RDNA perf gap. Comments through Dec 17 report D=512 tile vs
   D=256 MMA (~4.4× elapsed for 2× work on gfx1200), and the existing RDNA
   D=512 WMMA config rows are 20 % slower on isolated D=512; the small
   D=512 MMA loader reorder was only ~3 % on the MMA kernel, not the tile
   loader. No D=512 tile loader improvement or PR exists.
5. **Other open/merged checks:** PR #28102 (merged, RDNA4 D=256 configs and
   stream-k/orchestration) does not touch D=512; PR #35041 (open, GQA-6 column
   padding for small batches) is a dispatch padding arm, not a q8_0 loader;
   PR #34262 (DKQ=112 stride) is unrelated; PR #34629 (HIP MMA masked no-GQA)
   is D≤256; PR #32741 (sparse tile, carried) is decay-sparse, not Gemma dense;
   PR #20998 (merged, D=512 tile support) supplied config rows only.
6. **`halo-box/strix-llama.cpp`** — README carry list advertises “WMMA path
   for D=256 prefill at depth, Q8_0 KV tile kernel for decode”; its q8_0 tile
   path is restricted to `Q->ne[1] == 1` and head sizes 64/128/256
   (`fattn.cu:597-609` in the reference tree), and it has no coalesced q8_0
   prefill loader. No port available.
7. **Our closed routes (do not retry):** iter21 D=512 WMMA existing config
   1.839× slower (`TUNING-EVIDENCE-iter21.md`); iter24 D=512 q8_0 ncols32 vertical
   config probe cfg0 169.04 ms, cfg1 188.41 ms, cfg2/cfg3 1,042/1,065 ms
   (`TUNING-EVIDENCE-iter24.md`) — D=512 config retune exhausted. Direct
   q8_0→f16 conversion + F16 tile is already falsified by the iter24 sibling
   (F16 173.69 ms vs q8_0 169.04 ms before any conversion cost; Vulkan
   conversion measured ~1.2 % at 128K). Tile scheduling/L2 is not selected:
   F16 doubles row bytes yet costs only 2.7 % on the op, so DRAM/L2 bytes are
   not the limiting wall, and forced split-K=2 removal saves only the combine
   kernel/24 MB per call (<0.5 % arithmetic).
8. **Why coalesced loader beats the listed alternatives:** coalesced loader is
   a non-config device-code mechanism with a published measured precedent and
   exact conversion; ncols=16 is still a dispatch/config-row arm (existing F16
   row `(512,512,16,256,4,64,64)`, occupancy 4) and is left as a re-ranked
   fallback only; q8_0→f16 is falsified; L2/scheduling is unsupported by the
   F16 byte contrast and split-K combine arithmetic. No config table change
   or model/shape constant is required.
9. **Gemma-specific upstream/strix follow-up audit (2026-12-18):** upstream
   Gemma-4-titled work is already in the baseline: `6cb3e672e` (#31356)
   `gemma4: graph optimizations (massive gains on pp for E2B and E4B)` — prunes
   unused prompt rows before KV-shared layers and folds PLE scaling; `184862801`
   (#32342) `gemma4: Optimized prompt processing for multi-seq queries` — skips
   unused query rows for multi-sequence batches (our `-np` diagnostic already
   runs this base and was flat); `ce8caa6e6` (#29152) `CUDA: tune FA for Gemma 4
   on Ampere or newer` — NVIDIA selection/tile sizes, not HIP D512 tile loader;
   `c350a40bb` (#28450) SYCL D512 gqa-8 dispatch fix only. All four are
   ancestors of baseline `98ab422e0`. No open Gemma-titled upstream HIP/ROCm
   prefill or coalesced D512 loader PR/issue was found. `halo-box/strix-llama.cpp`
   has no Gemma-titled PR/issue; its `q8_0_KV` tile loader is decode-only
   (`Q->ne[1] == 1`) and the local `gfx1152-retune` branch (`02958fb6`) only
   flips gfx1151→gfx1152 guards/LDS sizing, so it has no prefill coalesced
   loader to port.

## Change

**Hypothesis.** For dense Q8_0/Q8_0 half2 tile kernels, the generic
`flash_attn_load_tile_dequant` loader's 2-byte strided global loads, redundant
per-chunk scale loads and scalar half conversion are a material share of the
~12,999-instruction, 1.66 TF hot loop; replacing them with warp-coalesced
32-bit reads + shuffle scale distribution + exact magic-bias half conversion
(same shared `KV_tmp` half2 layout and same downstream math) will reduce
loader load instructions/transactions by ~2.3× and expose a measurable op and
e2e win while remaining numerically identical.

Files (in a fresh iteration worktree from baseline `98ab422e0`; do not modify
`igpu-build` or `build-igpu/bin`):

- `ggml/src/ggml-cuda/fattn-common.cuh`: add a dense Q8_0→half2 coalesced
  loader helper/specialisation alongside, **not replacing**, the existing
  `flash_attn_load_tile_dequant`. The baseline generic loader remains the
  fallback for every path/type/shape that is not eligible. Keep the exact
  `block_q8_0` row/stride addressing and `KV_tmp` offsets (including
  `cpy_ne` padding and oob zero-fill).
- `ggml/src/ggml-cuda/fattn-tile.cuh`: thread a compile-time
  `use_coalesced_q8_loader` selection into the dense Q8_0/Q8_0
  `flash_attn_tile_iter_KQ` / `flash_attn_tile_iter` calls (or add a parallel
  loader selection that leaves the baseline off-path kernel symbol/codegen
  unchanged). The coalesced path writes identical half2 values to the same
  `KV_tmp` positions; no new LDS, no new registers expected, no change to
  math, softmax, masks, split-K or combine.
- `ggml/src/ggml-cuda/fattn-tile.cu`: host dispatch gate, cached once like
  existing env gates:

  - **Gate:** `GGML_CUDA_FA_TILE_Q8_COALESCED` — unset/`0`/invalid = unchanged
    baseline kernel/loader (identical launch, symbol/off path); `1` = select
    coalesced loader.
  - **Eligibility (generic, no model/layer/shape constants):** `type_K ==
    Q8_0 && type_V == Q8_0`, dense (`!use_sparse && !use_kv_rows &&
    !bias_indexed`), `fast_fp16_available`/half2 accumulation (already the
    q8_0/Q8_0 compiled path), and the loader's generic alignment/length
    conditions: K/V tile row width and `nbatch_K`/`DV` divisible by 64
    (`QK8_0*2`), row pitch/pointer 4-byte aligned, `j_0` 64-aligned. Anything
    else (other head sizes whose row pitch is not 4-aligned, sparse, indexed
    bias, etc.) falls back to the existing generic loader even with gate=1.
  - Off path must keep the exact baseline kernel instantiation/codegen: verify
    symbol/launch/VGPR/spills/LDS/static counts on gate=0 against baseline,
    and do not add an always-on runtime branch inside the hot loop (select
    kernel/loader at compile-time dispatch; keep the baseline kernel name/path
    unchanged for gate=0).
  - No `need_f16`/allocation change (`need_f16_K/V=false` as today); no GTT /
    scratch change.

**Loader mechanism (to be implemented exactly, not hand-waved):**

- For each dense Q8_0 tile row segment of **64 values = 2 `block_q8_0`
  blocks** (64 int8 `qs` bytes + 2 half scales = 68 bytes, 4-byte aligned),
  use a 16-lane half-warp pattern (from the ftulabs prior art, adapted to the
  baseline `block_q8_0*` pointer/block-stride addressing): lanes read
  coalesced `uint32_t` words covering the segment (16 words + one tail word at
  the lane-15 boundary), use `__shfl_sync` to broadcast the two scales from the
  words that contain them, reconstruct each lane's 4 signed int8 values,
  convert with the exact magic-bias method
  (`qs4 ^ 0x80808080` → `__byte_perm` into half bits `0x6400|u` → `__hadd2`
  with `-1152.0h` gives exact integer `q` for every int8 [-128,127] → same
  `__hmul2(d, q)` as baseline), and write the same `uint2`/half2 pair layout to
  `tile_KV` (`row_h2 = J/2 + padding`).
- K loader (`J=nbatch_K=64` at the D=512 config): 16 lanes per row, two rows
  per warp (half-warps), one 64-value segment per row — exactly the prior-art
  J=64 pattern adapted to block strides; tile rows 128, nbatch_fa=128.
- V loader (`J=DV=512`, `I=nbatch_V=16`): loop 8 segments of 64 values per row
  with the same half-warp primitive (or equivalent lane mapping) so all 512
  V values per row are covered with identical `KV_tmp` layout.
- Preserve all baseline semantics: `oob_check` rows `i >= i_sup` zero-fill the
  same full row/segment; `j_0` handling; K/V strides in `block_q8_0` units;
  no change to the following `_syncthreads` calls or shared-memory sizes.
- Numeric exactness is a requirement: for every int8 and half scale, the
  bytes written to `KV_tmp` must equal the baseline `dequantize_V_q8_0` output
  bit-for-bit (same `__hmul2(d_h2, q)` operation); no approximate conversion,
  no different accumulation order.

**Stage 0 build/test-only fixture:** To measure the decisive single op, the
worktree may add the same test-only perf/eval registration used by iter24 for
`(hsk=512,hsv=512,nh=2,nr23={4,1},kv=33280,nb=512, q8_0/q8_0)` and a small eval
sibling `(kv=512,nb=8)` (plus F16 sibling for calibration), removing perf
fixture before the production commit unless the reviewer wants it kept as
generic test coverage. Confirm against the baseline's split
`tests/test-backend-ops/attention.cpp` that the case filter is unique and is a
contiguous literal substring of the printed vars line (iter24 reviewer
Finding 1/2: `run.py op --case` is a regex for test-backend-ops and a literal
row substring for perf; do not use comma-separated field orders).

## Expected gain

Arithmetic from the measured profile. For a tile speedup `r = t_old / t_new`,
e2e prefill gain `= s · (1 - 1/r)` with `s` the full-tile share above:

| depth | share s | r=1.04 | r=1.05 | r=1.07 | r=1.10 |
|---:|---:|---:|---:|---:|---:|
| 0 | 6.0 % | +0.23 % | +0.29 % | +0.39 % | +0.55 % |
| 16K | 42.1 % | +1.62 % | +2.00 % | **+2.75 %** | +3.83 % |
| 64K | 72.7 % | +2.80 % | +3.46 % | **+4.75 %** | +6.61 % |
| 128K | 83.8 % | +3.22 % | +3.99 % | **+5.48 %** | +7.62 % |

- To clear the project's **+2 % paired e2e bar** at 16K needs r≥1.050, and at
  128K needs only r≥1.025. Stage-0 continuation gate is therefore **r≥1.07**
  on the decisive op (both interleaved directions), leaving margin above the
  shallowest deep bar; anything below 1.07 stops before the full matrix.
- **Primary prediction:** the coalesced loader removes ~50–55 % of loader load
  instructions (and the 4× redundant scale reads: 16 B→4 B unique scale bytes
  per 64 values) in a loop where q8 dequant adds 1,881 static instructions
  (~16.9 %) over the F16 sibling and the kernel is latency/issue-limited
  (167 VGPR, 0 spills, only 2 blocks/WGP = 4 warps/SIMD, 537 static
  `s_waitcnt`, 659 LDS ops, 0 WMMA). Expected **r ≈ 1.04–1.08** (occasionally
  ~1.10 if L1/L2 transaction pressure dominates); confidence moderate. The
  decisive op must show it; no claim is made from static counts alone.
- Because the change is bit-exact and reduces instruction/load work but frees
  no ≥100 MB capacity (same 59,392 B LDS, no scratch, no allocation change),
  **no below-bar or capacity exception is pre-registered**; below the +2 %
  e2e bar it is rejected/no-ship (a neutral bit-exact instruction cleanup is
  not a capacity return).

## Test matrix

All GPU work is run by the **tester subagent only** (one GPU owner), through
`bench/run.py` only, with `gpu-first` active (`tuned-adm active` says
`gpu-first`, `/sys/firmware/acpi/platform_profile` = `performance`), no
build/CPU-heavy job beside any arm, `MemoryMax=27G`/`MemorySwapMax=0`
intact, no `BENCH_ALLOW_BUSY`, and no stale GPU processes. Use
`-r 5` for reportable rows; record binary SHA, `sclk` mean/max, raw tags under
`$BENCH_ROOT/results/runs/`. Env gates held fixed on both arms where relevant:
`GGML_CUDA_MMVQ_FQ=2 LLAMA_IDX_K_RAW=1` (do not add the dropped
sparse-quant gate). Gate under test: `GGML_CUDA_FA_TILE_Q8_COALESCED=0/1`.
Model:
`GEM=/var/home/fine/gitclones/llama.cpp/models/gemma-4-E4B-it-qat-UD-Q4_K_XL.gguf`
(export `BENCH_MODEL="$GEM"` for `k`/`ppl`; pass `--model "$GEM"` to `p`).

**Tier 0 — build and precondition (implementer + reviewer, no GPU unless
dispatched to tester).**

- Fresh worktree from baseline `98ab422e0`; verify `git merge-base
  --is-ancestor fe1563f36 HEAD` and inspect the actual
  `flash_attn_load_tile_dequant`/`dequantize_V_q8_0` lines; if the baseline
  differs from the plan's loader description, stop and return to planner.
- Canonical dual build `bench/build_igpu.sh` in `steambox`; report rc, binary
  SHA, and static metadata (VGPR/spills/LDS/static instruction counts) for
  D=512 q8_0 tile kernel gate=0 and gate=1; verify gate=0 matches baseline
  metadata and no spills/VGPR regression on gate=1 (and build/object count
  overhead acceptable).
- Verify gate=0 uses the exact baseline kernel/launch symbol and no extra
  allocation; verify gate=1 only selects the coalesced loader on eligible
  dense Q8_0/Q8_0 shapes and falls back to the generic loader for other head
  sizes/strides.

**Tier 1 — targeted correctness (tester, same binary).**

- Full `FLASH_ATTN_EXT` `test-backend-ops --test --dev ROCm0` with gate=0 and
  gate=1; both must pass equal counts, `3/3 backends passed`, no trap,
  `NO_DEVICE_CODE`, fallback or new unsupported case.
- Targeted D=512 GQA-4 q8_0 eval sibling(s) with view/mask/small `nb`
  (e.g. the test-only `kv=512,nb=8` fixture, if added) under both gates; use
  `run.py op --test --case <unique contiguous eval filter>` and record exact
  commands/results.
- If gate=1 fails any correctness case or falls back, stop; return to
  planner/implementer, do not measure further.

**Tier 2 — decisive single op and roofline check (tester, same binary).**

- Suppose test-only perf fixture `(512,512,2,{4,1},33280,512,q8_0/q8_0)` is
  registered. After confirming the literal printed-vars filter in the
  baseline test binary (iter24 corrected form is expected:
  `CASE_Q8="kv=33280,nb=512,mask=1,sinks=0,max_bias=0.000000,logit_softcap=0.000000,prec=f32,type_K=q8_0,type_V=q8_0"`),
  run order-interleaved arms **off1,on1,on2,off2** (and a third reversed pair
  if the two directions disagree >1 %) on ROCm0:
  `bench/run.py op s1-op-hip-q8-<arm> "$B/test-backend-ops" FLASH_ATTN_EXT
  --dev ROCm0 --case "$CASE_Q8" --env GGML_CUDA_FA_TILE_Q8_COALESCED=$g`.
- Controls in the same binary/session: F16 sibling `CASE_F16` (coalesced gate
  not applicable) must be flat/drift ≤1 %; one `kv=8192,nb=512` q8_0 arm pair
  optional to see depth scaling (loader benefit per KV iteration should be
  comparable; gain should not vanish at shorter KV).
- Report us/run, effective TF, and both-direction ratio. **Stop condition:**
  continue only if gate=1 is **≥1.07× faster** than gate=0 in both
  interleaved directions (or paired mean ≥1.07× with CI <0.5× the effect).
  Below 1.07×: stop/no production patch, no KLD/e2e matrix, record evidence
  and re-rank. Vulkan calibration is optional/not required (HIP-only change).

**Tier 3 — quality hard gate (same binary, gate off vs on, only after Tier 2
passes).**

- Same-binary KLD with q8_0 KV fixed and shipped gates on both arms, using the
  Gemma shapes that exercise the dense Q8_0 tile prefill path:

```bash
PP="$B/llama-perplexity"
BASE="--env-base GGML_CUDA_MMVQ_FQ=2 --env-base LLAMA_IDX_K_RAW=1 --env-base GGML_CUDA_FA_TILE_Q8_COALESCED=0"
TEST="--env-test GGML_CUDA_MMVQ_FQ=2 --env-test LLAMA_IDX_K_RAW=1 --env-test GGML_CUDA_FA_TILE_Q8_COALESCED=1"
bench/run.py k iter25-gemma-kld512  "$PP" "$PP" --dev ROCm0 --kv q8_0 --ctx 512  --chunks 4 --batch 512 --ub 512 $BASE $TEST
bench/run.py k iter25-gemma-kld1536 "$PP" "$PP" --dev ROCm0 --kv q8_0 --ctx 1536 --chunks 1 --batch 512 --ub 512 $BASE $TEST
bench/run.py k iter25-gemma-kld4096 "$PP" "$PP" --dev ROCm0 --kv q8_0 --ctx 4096 --chunks 1 --batch 512 --ub 512 $BASE $TEST
```

  `-c512 --chunks4 --ub512` exercises the 512-token Q tile on full-attention
  layers; `-c1536`/`-c4096 --chunks1` exercise deeper KV accumulation at the
  same tile. Reference is the same-binary gate-off base logits (save once,
  reuse with `--base-kld` if needed). Also run one decode-shaped PPL check
  (`run.py ppl --ctx 12288 --ub 1 --chunks 1`, gate off/on) as a decode/path
  guard. Because the loader is bit-exact by construction, require the
  same-binary control floor: mean **0.000000** (rounded), max **≤~5e-5**,
  top-p **100 %**, PPL identical; **no numeric exception is pre-registered**
  — any mean/max/top-p/PPL drift beyond the control floor is a numeric reject.

**Tier 4 — same-batch order-reversed e2e + mechanism (same binary, gate
0/1, only after Tier 2 + Tier 3 pass).**

- Headline prefill `pp2048`, order-reversed/interleaved `off1,on1,on2,off2`
  at depths **0, 16384, 65536, 131072**, q8_0 KV, `--pp 2048 --tg 0`,
  `--kv q8_0 --dev ROCm0 --reps 5`, shipped gates held fixed, gate set per
  arm (`--env GGML_CUDA_FA_TILE_Q8_COALESCED=$g`), through
  `bench/run.py b abs ...`; add a third reversed round at 16K/128K if the
  result is near the +2 % bar or CI >1 %.
- Decode no-regression guard: `tg128` order-reversed `off1,on1,on2,off2` at
  the same depths, `--pp 0 --tg 128 --kv q8_0 --dev ROCm0 --reps 5`;
  paired mean ≥−1 % (not both directions losing) at every depth.
- Mechanism traces: `bench/run.py p ... --marker softcap_f32 --model "$GEM"`
  at 16K and 64K (`--allow-deep-trace` for 64K) gate off/on; verify same
  `flash_attn_tile<512,512,8,4,Q8_0,Q8_0>` kernel name/counts (16 full-tile
  calls per 2048 tokens; matmul/SWA/elemwise/quant flat), reduced full-tile
  time consistent with the op pairing and e2e share, and no new scratch /
  allocation. Optional one 128K `--gtt-trace` pair to confirm no memory
  change. Reference for e2e is Tier 4 gate-off same binary and the published
  `BENCHMARKS.md` Gemma HIP rows (941.7/574.1/273.4/161.2 t/s at
  0/16K/64K/128K under the older 9-patch record; quote the current baseline
  control for comparisons).

**Tier 5 — delivery after all acceptance gates.** Commit on the iteration
branch; add `patches/` entry and `patches/manifest.tsv` row (next series
position 8; `no-pr` + one-line reason unless an upstream ref is approved),
update `STACK.md`/`HISTORY.md`, and after acceptance update `BENCHMARKS.md`
and README headline tables with tag/base/date/flags; run
`python3 bench/tools/check_docs.py` and `uvx ruff check/format bench`. Do not
put upstream PR/issue numbers in commit messages; docs may reference them
plainly. Do not comment/push upstream without owner approval.

## Accept criteria

1. **Correctness (hard):** full `FLASH_ATTN_EXT` `test-backend-ops --test`
   passes with identical counts on gate 0 and gate 1; targeted D=512 GQA4
   q8_0 dense eval cases pass; no trap/fallback/`NO_DEVICE_CODE`/new
   unsupported case.
2. **Quality (hard, no exception):** same-binary gate-off vs gate-on KLD at
   `-c512 --chunks4 --ub512`, `-c1536 --chunks1 --ub512`,
   `-c4096 --chunks1 --ub512` (q8_0 KV, shipped gates fixed, batch 512) has
   mean **0.000000**, max **≤~5e-5** (control floor), top-p **100 %**, and
   identical PPL; decode-shaped `ppl --ctx 12288 --ub1 --chunks1` identical.
   Any drift beyond the control floor is a numeric reject; no retune exception.
3. **Speed — Stage 0 decisive op:** order-reversed gate-on vs gate-off mean on
   the D=512 GQA4 q8_0 op is **≥1.07× faster** in both interleaved directions
   (paired mean ≥1.07× with CI <0.5× effect). If <1.07×: stop, no production
   patch, no KLD/e2e matrix.
4. **Speed — e2e project bar:** same-binary order-reversed paired `pp2048`
   mean **≥ +2 % e2e at 16K and 128K** (and 64K), both paired directions
   positive (third reversed round if near bar/CI >1 %); `d0` paired mean
   **≥ −1 %**; `tg128` paired mean **≥ −1 %** at 0/16K/64K/128K, not both
   directions losing. No below-bar exception is pre-registered (bit-exactness
   alone is not a capacity return; no ≥100 MB GTT/LDS/scratch is returned).
5. **Generic + gate contract:** env `GGML_CUDA_FA_TILE_Q8_COALESCED` default
   off/identical off path (same kernel symbol/launch/codegen, no new
   allocation/LDS); no model/layer/expert/shape hardcoding (only type Q8_0/Q8_0
   dense half2 tile + generic alignment/length eligibility, fallback generic
   loader); mechanism trace shows the same `flash_attn_tile<512,512,8,4,
   Q8_0,Q8_0>` template/counts with reduced time; no GTT regression.
6. **Delivery hygiene:** reviewer accepts diff and evidence before commit
   inclusion; `check_docs.py` and `uvx ruff` pass; no upstream PR/issue numbers
   in commit messages; worktree/branch cleanly abandoned on rejection.

## Risks and falsifiers

- **Main falsifier — loader is not the bottleneck:** if coalesced gate-on is
  <1.07× on the decisive op (or within noise of gate-off), the loader
  instruction/memory hypothesis is false and the kernel is limited elsewhere
  (dot2/FMA issue/latency, barriers, or occupancy at 2 blocks/WGP). Stop at
  Tier 2; do not tune config or add ncols/f16 arms in this branch.
- **Static/register regression from shuffles/byte_perm:** the new loader's
  shuffle masks, packed-word temporaries and conversion intermediates could
  raise VGPR above 167 or spill, or alter occupancy; check gate=1 VGPR/
  spills/private/LDS and static instruction mix. Any spill, occupancy drop
  from 2 blocks/WGP, or static regression that explains no speedup is a
  reject/return to plan; do not hide it with a config retune.
- **Exactness/mapping bug:** wrong lane/half-warp mapping, wrong scale
  selection, address-space/stride units (`block_q8_0` units vs bytes),
  oob zeroing, or non-exact `-1152` conversion would produce wrong half2
  values. Falsifiers: any `test-backend-ops` failure or KLD/PPL above the
  same-binary control floor; reject immediately, no numeric exception.
- **Eligibility leakage:** gate=1 must not fire on ineligible head sizes,
  unaligned row pitches, sparse/indexed-bias/kv_rows paths, or alter gate=0
  codegen; wrong fallback gating would show as other-shape correctness/KLD
  failures or gate-on decode/shallow regressions. Check full FLASH_ATTN_EXT
  and decode guard; fix before measurement rather than narrowing to a model
  shape hack.
- **Baseline/assumption mismatch:** the baseline worktree must actually
  contain #31234's `flash_attn_load_tile_dequant` and the q8_0/Q8_0 D=512
  ncols32 config `(256,2,128,64)`; `git merge-base --is-ancestor fe1563f36
  HEAD` and source inspection are mandatory preconditions. If the loader or
  config differs, stop and return to planner; do not measure a different
  hypothesis.
- **Measurement noise / host interference:** thermal/clock drift and shared
  65 W package can move 2–4 %; only same-batch order-reversed `run.py` arms
  with `-r 5`, `gpu-first`, no CPU-heavy work and recorded `sclk` are
  evidence. If control F16/op drift >1–5 % or clocks don't ramp, discard and
  re-run; never attribute a spurious gain.
- **Compile/binary cost:** adding a second Q8_0/Q8_0 tile kernel instantiation
  (or generic coalesced branch) for every head size could inflate build time/
  binary size; report object count/build time. If disproportionate, reviewer
  may require instantiating only the dense Q8_0/Q8_0 tile set (still generic).
- **No capacity claim:** LDS remains 59,392 B/block, scratch 0, GTT unchanged;
  do not claim capacity or below-bar acceptance.

## Next if it fails

Return raw evidence to the planner; do not improvise a new mechanism or
re-tune configs in the iteration branch. Discard/revert the probe branch and
re-rank per `CHECKLIST.md`/`HANDOFF.md`:

1. **Loader mechanism fails Tier 2 / e2e:** reject/no production patch; record
   op table (gate off/on, F16 control), static VGPR/LDS/spill and if available
   a trace. Re-rank:
   - `q4-mulmat-ubatch` (high, shallow Q4_0 `mul_mat_q` ubatch/grid) if
     shallow prefill priority returns;
   - `wmma-d256-spill-probe` (medium, deep-adjacent D=256 WMMA spill finding);
   - only if the owner chooses a **new dispatch arm**, the untested D=512
     `ncols=16` arm (existing RDNA F16 row `(512,512,16,256,4,64,64)`,
     occupancy 4, 2× blocks/KV reads, potential 8 warps/SIMD if VGPR≤128) as
     its own plan — not folded into this one and not a config retune of
     cfg0–3;
   - tile scheduling/KV-load order/L2 only with a new measurement that
     contradicts the bytes/occupancy evidence; `split-K=2` removal alone is
     <0.5 % by combine/scratch arithmetic and not worth an iteration.
2. **Tier 2 passes but e2e fails the +2 % bar:** reject/no-ship; the sub-bar
   result is parked with the reopen condition (new trace evidence of a
   different bottleneck), not silently shipped.
3. **KLD/PPL drift:** numeric reject; no exception; return to planner with the
   failing shape/value and implementation mapping. Do not substitute a lower
   ubatch/re-batch floor.
4. **Decode/shallow regression:** reject; restore the unchanged off path and
   do not add shape exceptions; re-plan only if trace isolates a generic
   regression.
5. **Precondition/host failure (baseline mismatch, missing #31234, busy
   package, wrong TuneD, binary failure):** stop, report, fix the baseline/
   host or tester precondition first; do not start the matrix on an unverified
   base.
