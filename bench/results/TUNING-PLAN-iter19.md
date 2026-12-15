# TUNING-PLAN iter19 — RDNA3.5 prefill sparse-tile break-even sweep + threshold gate

Status: plan (2026-12-16). Target worktree: new worktree
`/var/home/fine/llama-swap/bench/direct/src/llama-iter19`, branch
`iter19-fa-sparse-prefill` from `89504443d` (`iter16-a1b`, 9-patch shipped
series). If the tool-only streaming-perplexity commit `fca76e14b` is on
`tools/kld-stream`, cherry-pick it as a separate tool commit first (not in the
patch); do not disturb `llama-fork-dual` (branch `tools/kld-stream`, possible
local `perplexity.cpp` change). Stock reference
`$BENCH_SRC/llama-upstream-dual` (`330962f16d`); strix
`$BENCH_SRC/llama-strix`. Shape: Qwen4-35B-A3B UD-IQ4_XS, q8_0 KV, `-fa on
-ub 512`, ROCm0 / gfx1152. Shipped gates on every arm:
`GGML_CUDA_MMVQ_FQ=2`, `GGML_CUDA_FA_SPARSE_QUANT_KV=1`, `LLAMA_IDX_K_RAW=1`.

## Target

**`flash_attn` plateaus at ~405–412 ms/ubatch at 16K because the HIP
sparse-tile selector switches too early; dense WMMA is still faster there.**
Corrected reading of the evidence pack (the profile doc's `n_kv` labels are
shifted by the 4-bin depth-0 warmup prompt in that trace; the trace contains
4 warmup pp2048 bins at depth 0, then 32 fill bins, then 4 pp2048 bins at
16K; confirmed from the `dequantize_block_q8_0_f16` launch grid =
`8 × n_kv`: 4096 at n_kv 512, 69632 at the first sparse-tile bin):

- Actual selector flip: dense at n_kv **8192** (`flash_attn_ext_f16`, 181.0
  ms/ub) → sparse at n_kv **8704** (`flash_attn_tile` ×10 + combine +
  mask→indices, 391.0 ms/ub). That is exactly the RDNA3 predicate
  `n_kv >= 4 × n_kv_max` with `n_kv_max = 2051` (4×2051 = 8204; source
  `ggml/src/ggml-cuda/fattn.cu:386-391`, `qwen4exp.cpp:896,1350`).
- Dense linear fit over measured dense bins (n_kv 512..8192):
  `t_dense(n) ≈ 11.5 + 0.02069·n` ms/ubatch (22.1 @512, 50.8 @2048, 92.5
  @4096, 138.0 @6144, 181.0 @8192; residual ≤4 ms).
- Sparse plateau 396–415 ms/ub through actual n_kv 18.4K (28 calls over
  8704..18432: 391, 393.8, 398.7, 409.1, 404.8, 406.4, 396.5, 396.1, 403.1,
  398.6, 405.8, 405.8, 412.1, 413.9, 409.2, 402.4, 405.7, 410.2, 434.8, 415.0
  ... per-layer ×10 + ~13–15 ms helpers). Dense/sparse **break-even
  ≈ 19.1K** n_kv (`11.5 + 0.02069·n = ~407` → n ≈ 19,117; ratio ≈ 9.3 ×
  `n_kv_max`), not “sparse wins above ~12K”: the HIP kernel's sparse plateau
  is ~2.2× dense at the current 8.2K switch.
- The 16K headline `pp2048` runs 4 ubatches at n_kv 16896, 17408, 17920,
  18432: dense 361/372/382/393 ms vs sparse ~406/410/415/415 → dense faster
  by 45/39/33/22 ms/ub (avg ~35 ms), not the “80–100 ms / 5–6 %” originally
  estimated from the mislabelled 10.24K point.

## Prior art (searched 2026-12-16; `gh` unavailable in this planner, GitHub API/web used)

| # | source / link | mechanism | measured / status | verdict |
|---|---|---|---|---|
| 1 | **#32741**, IMbackK, open: https://github.com/ggml-org/llama.cpp/pull/32741 (carried as patch 4 `hip-sparse-tile-rdna.patch`) | RDNA2/3/4 sparse tile; commit 4/9 split RDNA2/3 (`2×` reject, `4×` gathered-row test, else true) from RDNA4 (`4×/8×`); tuned on gfx908/gfx1100/gfx1201 (discrete RDNA3 / RDNA4), not RDNA3.5 APU | 64K pp512 152→245 t/s (+61 %); exact: 4K KLD max 4e-6, 8K PPL = dense; our trace: **switch at 4×n_kv_max = 8204**, 391 ms vs varied dense | **Adopt/keep; tune the RDNA3.5 prefill sub-case only** (`GGML_CUDA_CC_IS_RDNA3_5` + prefill batch). Do not open a competing upstream PR; this extends the author's open heuristic (same courtesy as patch 6). |
| 2 | **#33836**, f0ld, open: https://github.com/ggml-org/llama.cpp/issues/33836; gist `58f26e85f63f32e26327a22406d0b47e`; carried patch 1 `sparse-prefill.patch` (Vulkan) | Vulkan sparse prefill; gate `KV >= max(4096, 6·n_kv_max)` (6 = 12.3K cells) | Radeon 890M (gfx1150, same RDNA3.5 family, RADV): forced sparse vs dense **4k −6 %, 6k −8 %, 10k −2 %, 18k +15 %**, crossover ~12.5K; q8_0 +34/+36 % @32K/64K; KLD 0.0058 vs 0.0062 ub re-batch floor | **Measured comparison only; do not port the factor.** That is the Vulkan sparse path (different dense/sparse kernel costs); HIP dense WMMA vs sparse tile crosses ~19.1K (ratio ~9.3), not 12.5K. Shows per-backend factor must be measured. |
| 3 | **#33848**, PabloSoage, open: https://github.com/ggml-org/llama.cpp/pull/33848 | CUDA Volta sparse prefill; for Qwen4 QSA 256/256 GQA 8 shape raises threshold to “8× gathered rows (64K cells at top-k 2048)” vs generic 2×, after measuring dense faster/equal below on V100 | V100 kernel table: 32K nb512 112→60 ms; 131K nb512 491→74 ms; threshold widened because dense kernels win below 64K cells on that part | **Precedent for arch-specific thresholds**, not an RDNA threshold. |
| 4 | **#33992**, pepijndevos, open: https://github.com/ggml-org/llama.cpp/pull/33992 | `kv_rows` MMA FA on RDNA3/4; dense non-kv_rows regression 25–29 % if forced; compile-time template split | Qwen4 mixed-GPU 171K prefill 424→1228 t/s | Orthogonal row-list path; not adopted here (`fused_kv_rows` probe is off on this HIP build). |
| 5 | **`halo-box/strix-llama.cpp`** local `$BENCH_SRC/llama-strix` (`ggml/src/ggml-cuda/fattn.cu:809-813`) https://github.com/halo-box/strix-llama.cpp | gfx1152 retune; no sparse-prefill threshold carried; comment: “On RDNA3.5 the D=256 tile kernel is FMA-bound for prefill batches; the WMMA kernel with 64 columns is ~30–45 % faster”; routes `Q->ne[1]·gqa_ratio_eff > 32` to WMMA | no sparse prefill tuning, no copyable threshold | **Corroborates dense WMMA > tile for RDNA3.5 prefill; no implementation to adopt.** |
| 6 | merged/own history | `hip-fa-decode-tile-rdna35.patch` (iter12): `GGML_CUDA_FA_TILE_DECODE` default 8 on RDNA3.5 vs 12 elsewhere, prefill unchanged (gate reads `Q->ne[1] <= 2`); `hip-fa-sparse-quant-kv.patch` decode-only gate; `hattn.cu` RDNA3 split from patch 4/9 | evidence `DECODE-FA-GATE-2026-12-13.md`, `FA-SPARSE-QUANT-KV-2026-12-14.md` | **Adopt the env-override + RDNA3.5-default pattern** (patch 6) and keep the two gates disjoint. |

No existing implementation has an RDNA3.5 prefill sparse threshold at the
measured HIP break-even; the change is a small device-gated extension of
#32741's predicate, not a new kernel.

## Change

**Files:** `ggml/src/ggml-cuda/fattn.cu` only (host-side selector; no device
kernel code, no codegen change). Commit message must not cite upstream PR/issue
numbers (AGENTS rule 10).

**Mechanism.** In `ggml_cuda_flash_attn_ext_tile_shall_use_sparse`
(`fattn.cu:358-400`), keep every branch unchanged except the RDNA2/3 branch,
and replace the `4·n_kv_max` multiplier for RDNA3.5 **prefill** batches with a
configurable ratio. Read the env once (same pattern as `tile_decode_env` at
`fattn.cu:1115-1121`):

```c
static const int tile_prefill_ratio_env = []() {
    const char * env = getenv("GGML_CUDA_FA_TILE_PREFILL_RATIO");
    return env ? atoi(env) : -1;
}();
```

In the RDNA2/3 branch (after the existing `2·n_kv_max > n_kv` early return):

```c
const bool prefill_rdna35 = GGML_CUDA_CC_IS_RDNA3_5(cc) && Q->ne[1] > 8;
const int64_t ratio = prefill_rdna35
    ? (tile_prefill_ratio_env >= 2 ? tile_prefill_ratio_env : 9)
    : 4;
return ratio*int64_t(n_kv_max) > n_kv ? n_gather <= 4*n_kv : true;
```

Semantics:

- Default on RDNA3.5 prefill = **9** (`9 × 2051 = 18,459` cells): keeps
  `pp2048@16K` ubatches (n_kv up to 18,432) on dense WMMA, and still selects
  sparse for `pp2048@20K` (n_kv 20,480–22,528) and 64K. Sweep may adjust
  9 → 9/10 from measured crossing.
- `GGML_CUDA_FA_TILE_PREFILL_RATIO=4` reproduces today's predicate **exactly**
  (same integer arithmetic; control arm + disable knob).
- `=1000` (2,051,000 > any context) forces dense prefill on RDNA3.5 (measurement
  arm). `=10` is the second candidate arm.
- **Prefill gate separate from decode:** condition is `Q->ne[1] > 8` (prefill
  ubatch tokens; single/spec decode ≤8 tokens is untouched; Vulkan sparse
  prefill uses the same N > 8 boundary). Decode uses the existing
  `GGML_CUDA_FA_TILE_DECODE` / `GGML_CUDA_FA_SPARSE_QUANT_KV` paths unchanged.
  RDNA2, RDNA3.0, RDNA4, GCN, CDNA, Vulkan, and non-prefill (`Q->ne[1] <= 8`)
  paths are byte-for-byte the old predicate.
- Generic: arch gate + ratio heuristic only; no model/layer/shape constants.
  Formula is `n_kv >= ratio·n_kv_max`; for small batches the existing
  `n_gather <= 4·n_kv` fallback still admits sparse decode/short batches.

**After accept (not in implementer scope until evidence):** format-patch to
`patches/hip-fa-prefill-ratio-rdna35.patch` (series entry 10, manifest `hip …
no-pr`: “extends open #32741 RDNA3.5 prefill threshold; ask author before
upstream”), STACK entry, BENCHMARKS/README row + `run.py suite` refresh in the
same session per AGENTS rule 9; do not open an upstream PR over #32741.

## Expected gain (arithmetic from the corrected profile, not the inventory)

- Dense fit `t_dense(n) = 11.5 + 0.02069·n` ms/ub; sparse plateau ~405–410
  ms/ub (measured 396–415, one 434.8 outlier).
- **16K `pp2048`** (depth 16384; 4 ubatches at n_kv 16896/17408/17920/18432):
  dense 361/372/382/393 (avg 377) vs sparse ~406/410/415/415 (avg 411):
  save ~34 ms/ub ×4 = ~135 ms per prompt; ubatch total ~1720 ms
  (`PP2048-PROFILE` steady pp median) → **≈ +1.9 % e2e** (range 1.5–2.3 %).
  At 16K the sparse path is the old behaviour; this is the headline check.
- **14K `pp2048`** (n_kv 14848–16384): dense 309–350 (avg 330) vs sparse ~403:
  save ~73 ms/ub → **≈ +4.2 %**.
- **12K `pp2048`** (n_kv 12800–14336): dense 266–298 (avg 282) vs sparse ~401:
  save ~119 ms/ub → **≈ +6.9 %**.
- **20K `pp2048`**: all-dense (ratio 1000) would be 435–497 ms vs sparse
  ~412–420; ratio 9 switches at 18,459 so most ubatches stay sparse and avoid
  the 20–80 ms/ub dense penalty (only 18.5–19.1K band pays ≤20 ms if dense
  is chosen where sparse is ~even).
- **0K / 64K:** unchanged (0K never reaches the gate; 64K both arms sparse) —
  guard expected flat, no 64K regression.

## Test matrix (tester subagent only; `bench/run.py`; `--reps 5` on every `b abs`)

Binary: `$BIN="$BENCH_SRC/llama-iter19/build/bin"`; perplexity
`$PP="$BIN/llama-perplexity"`. Define
`GATES=(--env GGML_CUDA_MMVQ_FQ=2 --env GGML_CUDA_FA_SPARSE_QUANT_KV=1 --env LLAMA_IDX_K_RAW=1)`.
Tags below are explicit; all runs under the `gpu-first` profile (verify
`tuned-adm active`, no busy process; do not set `BENCH_ALLOW_BUSY`).

**Block 1 — cheap, implementer build then tester (short early window):**

1. Correctness/tests (after build):
   - `bench/run.py op i19-fa-test-default "$BIN/test-backend-ops" FLASH_ATTN_EXT --test --dev ROCm0 "${GATES[@]}"` (expect 4546/4546)
   - `bench/run.py op i19-fa-test-ctrl "$BIN/test-backend-ops" FLASH_ATTN_EXT --test --dev ROCm0 "${GATES[@]}" --env GGML_CUDA_FA_TILE_PREFILL_RATIO=4` (4546/4546; envelope off-path)
2. 16K trace pair (proves the path change; ≤16K trace cap; ~90 s each):
   - `bench/run.py p i19-prof-16k-dense "$BIN/llama-bench" 16384 --pp 2048 "${GATES[@]}" --env GGML_CUDA_FA_TILE_PREFILL_RATIO=1000`
   - `bench/run.py p i19-prof-16k-ctrl  "$BIN/llama-bench" 16384 --pp 2048 "${GATES[@]}" --env GGML_CUDA_FA_TILE_PREFILL_RATIO=4`
   - `bench/run.py p i19-prof-16k-cand  "$BIN/llama-bench" 16384 --pp 2048 "${GATES[@]}"`
   Expected: dense/cand show `flash_attn_ext_f16<256,256,8,8,…>` at actual
   n_kv ≥ 8704 and no `flash_attn_tile`; ctrl shows tile from n_kv 8704.
   **Read `trace_bins.py` output with the 4-bin offset corrected**:
   bins 0–3 are the depth-0 prompt (`n_kv = 512·(bin+1)` = 512..2048), and
   every bin ≥4 (fill and 16K pp) is `n_kv_actual = 512·(bin−3)` (bin 19 =
   8192, bin 20 = 8704, bin 35 = 16384, bin 39 = 18432); verify against the
   dequantize grid = 8·n_kv. Report the corrected table and kernel names.
3. Break-even sweep, dense vs sparse e2e (`--pp 2048 --tg 0 --depth D
   --kv q8_0 --dev ROCm0 --reps 5`), depths **12288, 14336, 16384, 20480**
   (add 24576 if time), two arms in counterbalanced order per depth
   (`ctrl` = ratio 4 sparse, `dense` = ratio 1000):
   `bench/run.py b abs i19-sweep-d12k-ctrl  "$BIN/llama-bench" 12288 --pp 2048 --tg 0 --dev ROCm0 --kv q8_0 --reps 5 "${GATES[@]}" --env GGML_CUDA_FA_TILE_PREFILL_RATIO=4 --note ctrl`
   `bench/run.py b abs i19-sweep-d12k-dense "$BIN/llama-bench" 12288 … --env GGML_CUDA_FA_TILE_PREFILL_RATIO=1000 --note dense`
   (repeat for d14336, d16384, d20480; reverse arm order on the second
   half/counterbalance; add a ratio=10 arm at d20480 if the block allows).
   Goal: measured dense vs sparse crossing and verification of the linear
   fit at 12K/14K/16K/20K. Expected per arithmetic: dense faster by ~7/4/
   ~1.9 % at 12K/14K/16K, sparse faster at 20K if fully dense.

**Block 2 — prefill/decode gate separation:**

4. Prefill headline paired (same binary, env arms, 3 order-reversed rounds:
   ctrl/test, test/ctrl, ctrl/test; tags `i19-p16-r{1..3}-{ctrl,test}`):
   `bench/run.py b abs i19-p16-r1-ctrl "$BIN/llama-bench" 16384 --pp 2048 --tg 0 --dev ROCm0 --kv q8_0 --reps 5 "${GATES[@]}" --env GGML_CUDA_FA_TILE_PREFILL_RATIO=4 --note ctrl`
   `bench/run.py b abs i19-p16-r1-test "$BIN/llama-bench" 16384 --pp 2048 --tg 0 --dev ROCm0 --kv q8_0 --reps 5 "${GATES[@]}" --note candidate-default9`
   (same binary, same-binary control; round 2 swaps order; round 3 repeats).
   16K row ~2 min; 6 runs ~12 min.
5. 64K regression guard paired (both arms sparse; expect flat), 2
   order-reversed rounds:
   `bench/run.py b abs i19-p64-r1-ctrl "$BIN/llama-bench" 65536 --pp 2048 --tg 0 --dev ROCm0 --kv q8_0 --reps 5 "${GATES[@]}" --env GGML_CUDA_FA_TILE_PREFILL_RATIO=4 --note ctrl`
   `bench/run.py b abs i19-p64-r1-test "$BIN/llama-bench" 65536 --pp 2048 --tg 0 … --note candidate-default9`
   (and one reversed round; 64K row ~5–6 min).
6. Decode gate guard (prefill threshold must not change decode): `tg128`
   at 16K and 64K, ctrl vs test, order-reversed:
   `bench/run.py b abs i19-tg16-r1-ctrl "$BIN/llama-bench" 16384 --pp 0 --tg 128 --dev ROCm0 --kv q8_0 --reps 5 "${GATES[@]}" --env GGML_CUDA_FA_TILE_PREFILL_RATIO=4 --note ctrl`
   `bench/run.py b abs i19-tg16-r1-test "$BIN/llama-bench" 16384 --pp 0 --tg 128 … --note candidate-default9`
   (same at 65536; also inspect the trace/contract: `Q->ne[1] > 8` keeps the
   decode predicate identical; `GGML_CUDA_FA_TILE_DECODE` remains the only
   decode-side knob).

**Block 3 — quality (same-binary control, q8_0 both sides, same `-ub`/KV):**

7. Standard KLD control at `-c 512 --chunks 4 --ub 512` (control floor):
   `bench/run.py k i19-kld-c512 "$PP" "$PP" --dev ROCm0 --ctx 512 --chunks 4 --ub 512 --kv q8_0 --env-base GGML_CUDA_MMVQ_FQ=2 --env-base GGML_CUDA_FA_SPARSE_QUANT_KV=1 --env-base LLAMA_IDX_K_RAW=1 --env-base GGML_CUDA_FA_TILE_PREFILL_RATIO=4 --env-test GGML_CUDA_MMVQ_FQ=2 --env-test GGML_CUDA_FA_SPARSE_QUANT_KV=1 --env-test LLAMA_IDX_K_RAW=1 --env-test GGML_CUDA_FA_TILE_PREFILL_RATIO=9`
   Expect control floor (mean −0.000009 / max 1e-6 / top-p 100 %).
8. **Shape that exercises the switch: prefill-shaped KLD at 12K** (n_kv
   crosses 8204; base = sparse/current ratio 4, test = dense ratio 1000 so
   the two kernels are compared over the same 12,288 tokens; use streaming
   perplexity tool if built, otherwise `--ctx 12288 --chunks 1 --ub 512`
   fits per METHOD, logits file ~7.5 GiB under `$BENCH_ROOT`):
   `bench/run.py k i19-kld-12k-switch "$PP" "$PP" --dev ROCm0 --ctx 12288 --chunks 1 --ub 512 --kv q8_0 --env-base GGML_CUDA_MMVQ_FQ=2 --env-base GGML_CUDA_FA_SPARSE_QUANT_KV=1 --env-base LLAMA_IDX_K_RAW=1 --env-base GGML_CUDA_FA_TILE_PREFILL_RATIO=4 --env-test GGML_CUDA_MMVQ_FQ=2 --env-test GGML_CUDA_FA_SPARSE_QUANT_KV=1 --env-test LLAMA_IDX_K_RAW=1 --env-test GGML_CUDA_FA_TILE_PREFILL_RATIO=1000`
   Accept: dense vs sparse difference at the measured sparse/dense noise
   floor (≤ 0.0114 mean KLD re-batching floor; report mean/median/99.9/max/
   top-p; target ~0 / max ≤1e-3, cf. #32741 4K KLD max 4e-6).
9. PPL at the production shape: with the streaming perplexity tool
   (`--ctx 16384 --ub 512 --chunks 1 --kv q8_0 --dev ROCm0`) run ctrl
   (ratio 4) and candidate default (ratio 9): expect equal PPL (16K crosses
   the 18,459 threshold only at depth ≥16.5K; at depth 16K both dense? ratio
   4 is sparse from 8204; ratio 9 is dense through 18459 → the 16K run
   compares sparse vs dense up to 16,384 and covers the new default shape).
   Without the streaming tool use `--ctx 12288 --ub 512 --chunks 1` (fits,
   slower) and label it the prefill-shape PPL check.
   Optional decode-numerics proof if time: `run.py ppl --ctx 12288 --ub 1
   --chunks 1` ctrl vs default; expected identical values (decode predicate
   unchanged).

Budget: block 1 ~25–30 min (after build), block 2 ~15 min + ~20 min 64K,
block 3 ~10–25 min depending on streaming tool. Sequence: implementer/build +
block 1 in the short early block (trace pair + 4-depth sweep + tests); block
2 (paired 16K/64K + decode guards) and block 3 quality in the 09:30–11:25 or
15:30+ blocks. Do not run the 64K 4-run guard or the 16K PPL if the sweep
already shows dense not winning at 16K (see Next if it fails).

## Accept criteria

- **Speed bar:** `pp2048@16K` same-binary paired ctrl (ratio 4) vs test
  (default 9): mean **≥ +2.0 % e2e** over 3 order-reversed rounds, both order
  directions positive; `pp2048@64K` paired guard flat within ±1 % (both arms
  sparse, same kernel timeline).
- **Pre-registered exception variant (only if 16K lands 1.5–2.0 %):** accept
  only if **all** of: (1) 16K mean ≥ +1.5 % with both directions positive;
  (2) sweep shows dense ≥ +3 % at 12K and ≥ +2 % at 14K (consistent, not a
  lone point); (3) 64K paired within ±1 % and both arms select the same
  kernel; (4) KLD at the 12K prefill switch shape mean ≤ 0.0114 (re-batching
  floor) and PPL 12K/16K equal (no systematic drift), plus c512 KLD control
  floor; (5) decode `tg128@16K/64K` flat (±1 %) and source condition proves
  the decode predicate is unchanged; (6) generic device-gated one-file diff,
  no model/shape constants; (7) explicit note that this reorders two existing
  mathematically equivalent attention paths (dense does **more** FLOPs/bytes
  than sparse; it is faster because WMMA beats the tile kernel) — not the
  standard bit-exact/work-removal exception. Conditions not met → reject.
- **Quality:** same-config q8_0 on both sides; c512 chunks4 KLD at control
  floor; prefill-switch KLD at/under the 0.0114 re-batching floor with PPL
  identical; `test-backend-ops FLASH_ATTN_EXT` 4546/4546 at default and
  `GGML_CUDA_FA_TILE_PREFILL_RATIO=4`; no numerics change on decode/non-RDNA3.5.
- **Generic/contract:** only `ggml/src/ggml-cuda/fattn.cu`; arch gate
  `GGML_CUDA_CC_IS_RDNA3_5` + prefill (`Q->ne[1] > 8`) ratio heuristic;
  env `=4` reproduces old predicate; prefill and decode env gates disjoint
  and separately measured; worktree clean of the tool branch; no upstream
  PR/comment without owner approval.

## Risks and what would prove the plan wrong

- **Profile label trap:** `trace_bins.py` labels `n_kv = 512·(bin+1)` over
  the whole trace; the d16K trace has a 4-bin depth-0 prompt before the fill.
  Last iteration's “dense at 10.24K / sparse at 10.75K” was actually dense at
  8192 / sparse at 8704. If the tester reports the raw labels uncorrected,
  the sweep and traces will be misread; verify n_kv from dequantize grid
  (`8·n_kv`) or the known switch 4×2051.
- **Thermal drift ±2–3 %:** order-reversed same-binary rounds, `--reps 5`,
  gpu-first profile; no build/CPU-heavy work in the window (`run.py` guard;
  never `BENCH_ALLOW_BUSY`); check `sclk max`; a +1.9 % expected effect is
  inside single-round noise, so only the paired mean/order pairing decides.
- **Clock ramp:** `-r 5` mandatory (reps 3 under-reports short rows); 16K
  rows ~2 min each, 64K ~5–6 min; keep the matrix bounded (do not add depths
  beyond 20/24K unless the sweep is contradictory).
- **Host memory / 27G cap:** every run via `bench/run.py` (`MemoryMax=27G`,
  `MemorySwapMax=0`); no `--fit`; 12K KLD base logits reserve 11.4 GiB with
  the old tool (documented to fit at 12K; 16K PPL only with the streaming
  tool commit); logits file ~7.5 GiB on disk — check free space before the
  KLD; never substitute the deleted top-k KLD harness.
- **Trace cap:** `run.py p` refuses >16K; 20K is e2e only (no trace); trace
  runs use the container (rocprofv3) and are single-run per arm (no repeated
  profiling inside a measurement window).
- **Decode leakage:** ratio must only apply when `Q->ne[1] > 8`; verify
  `tg128` 16K/64K flat and (optionally) decode `ppl --ub 1` identical;
  `GGML_CUDA_FA_TILE_DECODE` still controls decode (default 8).
- **Wrong default:** if sweep finds crossing below 16K or above 20K, the
  default 9 is wrong; do not ship a value contradicted by the measured
  crossing. `n_kv_max = 2051` gives threshold 18,459; for other models with
  larger `n_kv_max` the same ratio keeps sparse later proportionally (generic
  heuristic), but only Qwen4 q8_0 is measured.
- **Falsifiers:** trace still shows `flash_attn_tile` at 16K with default
  (predicate not selected / wrong gate); 16K paired gain < 1.5 %; dense slower
  than sparse at 12K/14K (fit wrong — sparse wins earlier than 19K); 64K or
  decode regression > 1 %; KLD/PPL beyond re-batching floor or PPL drift;
  op tests fail at either env value.

## Next if it fails (re-rank; do not improvise)

- If the sweep shows dense faster at 12K/14K but **not** at 16K (crossover
  < ~17.8K for the 16K pp ubatches), either retune the ratio to the measured
  crossing (e.g. 6–8) if a ≥2 %-bar shape exists, or close the threshold task
  as no-win at the 16K headline and record the measured dense-vs-sparse curve
  in `bench/results/` + HISTORY; drop the default change.
- If dense is slower than predicted at 16K (sparse wins already) → the linear
  dense extrapolation bends (compute-bound MMA), no patch; close with the
  measured curve.
- If accepted/default but below 2 % at 16K and the exception is not granted →
  keep the env knob out of the series (or fold into a future PR with the
  measured sweep), and re-rank the prefill deficit: the remaining 16K cost is
  the sparse-tile plateau (~390 ms tile + ~13–15 ms combine/mask→indices) and
  the indexer/top-k growth (27 + 16 ms at 16K), both larger than `elemwise`/
  `matmul` deltas; candidates for the next plan are the sparse-tile gather/
  tile config (VGPR/spills/per-call) or indexer/top-k, then task 4 serving /
  task 5 memory by the deficit ranking.
