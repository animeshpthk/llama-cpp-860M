# TUNING-PLAN iter12 — the decode launch wall: fold the q8_1 activation quantization into the matvec (`_fq`)

Status: plan only. No code, no build, no GPU. Base `14c8f565c` = upstream
`d6affb538` + the 7-patch series (`src/llama-fork-dual`, clean). Runs in parallel
with `TUNING-PLAN-iter11.md` (§2b prefill norm folding); targets are disjoint.

**Scope: narrowed, no fan-out.** The target is the *launch* half of decode
(`CHECKLIST.md` §3), not the bandwidth half: §3b/§3c/§3e are ranked below with
the numbers that demote them, but only one mechanism is designed.

## Target

**`quantize_q8_1` in front of every MMVQ matvec: 453 launches/token, 0.74 ms of
kernel time and 1.0 ms of dispatch gap, 1.7 ms of a 49.9 ms token (3.5 %).**

Re-derived from `BENCH_ROOT/results/runs/iter10-dec-off/trace-tg128@d16384_kernel_trace.csv`
(Qwen4 IQ4_XS, q8_0 KV, 16K depth, 128 kept decode bins, bin median 44.5 ms):

| quantity | value | source |
|---|---:|---|
| kernels/token | 2 204 | 2204 in every bin (`.txt` header) |
| kernel time/token | 45.0 ms | `TOTAL 281908` calls, 5760.4 ms / 128 |
| wall time/token | 49.9 ms | published `tg128@16K` 20.03 t/s |
| **dispatch gap/token** | **4.9 ms = 2.2 µs × 2204** | 49.9 − 45.0 |
| `quantize_q8_1<float>` | 57 946 calls = **452.7/token**, mean 1.59 µs, 0.738 ms | row `quantize_q8_1` |
| MMVQ launches | 555.0/token = 453 quantized + 102 MMVF | census below |

The residual closes exactly: `2204 × 2.2 µs = 4.85 ms` against a measured 4.9 ms,
so the per-launch gap model is calibrated by the trace itself, not assumed. The
gap is not hidden on this target: PDL is CUDA/Hopper-only
(`common.cuh:146-156`, `GGML_CUDA_USE_PDL` && `__CUDA_ARCH__ >= HOPPER`;
`ggml_cuda_kernel_launch` at `common.cuh:1648` only takes the PDL branch under
that define), so on HIP the quantize is *fully serialized* in front of the
matvec. iter10's R2 ("PDL already hides the quantize") cannot apply here.

Type census of the 555 MMVQ launches/token (CSV rows, calls / 128, exact):

| kernel row | /token | µs | ms/token | quantize launch? |
|---|---:|---:|---:|---|
| `mul_mat_vec_q<(ggml_type)8,1,false,…>` Q8_0 | 221.9 | 48.0 | 10.66 | yes |
| `mul_mat_vec_q<(ggml_type)8,1,true,…>` Q8_0 fused | 40.0 | 28.3 | 1.13 | yes (`shared_up`) |
| `mul_mat_vec_q<(ggml_type)14,…>` Q6_K | 80.9 | 101.8 | 8.24 | yes |
| `mul_mat_vec_q<(ggml_type)13,…>` Q5_K | 30.0 | 223.4 | 6.70 | yes |
| `mul_mat_vec_q<(ggml_type)23,1,true>` IQ4_XS (MUL_MAT_ID) | 40.0 | 99.2 | 3.97 | yes |
| `mul_mat_vec_q<(ggml_type)12,…>` Q4_K (MUL_MAT_ID down) | 40.0 | 96.9 | 3.88 | yes |
| `mul_mat_vec_f<…>` f32 + bf16 | 22 + 80 | 58.6/15.9 | 2.57 | no |
| **sum** | **555** | | **37.15** | **453** |

Two facts the `_fq` framing has to respect, both measured:

- **The 222 type-8 calls are not duplicated work.** 40 layers, ~6 dense Q8_0
  matvecs plus ~4 on the attention layers, one per distinct `ggml_mul_mat`. The
  graph *already* concatenates the same-activation pairs in `src/models/qwen4exp.cpp`:
  `wqkv_z` is one matmul for qkv+z (`:698`) and `ssm_beta_alpha_cat` is one for
  beta+alpha (`:1243`). There are no pairs left to split, which is why the
  checklist's "28 420 → 14 210" has no mechanism behind it (see §3a below).
- **The matvec work itself is ~75–80 % DRAM-saturated.** Implied bytes per
  family (shapes from `bench/results/vulkan-timings-dec.txt`, which lists this
  model's decode op inventory) against the 89–102 GB/s ceiling: routed gate+up
  (IQ4_XS, 8 experts) 12.6 MB / 99.2 µs = **127 GB/s**; attention 8192×2048
  17.8 MB / 185.4 µs = **96**; Q8_0 2048×4096 8.9 MB / 97.6 µs = **91**; GDN `wqkv_z`
  (Q5_K 12288×2048) 17.3 MB / 223 µs = **77**; routed down (Q4_K 2048×512, 8
  experts) 4.7 MB / 96.9 µs = **49**; Q6_K 8192×256 1.7 MB / 53 µs = **32**.
  Total ≈ 2.7 GB/token in 37.1 ms = **74 GB/s**, i.e. 30.9 ms at the 89 GB/s
  ceiling — so only **≈6 ms** of the 37.1 is *not* bandwidth, and it sits in the
  latency-bound short-row cases — not in the matvec launches. This is the reason
  the launch surface (453 launches, one per matvec) is the right target and a
  grouped/retuned matvec is not.

Baselines this plan is measured against (`BENCHMARKS.md`, `cfg1214r5`, `-r 5`,
`gpu-first`): `tg128` **20.33 / 20.03 / 18.32** t/s at 8K/16K/64K, `pp2048`
**295.7** (16K) / **265.7** (64K).

## Prior art

Checked at planning time, 2026-12-14.

| # | source | mechanism | measured | verdict |
|---|---|---|---|---|
| 1 | **`halo-box/strix-llama.cpp`, `src/llama-strix` @ `02958fb` (branch `gfx1152-retune`)** — `ggml/src/ggml-cuda/mmvq.cu:1540-2410`, `mmvq.cuh:20-38`, README line 95 | `mul_mat_vec_q_fq<type,has_fusion,nwarps,pf>` (Q8_0, Q6_K) and `mul_mat_vec_q_kq_wide*` (Q4_K/Q5_K/Q6_K): one block of N waves (one output row per wave) quantizes the activation **once into LDS**, reproducing `quantize_q8_1` exactly (same amax, `d = amax/127`, `roundf(x/d)`, same butterfly order for `ds.y`), then runs the per-wave K loop — **bit-identical outputs**, and the separate quantize launch disappears. Their own comment states the premise: *"Token generation on gfx1151 pays a ~2 us launch gap for every kernel, so the quantize_q8_1 launch in front of each matvec costs about as much as the whole quantize kernel."* | tuning points given (16 waves/block, 2 prefetch iters, gfx1151 Qwen3.6-35B-A3B Q8_0); `MMVQ_KQW_MAX_NCOLS 2048` means *long K loses* (K=2560: 61.5 vs 62.1 t/s; K=5120: 12.0 vs 12.2). No e2e % published for the Qwen4 shapes | **ADOPT** (stage 1+2). Two independent confirmations of the premise: their 2 µs gap ≈ our measured 2.2 µs, and our 453-launch count is exactly the class it deletes |
| 2 | same tree — `ggml-cuda.cu:6436-6495`, `mmvq.cu:2410-2960` (`ggml_cuda_mmv_group`, `ggml_cuda_mmvq_kq_group`) | grouped single-column matvecs: consecutive `MUL_MAT`s on one activation vector as one launch (Q8_0 group with optional GLU pair; K-quant group with optional `SET_ROWS`/`rms_norm` prologue) | not quantified there; upstream's equivalent (#34307, row 4) reports +3.8…+7.6 % on a 5090 | **DO NOT ADOPT as the primary** — measured reason below: on Qwen4 only ~1 same-activation launch per layer survives (the graph already concatenates), so ~30–40 launches/token ≈ 0.1 ms = 0.2 %. Keep as a post-`_fq` add-on only if the census shows more |
| 3 | same tree — `mmvq.cuh:52-61`, `ggml_cuda_mul_mat_id_weighted_rdna3_5` | one-token MoE **down** projection with the selected-expert weighted sum in the epilogue (IQ4_NL only) | — | **NOT APPLICABLE**: our down weight is Q4_K (`vulkan-timings-dec.txt`), and the kernel is IQ4_NL-only. This is the whole remaining content of §3c |
| 4 | **PR #34307** `CUDA: group MMVQ mat-vecs that share src1` (DRAFT, `praneshgo`), https://github.com/ggml-org/llama.cpp/pull/34307 | graph_optimize reorder + `MMVQ_MAX_GROUP_SIZE`-segment group kernel, one quantize for all members | RTX 5090 `tg128` +7.6 / +3.8 / +7.3 / +4.4 / +5.0 % (Inkling-2-Mini, Llama-3.1-8B, Llama-3.2-1B, Gemma-4-12B, **Qwen3.6-35B-A3B**), pp512 unchanged | **NOT TRANSFERABLE as an arm**: `ggml_cuda_mul_mat_vec_q_group_supported()` is `GGML_CUDA_CC_IS_NVIDIA(cc) && … >= VOLTA`, the kernel is *"a stub for older archs and is not built for HIP and MUSA"*, and it stops at `MUL_MAT_ID`/`SOFT_MAX`. It is the upstream reference for the *mechanism* and the thing our fork-local group work would collide with — another reason not to invest in §3b now |
| 5 | PR **#34122** `CUDA: write the q8_1 rows of RMS_NORM*w …` (open) | producer-side q8_1 for the same matvecs, i.e. deletes the same launch from the other end | gfx1100 +2…+8 % decode on other models; **ported in iter10 and reverted: Qwen4 has no eligible edge** (`Q8-PROD-QUANT-2026-12-14.md`) | **Superseded for this model**: `_fq` needs no graph match and engages on every matvec, including MUL_MAT_ID |
| 6 | PR **#34606** `hip: mmvq prepared dispatch` (draft), **#33019** `CUDA: split gate and up weight reads for small-k MMVQ`, **#34495** 4 warps for q4_0/q4_1/iq4_nl on RDNA3 | n = 6…28 prepared tiles; `small_k` split; warp count | #33019 +11…+21 % on 3B-class models | **Inapplicable**: n=1 is outside #34606's range, and `mul_mat_vec_q_switch_ncols_dst` forces `should_use_small_k = false` on RDNA (`mmvq.cu:1302-1305`), so #33019's path never runs here. #34495's types are not in our mix |
| 7 | merged history (`git log upstream/master --grep`) | `bed0a8566` fuse shared experts into MMVQ (#29184), `8777c0c83`/`0fb8f1577` few-row MMQ (#32065/#31533), `8d19519d4` few-row MMQ WMMA RDNA3.5 (#32224), `c7518dbec` MMVQ `ne11` gate RDNA3_5 (#32308), `0bc838c75` Q4_K/Q5_K MMVQ↔MMQ crossover RDNA2 (#34209) | — | **Already in the base and already accounted for**: this is why gate+up is one launch (the 40 fused calls) and why no few-row MMQ is taken at n=1 (few-row covers BS 2–24). Nothing left to port here |

**Verdict: PORT strix's `_fq` family, re-shaped as a fork-local new file, staged.**
No upstream or strix implementation removes a launch for *this* graph on *this*
backend; the fork-local copy exists because upstream's two candidate mechanisms
(#34122, #34307) are respectively a no-op on Qwen4 and NVIDIA-only.

### Corrections this plan makes to `CHECKLIST.md` §3

- **§3a is mis-stated.** `_fq` exists only in strix's tree; our
  `ggml/src/ggml-cuda/mmvq.cu`/`mmvq.cuh` contain no `_fq` (grep: 0 hits). It is
  not a "split" and it does not "halve the type-8 matvec launches". It deletes
  the **quantize** launch that `ggml_cuda_mul_mat_vec_q` (`mmvq.cu:1587`)
  emits unconditionally at `mmvq.cu:1682-1689` before every matvec. The caller
  that emits the "duplicate" is that function, called from `ggml-cuda.cu:2282`
  (`MUL_MAT`) and `:2375` (`MUL_MAT_ID`) — there is no duplication to remove,
  and 28 420 → 14 210 is not attainable by any mechanism.
- **§3b is worth ~0.2 % on Qwen4**, not "the largest structural reduction": the
  same-activation pairs are already single matmuls in the model graph, the
  strongest remaining pair (`wqkv_z` Q5_K + `ssm_beta_alpha_cat` Q8_0) is
  mixed-type and cannot share a group kernel, and the ffn pair is
  `MUL_MAT_ID` + `MUL_MAT` (#34307 excludes exactly that).
- **§3c is ~80 % shipped**: gate+up+SiLU is already one launch
  (`mul_mat_vec_q<(ggml_type)23,1,true>`, 40/token). What is left is the
  `moe_weighted_reduction_f32` launch (40 × 3.3 µs = 0.13 ms, 0.3 %) plus the
  fused-down epilogue that is IQ4_NL-only in strix.

## Change

**One mechanism: `_fq` — quantize the activation inside the matvec kernel, on
RDNA3.5, at one column (decode).** Off path is the current two-launch path,
source-identical.

### Files (our base `14c8f565c`)

| file | change |
|---|---|
| `ggml/src/ggml-cuda/mmvq-fq.cuh` (new) | declarations only: `ggml_cuda_mmvq_fq_ok(...)`, `ggml_cuda_mul_mat_vec_q_fq(...)`, the per-stage type/K table |
| `ggml/src/ggml-cuda/mmvq-fq.cu` (new) | port of strix `mmvq.cu:1541-2410`, minus the strix-local dependencies: `mmvq_fq_block_sum`, `mmvq_fq_quantize_y`, `mul_mat_vec_q_fq<type,has_fusion,nwarps,pf>`, `mul_mat_vec_q8_0_fq_rows`, the K-quant wide row kernel, and the launcher's `nwarps` downshift |
| `ggml/src/ggml-cuda/mmvq.cu` | one hook between the compute-buffer padding clear (`:1671-1680`) and the `src1_q8_1` allocation (`:1682`), i.e. before `quantize_row_q8_1_cuda` at `:1688`: `if (ggml_cuda_mmvq_fq_enabled() && ggml_cuda_mul_mat_vec_q_fq(ctx, src0, src1, ids, dst, fusion)) return;`. Nothing else in the file changes |
| `ggml/src/ggml-cuda/common.cuh` or the new `.cu` | `ggml_cuda_mmvq_fq_enabled()` — env read once, static |
| `tests/test-backend-ops.cpp` | no edit expected: `MUL_MAT` already dispatches through `ggml_cuda_mul_mat_vec_q`, so a case `m=2048, n=1, k=2048` of Q8_0/Q6_K/Q5_K/Q4_K exercises the path (`run.py op`) |

Deliberately **not** ported from strix (all strix-local and would break the
new-file rule): `ggml_cuda_mmb_dq_packed` / `x_pk`, the MMB_DENSE_R2 packed
layout, `fusion.y_gate`/`y_norm_w` prologues, and the `fq_prologue` /
`fq_gdn_gate` graph matchers. Those are stage 4 upside, not this plan.

### Mechanism

1. The kernel block = `nwarps` waves, one output row per wave. On entry the
   block quantizes the single activation row (F32, `ne10` values) into LDS as
   `block_q8_1` — 4 lanes per block, 8 values per lane, `amax` with the same
   `shfl_xor(1)/shfl_xor(2)` order and `d = amax/127`, `roundf(x/d)`, and
   `ds.y` from the same butterfly as `warp_reduce_sum<32>` in `quantize_q8_1`.
2. Every wave then runs the existing per-row K loop against that LDS copy, so
   **each output row is bit-identical** to `quantize_q8_1` + `mul_mat_vec_q<type,1>`.
   It is a launch reduction, not a work reduction: the arithmetic is unchanged;
   the q8_1 global write + re-read (8–32 KB per matvec) disappears, and the
   quantization is *replicated per block* (`nrows/nwarps` blocks), which is the
   cost that makes K-dependent thresholds necessary.
3. `nwarps` starts at 16 and halves (16/8/4) until at least `2 × nsm` blocks are
   in flight — needed for our narrow matvecs (260 rows, 64 rows) on 8 CUs;
   `2 × nsm = 16` blocks. Long rows with few rows take the deeper-prefetch
   variant, and Q8_0 rows with `ne00 ≤ 512 && nrows ≥ 4096` take the
   `fq_rows` whole-row variant (strix `mmvq.cu:2202-2317`).
4. Stage table (fork-local thresholds, copied from strix and re-validated):
   - stage 1: Q8_0, Q6_K, `ne10 ≤ 2048`;
   - stage 2: + Q4_K, Q5_K, Q6_K through the wide kernel, `ne10 ≤ 2048`, or
     `ne10 ≤ 4096 && nrows ≤ 2048` for the non-ID case;
   - stage 3 (opt): + IQ3_S/IQ4_NL/IQ4_XS behind the same knob (strix reports
     them exact because their `vec_dot` reads only the block scale);
   - Q8_0 at `ne10 > 2048` (the k = 4096 shape) stays on the two-launch path in
     all stages until arm 7 measures it: strix's own numbers show in-kernel
     quantization losing above K ≈ 2560.
   - Hard bound in every stage: `ne10 % QK8_1 == 0` and
     `(ne10/32)·sizeof(block_q8_1) ≤ 16 KiB` (i.e. `ne10 ≤ 14563`), LDS.

### Env gate

`GGML_CUDA_MMVQ_FQ`: `0` off (default for the first iteration), `1` stage 1,
`2` stage 1+2, `3` all types. Same binary, same source for both arms; the off
path is the current code (the hook returns false immediately and the existing
`quantize_row_q8_1_cuda` + `mul_mat_vec_q` sequence runs unchanged, same kernel
instantiations).

### Declines (fall through to today's path, never assert)

- not `GGML_CUDA_CC_IS_RDNA3_5` (the kernel assumes wave32 sub-group reduction
  order and has no gfx9/gfx10 tuning; on NVIDIA #34307's group path covers the
  same ground upstream);
- `ids != nullptr` with `x_bias`/`gate_bias`, or `fusion->shared_up != nullptr`
  (our shared-expert fusion, ~40 launches/token: keep two-launch there);
- `fusion->x_scale`/`gate_scale` (NVFP4-only today);
- `ncols_dst != 1`, `src1->type != F32`, `dst->type != F32`, dst not contiguous;
- `src1->data % 16 != 0` or `nb[1..3] % 16 != 0` (the `float4` activation loads);
- `ne10 % QK8_1 != 0`, `(ne10/32)·sizeof(block_q8_1) > 16384`;
- type outside the stage's list, or K above the stage's threshold;
- a weight in a compute buffer with un-clearable padding (keep the existing
  `cudaMemsetAsync`, strix does the same);
- split graph / second stream: no special handling needed (`ctx.stream()`), but
  the hook stays inside `ggml_cuda_mul_mat_vec_q` so nothing runs out of order.

### HIP-only

Yes. `mmvq.cu`/`fusion.cu` are the CUDA backend's files (as with every existing
fusion rule); Vulkan has separate shaders and its own `quantize_q8_1` pipeline.
Vulkan decode is already 4–5 % ahead of HIP, so a Vulkan port is not where the
deficit is (`DECODE-FA-GATE-2026-12-13.md`, "Remaining decode gap").

## Expected gain

Per token at 16K, from the census above. Coverage of the 453 quantize launches:

| stage | launches covered | µs/launch removed (kernel + gap) | ms/token | % of 49.9 ms |
|---|---:|---:|---:|---:|
| 1 (Q8_0 ≤ 2048, Q6_K) | 182 + 81 = 263 | 3.79 | **1.00** | **2.0 %** |
| 2 (+Q4_K/Q5_K wide) | +70 = 333 | 3.79 | **1.27** | **2.5 %** |
| 3 (+IQ4_XS/IQ4_NL) | +40 = 373 | 3.79 | **1.42** | **2.8 %** |
| upside: Q8_0 k=4096 if it holds | +40 = 413 | 3.79 | 1.58 | 3.2 % |
| ceiling: all 453 | 453 | 3.79 | 1.73 | 3.5 % |

`3.79 µs = 1.59 µs kernel + 2.2 µs gap`. The 182 is the 222 Q8_0 non-fused
calls minus the k=4096 group; that split is an assumption the arm-5 census
confirms or corrects (a ±40 error moves stage 1 by ±0.15 ms). Steady-state
rates:

| depth | now (ms) | stage 2 (ms) | t/s now → stage 2 |
|---|---:|---:|---|
| 8K | 49.2 | 47.9 | 20.33 → **20.85** (+2.6 %) |
| 16K | 49.9 | 48.6 | 20.03 → **20.55** (+2.6 %) |
| 64K | 54.6 | 53.3 | 18.32 → **18.76** (+2.4 %) |

**This is a 2.0–2.8 % claim, i.e. at the bar, not comfortably above it.** Say so
up front: a 1.5 % result means "mechanism confirmed, gain below the bar" and is
recorded, not shipped as a perf patch. Not included in the number, and not to be
claimed: the latency-bound short-row matvecs (Q6_K 8192×256 at 32 GB/s, routed
down at 49 GB/s, ~4.6 ms combined) — `_fq` does not touch them; they need a
separate occupancy/fixed-grid mechanism (§3e territory), which is why this plan
does not promise 5 %+.

## Test matrix

`bench/run.py` only, `-r 5`, `gpu-first`, order-reversed triples
(off/on/on/off/off/on), same binary via `--env GGML_CUDA_MMVQ_FQ=<n>`. `b pair`
cannot express a same-binary env A/B (one `--env` for both arms), so every arm
is a separate `b abs`.

| # | what | command | pass looks like |
|---|---|---|---|
| 1 | decode 16K, **the claim** | `run.py b abs iter12-tg16-{off,on} BIN 16384 --pp 0 --tg 128 --reps 5 [--env GGML_CUDA_MMVQ_FQ=0]` ×3 order-reversed | ≥ 2 % paired over **20.03 ± 0.19**; ≥ 2× the paired sd |
| 2 | decode 8K and 64K | same at `8192` (from 20.33) and `65536` (from 18.32) | same sign at both; 64K is the depth check (the launch surface is depth-flat, so a smaller 64K delta means attention/§3f is eating share) |
| 3 | prefill guard | `run.py b abs iter12-pp-{off,on} BIN 16384 --pp 2048 --tg 0`, and at `65536` | **< 0.5 % loss** vs **295.7 / 265.7**; the path is gated at `ncols_dst == 1`, so this is expected null — a non-null here means the hook fires in prefill |
| 4 | decode numerics (**the gate**) | `run.py ppl iter12-ub1 BIN --ub 1 --ctx 12288 [--env GGML_CUDA_MMVQ_FQ=0]` | identical to **4 dp** against the control (4.7672 at 16K-depth decode shape). Bit-exactness is the design claim, so *any* digit change = the port diverged from `quantize_q8_1` |
| 5 | trace, per-kernel proof | `run.py p iter12-dec BIN 16384 --tg 128` on both arms | `quantize_q8_1` **57 946 → ≈15 400 (stage 2) / ≈10 200 (stage 3)** — the ~40 fused `shared_up`, ~40 k=4096 and ~40 IQ4_XS calls stay; MMVQ per-call `mean_us` grows by **less** than the removed 1.59 µs; total kernel time −1.0…−1.3 ms/token |
| 6 | op correctness | `run.py op iter12 BIN MUL_MAT --case "<m=2048,n=1,k=2048,q8_0>"` (and one each of Q6_K/Q5_K/Q4_K) | pass with `MODE_TEST`; this is the first iteration where the op test actually covers the change |
| 7 | stage boundary | repeat arm 1 with `--env GGML_CUDA_MMVQ_FQ=1` and `=3` | stage 3 ≥ stage 2 ≥ stage 1, else a stage's kernel is a net loss and is dropped (this is the tuning knob, not a new plan) |

- **KLD shape:** a full-vocab `-c 512 --chunks 4` KLD is **not** a valid gate
  here — it batches 512 tokens and the path only runs at `n_tokens == 1`, so it
  would read the floor for both arms and prove nothing. Arm 4 (`ppl --ub 1
  --ctx 12288`) is sufficient *because the mechanism is arithmetic-preserving*:
  the same q8_1 bytes are produced, so bit-equality to 4 dp is both the
  achievable and the expected result. If arm 5 shows the fq arm deviating, add
  `run.py k <tag> BIN BIN --env-base GGML_CUDA_MMVQ_FQ=0 --env-test =2` at
  `--ctx 512 --chunks 4` as a *sanity* null (it must read the floor; a non-null
  there means the gate leaked into prefill).
- **Tester note (§5 of the checklist):** `run.py p` bins by the 10 indexer calls
  per graph; Qwen4 has the indexer so bins are cut correctly. Expected bin after
  the change: **~2 204 → ~1 870 kernels/token, ~38–40 ms/bin**; a bin that keeps
  2 204 kernels means the hook did not fire.

## Accept criteria

1. **≥ 2 % paired `tg128` at 16K or 64K, same sign at the other two depths**,
   median of 3 order-reversed rounds, ≥ 2× the paired sd. This is the decode
   branch of the project rule.
2. **No prefill loss:** `pp2048` at 16K and 64K within noise (< 0.5 % loss).
   The change cannot act on prefill by construction; a delta means the hook
   fired outside `ncols_dst == 1` and is a reject regardless of the sign.
3. **PPL at `--ub 1 --ctx 12288` identical to 4 dp** (the mechanism is
   bit-exact; not "within the floor").
4. **The trace shows the launch reduction** (`quantize_q8_1` ≈ 3.7× fewer calls,
   total kernel time lower by 1.0–1.3 ms/token) **and** MMVQ per-call growth
   smaller than the removed time. A win without the trace is not accepted.
5. Op tests pass for the four weight types.

Otherwise reject and record — with the trace numbers, since the trace is what
separates "wrong mechanism" from "right mechanism, below the bar".

## Risks

- **R1 — the quantize was never on the critical path (the falsifier).** If the
  fq arm's trace shows MMVQ `mean_us` rising by ≈1.6 µs while `quantize_q8_1`
  disappears, the work moved rather than vanished and the gain is 0.2–0.5 %
  (kernel time only, gap already free). The 2204 × 2.2 µs accounting and the
  CUDA-only PDL argue against it, but this is the single observation that
  decides the plan.
- **R2 — the 40-CU tuning does not transfer.** `MMVQ_FQ_NWARPS 16` and the
  `2 × nsm` downshift were tuned on gfx1151 (Strix Halo, 40 CU). At 8 CUs a
  16-warp block is 512 threads and 8–16 KiB LDS per block; if occupancy halves,
  the matvec slows more than the launch saves. Arm 7 is the mitigation; a
  nwarps sweep {4,8,16} is implementation-time tuning, not a plan variant.
- **R3 — long K.** Strix measured in-kernel quantization *losing* at K ≥ 2560
  (`MMVQ_KQW_MAX_NCOLS 2048` comment, with two model numbers). Our k=4096
  (40 launches) is therefore excluded from stage 1; enabling it is a separate
  measured arm (upside, +0.3 %).
- **R4 — the "layout artifact" risk in the launch census.** If the 222 type-8
  calls were one call per expert per owner rather than per matmul, grouping
  could not remove work. Measured answer: they are one per `ggml_mul_mat` (the
  40 IQ4_XS MUL_MAT_ID calls already cover all 8 experts in a single launch via
  `grid.y = nchannels_dst = 8`), and the graph builder concatenates the pairs.
  So §3b has nothing to win and `_fq` has exactly 453 launches to delete — the
  census is the *supporting* evidence for this plan, not a threat to it.
- **R5 — per-call cost is real bandwidth, not overhead.** Checked before
  promising: routed gate+up runs at 127 GB/s and attention at 96 GB/s, i.e.
  saturated; those 290 launches are not reducible and are not in the claim. The
  unsaturdated rows (Q6_K short rows 32 GB/s, routed down 49, GDN 77) are
  latency-bound and are explicitly *out* of this plan's number.
- **R6 — the change is invisible to the standard KLD.** `-c 512 --chunks 4` sees
  nothing at `n_tokens == 1`. Gate at `--ub 1` instead (arm 4), and do not
  accept a "KLD at the floor" line as evidence for this patch.
- **R7 — rebase burden.** strix's version edits `mmvq.cu` heavily and depends on
  their MMB/`x_pk` plumbing. Porting it as edits would conflict on every
  upstream MMVQ touch (the weekly `git am --3way` check). The plan mandates a
  new file + one hook; if the implementer cannot express it that way, stop and
  report (implement → plan), do not carry a modified `mmvq.cu`.
- **R8 — build time / instantiation count.** `_fq` is templated on
  `type × has_fusion × nwarps × pf`; strix keeps this to a handful by
  `if constexpr`-style dispatch. If the template set explodes the HIP build
  time (already ~13 min), the nwarps dimension collapses to a runtime branch.

## Next if it fails

Re-rank; do not improvise (loop contract: review→plan on reject, and test→plan
always).

1. **Gain 1.0–1.8 % (most likely partial outcome):** keep the tested stage,
   record it as a mechanism win below the bar, and take **§3f** next — the
   q8_0→f16 KV conversion (`dequantize_block_q8_0_f16` 20 calls × 53.7 µs +
   `k_get_rows` 20 × 42.9 µs = **1.93 ms/token, 3.9 %**) narrowed to the
   selected rows of the sparse tile. Its own ceiling is 1.07 ms (2.2 %) if only
   the conversion is fused, and it is our own patch (`hip-sparse-tile-rdna.patch`)
   so there is nothing to port. Needs its own plan.
2. **≈0.3 % with the trace showing the launches gone:** the quantize was already
   free; the decode wall is then the remaining ~1 196 non-matvec, non-quantize
   launches (norm / hyper-connection / elementwise / GDN, ≈5.2 ms of kernel plus
   2.6 ms of gap = 7.8 ms, and §3f owns another 1.9 ms of it) — that is iter11's
   §2b mechanic applied to decode, not this plan. Hand it back with the trace.
3. **Negative:** check the census first (`GGML_CUDA_MMVQ_FQ=1` must engage on
   ≥250 calls/token); if it engages and still loses, the kernel shape is wrong
   (R2/R3) — try `nwarps` 4/8 and the `fq_rows` variant, then abandon, do not
   re-attempt from another angle in this series.
4. **Do not re-plan §3b (§3b/§3c/§3e) on this model.** Grouping has ~1
   shared-activation launch per layer (0.2 %), routed gate+up fusion is already
   shipped (0.3 % left, and IQ4_NL-only in the only known implementation), and
   §3e's remaining strix commits are per-model prologues (GDN gate, PAD) that
   need their own measurement, not a bundle.
