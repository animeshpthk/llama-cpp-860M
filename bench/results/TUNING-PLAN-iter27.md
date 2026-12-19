# TUNING-PLAN — iter27

## Target

**Nanbeige4.3-3B dense Q6_K prefill matmuls on HIP (gfx1152): the RDNA3.5
`ggml_cuda_should_use_mmq` Q6_K threshold `ne11 <= 256`, which sends ub512
dense Q6_K MUL_MATs through dequant-to-F16 + `Cijk` hipBLAS instead of the
already-compiled `mul_mat_q<Q6_K,128>` MMQ kernel.**

This iteration is narrowed to **one mechanism**: a host-only, default-off,
RDNA3.5-only env-gated forced-MMQ extension of the existing Q6_K dense threshold
in `ggml_cuda_should_use_mmq()`. No model/layer/shape hardcoding, no new kernel,
no new template instantiation, no config-row retune, no Q8_0/Q4_K/Q5_K change,
no MoE/MUL_MAT_ID change. It is a direct probe, not a claim that MMQ wins.

Why this is the largest remaining deficit after iter26 closed the D128
attention-width route (numbers from `bench/results/MODEL-ISA-AUDIT-2026-12-19.md`):

| Nanbeige trace (q8_0/q5_1) | total | Q6_K path = Cijk + dequant + convert | share |
|---|---:|---|---:|
| d0 (4 × pp2048 batches) | 37.37 s | 62.9 % + 10.7 % + 3.8 % | **77.4 %** |
| d16k (incl. 16K fill) | 207.21 s | 34.3 % + 5.8 % + 2.1 % | **42.2 %** |
| d16k timed-at-depth | ~88.4 s decomposed | ~33 % of timed batch time | **~33 %** |
| 64K / 128K (projected) | — | Q6_K path share shrinks with depth | **~12 % / ~6.5 %** |

- Current dispatch: `ggml_cuda_should_use_mmq` on RDNA3.5 Q6_K returns
  `ne11 <= 256` (`ggml/src/ggml-cuda/mmq.cu:502` in the audit; verify in the
  baseline worktree), so ub512 (`ne11=512`) takes `dequantize_block_q6_K<__half>`
  + half/float convert + `Cijk` hipBLAS. The d0 trace is ~77 % that path; the
  audit's static metadata for `mul_mat_q<Q6_K,128,...>` is clean (211 VGPR,
  0 spills, 16 WMMA, 2,742 static instr, ~38.7 KiB dynamic LDS).
- The Phase-3 ubatch sweep (`d0 pp2048 q8_0/q5_1`, reps 3, order-interleaved
  `512/256/128/128/256/512`) gave **ub512 406.62/393.42 t/s**, ub256
  377.50/372.19 t/s, ub128 312.17/309.79 t/s. Smaller ubatch is slower, so
  ub256 crossing the threshold is **not** a clean MMQ test — direct forced MMQ
  at ub512 is the decisive probe.
- Expected value is **shallow/mid-context prefill throughput**; it does not
  raise the context/memory ceiling. Generic Q6_K dense dispatch also touches
  Groot's ~10 % Q6_K BLAS share (Groot MoE already returns true via
  `n_experts >= 64`).

## Prior art

Checked 2026-12-19 against upstream llama.cpp PR/issue search, current upstream
raw source (`c000059b`), and `halo-box/strix-llama.cpp` (README, commits, PRs).
Links and measured/structural comparisons:

1. **PR #18666, merged `d2ff4e23acd0724b44e0af72fd7e37fed4c1a6a6`** —
   https://github.com/ggml-org/llama.cpp/pull/18666 — “HIP: adjust RDNA3.5 MMQ
   kernel selction logic”. It set the current RDNA3 Q6_K threshold:
   `ne11 <= (GGML_CUDA_CC_IS_RDNA3_0(cc) ? 128 : 256)`, with Q2_K `<=128` and
   IQ2_XS/IQ2_S bypassed on RDNA3.5; high expert counts (`>=64`) return MMQ.
   Upstream's own RDNA3.5 Q6_K rule is therefore 256, not ub512. **Adopted as the
   baseline threshold, not reimplemented**; this plan only adds an env-gated
   forced-true branch for RDNA3.5 dense Q6_K >256 beyond it.
2. **PR #18537, merged `968929528c6a05e10249366fbe5f0330ad9af678`** —
   https://github.com/ggml-org/llama.cpp/pull/18537 — “mmq.cu: tune
   mmq/rocblas switching for RDNA”. It introduced the RDNA-vs-RDNA4
   `should_use_mmq` split and RDNA4's “MMQ consistently faster” rule
   (`#18537#issuecomment-3706422301`). RDNA3.5 kept the conservative Q6_K
   `ne11` cutoffs in #18666. Our probe tests whether that RDNA3.5 cutoff also
   leaves ub512 Q6_K on the table; it does not change RDNA4.
3. **PR #32224, merged `8d19519d4a956485a4bc8b513d724b735ca7546e`** —
   https://github.com/ggml-org/llama.cpp/pull/32224 — “HIP: few-row MMQ with
   WMMA for RDNA3.5”. Adds `mul_mat_q_few_wmma` for RDNA3.5 with measured
   column ranges (Q6_K `6..16`, tuned on gfx1151); it intercepts `ne11 <= 16`
   before `ggml_cuda_should_use_mmq` and is irrelevant at `ne11=512`. Confirms
   RDNA3.5 MMQ/Q6_K is already actively tuned for small column counts, but
   supplies no dense ub512 threshold/fix.
4. **PR #28195, merged `4dd6dd4b96f32eb53a91d659bbff8b37bbd282b9`** —
   https://github.com/ggml-org/llama.cpp/pull/28195 — “HIP: use 64-row MMQ
   tiles for some quant types on RDNA3.5”. Prior tile tuning relevant to the
   clean Q6_K MMQ kernel metadata; not a dispatch-threshold change. Verify
   ancestry in worktree (Tier 0).
5. **PRs #23227 / #26079** (MFMA batch/decode crossover; merged) and their
   follow-ups are **not applicable**: CDNA `amd_mfma_available(cc)` branches,
   not RDNA3.5 WMMA. No upstream or strix dense Q6_K threshold patch for RDNA3.5
   was found in open/closed PR/issue search (`should_use_mmq`, Q6_K, ne11,
   RDNA3.5).
6. **`halo-box/strix-llama.cpp`** — commit
   `bb030afc5fcfc83cb7e669606da509b9fd1e8127` (“hip: optimize RDNA3.5 MoE
   inference paths”) and current strix `ggml/src/ggml-cuda/mmq.cu` keep the same
   `GGML_TYPE_Q6_K: return ne11 <= 256` line; strix adds `GGML_Q6_COMPACT_J`
   and Q6_K J32/J48 selection only for `MUL_MAT_ID`/MoE, plus fused decode
   quantization. README lists RDNA3.5 MMQ/MMVQ tile configs and Q6_K decode
   fusion, **no dense Q6_K forced-MMQ-at-ub512 gate**. No port candidate.
7. **Existing `GGML_CUDA_FORCE_MMQ`** is a compile-time `#ifdef` macro
   (`mmq.cu`, documented in `docs/build.md`) that forces MMQ for every supported
   quant/architecture and requires a rebuild. It is not an arm: it would change
   Q8_0/Q4_K and all architectures and cannot be toggled per process. A
   host-only RDNA3.5 Q6_K dense env gate does not exist; that is the measured
   reason for this small probe.

Prior-art check is a planning input only; Tier 0 must run the ancestry checks in
the worktree before building (AGENTS rule 8):

```bash
WT=$BENCH_SRC/llama-iter27   # /var/home/fine/llama-swap/bench/direct/src/llama-iter27
git -C "$WT" merge-base --is-ancestor d2ff4e23acd0724b44e0af72fd7e37fed4c1a6a6 HEAD  # #18666 expect true
git -C "$WT" merge-base --is-ancestor 968929528c6a05e10249366fbe5f0330ad9af678 HEAD  # #18537 expect true
git -C "$WT" merge-base --is-ancestor 8d19519d4a956485a4bc8b513d724b735ca7546e HEAD  # #32224 expect true
git -C "$WT" merge-base --is-ancestor 4dd6dd4b96f32eb53a91d659bbff8b37bbd282b9 HEAD  # #28195 verify
```

If any “present” check is false, or the baseline worktree differs from the
threshold/source description below, stop and return to planner.

## Change

**Worktree:** fresh `$BENCH_SRC/llama-iter27` (`/var/home/fine/llama-swap/bench/direct/src/llama-iter27`),
branch `iter27-q6k-mmq-ub512`, based on baseline `98ab422e0` (upstream
`c000059b` + 7-patch series). Do not modify
`/var/home/fine/gitclones/igpu-build` or `build-igpu/bin`; build/scratch only
under `/tmp/opencode/iter27-*`.

**Production files (one source file):**

- **`ggml/src/ggml-cuda/mmq.cu`** only.
  - Add a cached host-only env read helper for
    **`GGML_CUDA_MMQ_RDNA35_Q6K_FORCE`**:
    - unset or `0` = exact baseline path (default off);
    - `1` = force the Q6_K dense RDNA3.5 `should_use_mmq()` decision true;
    - any other value = log a warning once and stay off (match
      `GGML_CUDA_MMQ_PREC` style).
  - In `ggml_cuda_should_use_mmq()`, only inside the existing
    `amd_wmma_available(cc)` → `GGML_CUDA_CC_IS_RDNA3(cc)` branch's
    `case GGML_TYPE_Q6_K`, after the existing `n_experts >= 64` early return and
    before the `ne11 <= 256` return:

    ```cpp
    case GGML_TYPE_Q6_K:
        if (GGML_CUDA_CC_IS_RDNA3_5(cc) && n_experts == 0 &&
            ggml_cuda_should_force_mmq_q6k_rdna35()) {
            return true;
        }
        return ne11 <= (GGML_CUDA_CC_IS_RDNA3_0(cc) ? 128 : 256);
    ```

  - **Eligibility (generic, no Nanbeige/layer/expert/model constants):**
    1. `GGML_CUDA_CC_IS_RDNA3_5(cc)` only (gfx1150/1151/1152 family; not
       RDNA3.0, RDNA4, CDNA, NVIDIA);
    2. `type == GGML_TYPE_Q6_K`;
    3. dense `MUL_MAT` calls pass `n_experts = 0` (`ggml_cuda_mul_mat`); the gate
       requires `n_experts == 0`. `MUL_MAT_ID` passes `n_experts = src0->ne[2]`
       and is untouched: Groot MoE `n_experts >= 64` already returned true;
       smaller-expert MoEs keep their existing threshold;
    4. all earlier `should_use_mmq` guards remain above and unchanged:
       `GGML_CUDA_FORCE_CUBLAS` still returns false, unsupported type / shared
       memory `<48 KiB` / compiled arch `< DP4A` still return false,
       `GGML_CUDA_FORCE_MMQ` still returns true, and the `n_experts >= 64`
       early return still applies.
  - **Fallback/dispatch:** no new fallback path; if the gate returns true the
    expression still calls the existing `ggml_cuda_mul_mat_q()` with the
    existing `ggml_cuda_mmq_get_J_best()` tile choice, existing
    `ggml_cuda_mmq_needs_fallback(ne01)` handling and already-compiled
    `mul_mat_q<Q6_K,128,...>`/`quantize_mmq_q8_1` kernels. At `ne11 <= 256` the
    result is identical to baseline; at `ne11 > 256` the only change is the
    extra forced-true path. No raw hipBLAS fallback inside the MMQ call is
    added; if MMQ is ineligible/fails, that is a correctness reject, not a
    silent fallback.
  - **Off-path codegen/symbol contract:** `mmq.cu` is a host-only TU in the
    baseline audit (no `.hip_fatbin`), and no device-source file, template,
    config row or kernel body is edited. With `GGML_CUDA_MMQ_RDNA35_Q6K_FORCE`
    unset/`0`, every dispatch decision and launch must equal baseline:
    1. object set/count identical (172 `*.cu.o`) and no added/removed device
       symbols;
    2. normalized device disassembly and metadata for all device objects,
       including `template-instances/mmq-instance-q6_k.cu.o` (baseline sha256
       prefix `305ac4d280556134`; `mul_mat_q<Q6_K,128,...>` 211 VGPR/36 SGPR,
       0 spills, 0 private, 0 fixed LDS/dynamic `mmq_get_nbytes_shared`, 2,742
       static instr, 16 WMMA), zero instruction differences after ignoring
       build-path/`__hip_cuid`/address columns;
    3. `mmq.cu` host object may change only for the cached helper/decision
       branch; verify no new template instantiation and that gate=0 selects the
       same `mul_mat_q<Q6_K,128,...>` symbol for `ne11=512` as gate=1 (a trace
       at Tier 4 confirms the symbol).
    Any unexplained off-path codegen/symbol difference is a Tier 0 stop/return
    to planner before any GPU work.

**Test-only Stage-0 fixture (explicitly removable):**
`tests/test-backend-ops.cpp`

- Check `make_test_cases_perf()` first for existing exact Q6_K/Q8_0 shapes; if
  absent add four generic perf cases (no model names):
  - `test_mul_mat(GGML_TYPE_Q6_K, GGML_TYPE_F32, 10752, 512, 3072, {1, 1}, {1, 1})`
    (gate/up shape, 33.82 GFLOP/run);
  - `test_mul_mat(GGML_TYPE_Q6_K, GGML_TYPE_F32, 3072, 512, 10752, {1, 1}, {1, 1})`
    (down shape, 33.82 GFLOP/run);
  - the same two m/n/k shapes with `GGML_TYPE_Q8_0` as the Q8_0 sibling/control
    (Q8_0 already uses MMQ at gate 0 and gate 1 on RDNA3.5).
- Add eval siblings for the two Q6_K shapes (`n=512 > 256` so the gate path is
  actually exercised; if the CPU reference on the full shapes is too slow,
  add a smaller generic Q6_K `m=512,n=512,k=1024` eval case and verify it
  reaches the gate — do not substitute `n<=256`, which never enters the gate).
  Per the HANDOFF trap, perf cases are not in `make_test_cases_eval()`; a
  targeted eval fixture is required for Tier 1.
- Verify the exact printed row strings before timing; the expected contiguous
  fields are e.g.
  `type_a=q6_K,type_b=f32,m=10752,n=512,k=3072,bs=[1,1],nr=[1,1],per=[0,1,2,3],v=0`
  and `...m=3072,n=512,k=10752...`, with `type_a=q8_0` for the siblings.
  Remove the iteration-only perf/eval fixtures before any production commit
  unless the reviewer adopts them as generic coverage.

No other files change. Shipped suite gates stay fixed on both arms:
`GGML_CUDA_MMVQ_FQ=2 LLAMA_IDX_K_RAW=1` (the dropped sparse-quant gate is not
passed). KV fixed across arms: `--ctk q8_0 --ctv q5_1`.

## Expected gain

Amdahl arithmetic from the measured profile: for a Q6_K-path speedup
`r = t_old/t_new` and path share `s`, e2e gain is `100 * s * (1 - 1/r)` percent.

| depth / basis | Q6_K path share `s` | r=1.05 | r=1.08 | r=1.10 | r=1.20 | r=1.30 | r=1.50 |
|---|---:|---:|---:|---:|---:|---:|---:|
| d0 q8_0/q5_1 trace | 77.4 % | +3.69 % | +5.73 % | +7.04 % | +12.9 % | +17.9 % | +25.8 % |
| d16k whole trace | 42.2 % | +2.01 % | +3.13 % | +3.84 % | +7.03 % | +9.74 % | +14.1 % |
| d16k timed-at-depth | ~33 % | +1.57 % | **+2.44 %** | +3.00 % | +5.50 % | +7.62 % | +11.0 % |
| 64K projected (share ~12 %) | 12 % | +0.57 % | +0.89 % | +1.09 % | +2.00 % | +2.77 % | +4.00 % |
| 128K projected (share ~6.5 %) | 6.5 % | +0.31 % | +0.48 % | +0.59 % | +1.08 % | +1.50 % | +2.17 % |
| Groot d0 Q6_K BLAS share | ~10 % | +0.48 % | +0.74 % | +0.91 % | +1.67 % | +2.31 % | +3.33 % |

- Pre-registered Stage-0 bar **r >= 1.08** on both Q6_K shapes is chosen to clear
  the project +2 % paired e2e bar at d16k timed (~+2.44 %) and d0 (~+5.73 %)
  with margin, while not demanding a deep-context win the mechanism cannot
  deliver: at 64K/128K the same r=1.08 projects only +0.89 %/+0.48 %.
- **Primary prediction:** genuinely bimodal. Forcing MMQ removes the
  dequant-to-F16 + convert overhead (14.5 % of d0) and runs the already-compiled
  211-VGPR Q6_K MMQ kernel, but adds `quantize_mmq_q8_1` and replaces a
  high-throughput `Cijk` FP16 GEMM with 16-WMMA int8 MMQ; the existing
  `ne11<=256` cutoff may already reflect that MMQ loses above 256. The ub256/128
  e2e slowness does **not** prove either direction because it also pays
  smaller-ubatch overhead. Only the direct ub512 single-op A/B decides.
- No below-bar exception is pre-registered: this is not bit-exact, not simply
  removed work, and returns no ≥100 MB capacity claim. If e2e is below the
  speed bar, reject/no-ship.

## Test matrix

All GPU work is run by the **tester subagent only** (one GPU owner), through
`bench/run.py`, with `gpu-first` active (`tuned-adm active` = `gpu-first`,
`/sys/firmware/acpi/platform_profile` = `performance`), no build/CPU-heavy job
during any arm, `MemoryMax=27G`/`MemorySwapMax=0` intact, no
`BENCH_ALLOW_BUSY`, no stale GPU processes. Use `-r 5` for reportable e2e rows;
record binary SHA, sclk mean/max where available, raw tags under
`$BENCH_ROOT/results/runs/`. Target env gate:
`GGML_CUDA_MMQ_RDNA35_Q6K_FORCE=0/1`. All arms same binary `$B`; model:
`NAN=/var/home/fine/gitclones/llama.cpp/models/Nanbeige4.3-3B-Q6_K.gguf`
(`export BENCH_MODEL="$NAN"` for `b`/`k`/`ppl`; `--model "$NAN"` for `p`).
KV fixed **K=q8_0 / V=q5_1** (`--ctk q8_0 --ctv q5_1`). Build command pattern:

```bash
distrobox enter steambox -- bash -lc 'cd /var/home/fine/gitclones/llama-cpp-860M && \
  SRC=/var/home/fine/llama-swap/bench/direct/src/llama-iter27 \
  BUILD=/tmp/opencode/iter27-build OUT=/tmp/opencode/iter27-dist \
  SKIP_DEVICE_CHECK=1 bench/build_igpu.sh'
# B=/tmp/opencode/iter27-build/bin
```

**Tier 0 — build/static/off-path contract (implementer + reviewer; no GPU or
tester only if smoke needed).**

- Fresh worktree `$BENCH_SRC/llama-iter27`, branch `iter27-q6k-mmq-ub512`
  from `98ab422e0`; never modify `igpu-build`/`build-igpu/bin`.
- Run the four `git merge-base --is-ancestor` checks above; confirm source has
  `ggml_cuda_should_use_mmq` RDNA3 Q6_K `ne11 <= 256` (audit line
  `mmq.cu:502`), `GGML_CUDA_FORCE_MMQ`/`FORCE_CUBLAS` guards, dense call
  `n_experts=0` vs `MUL_MAT_ID` `n_experts=src0->ne[2]`, and
  `ggml_cuda_mmq_get_J_best`/`mmq-config` select `J=128` for Q6_K at
  `ncols=512` with shared memory under `smpbo`. Confirm
  `mul_mat_q<Q6_K,128,...>` and `quantize_mmq_q8_1` are already compiled (no
  new instantiations).
- Build canonical dual via `bench/build_igpu.sh` in `steambox`; report rc,
  binary SHAs, object count. Run the off-path codegen/symbol comparison
  contract above for gate unset/0 vs baseline; require zero target-kernel
  metadata/disassembly/symbol differences and no new objects. If gate 0
  differs, stop and return to planner.

**Tier 1 — correctness (tester, same binary; stop on failure).**

- Targeted Q6_K `MUL_MAT --test --dev ROCm0` at gate 0 and gate 1 with the new
  eval fixture (`n=512` Q6_K gate/up and down shapes, plus smaller generic
  `m=512,n=512,k=1024` if used); verify exact printed filter against the case
  list, equal pass counts on gate 0/1, no trap/`NO_DEVICE_CODE`/fallback.
  Example:
  `bench/run.py op i27-test-q6k-g${g} "$B/test-backend-ops" MUL_MAT --test --dev ROCm0 --case "type_a=q6_K,type_b=f32,m=10752,n=512,k=3072" --env GGML_CUDA_MMQ_RDNA35_Q6K_FORCE=$g`
  (repeat for down; verify whether `--case` filter is regex and exact row is
  unique).
- Q6_K `MUL_MAT_ID --test --case "type_a=q6_K"` at gate 0/1 must pass with
  identical rows/counts (gate does not touch `MUL_MAT_ID`); Q8_0 sibling
  MUL_MAT test at gate 0/1 must pass and be dispatch-invariant.
- Optionally run broader `MUL_MAT --test --case "type_a=q6_K"` / full
  `MUL_MAT --test` if budget permits; record baseline reference counts on
  `98ab422e0`. Any gate-1 correctness failure rejects the mechanism.

**Tier 2 — decisive single-op perf (tester, same binary; stop gate).**

- Use the new/test-only perf fixture for exact shapes:
  - `CASE_UP="type_a=q6_K,type_b=f32,m=10752,n=512,k=3072,bs=[1,1],nr=[1,1],per=[0,1,2,3],v=0"`
  - `CASE_DN="type_a=q6_K,type_b=f32,m=3072,n=512,k=10752,bs=[1,1],nr=[1,1],per=[0,1,2,3],v=0"`
  - `CASE_UP_Q8`, `CASE_DN_Q8` = same with `type_a=q8_0`.
  Verify each filter matches exactly one printed row before timing; both Q6_K
  rows report 33.82 GFLOP/run.
- Interleaved arms per shape: order `0,1,1,0,0,1,1,0` (two order-reversed
  blocks, four samples per arm); unique tags, e.g.
  `bench/run.py op i27-s0-up-r${R}-g${g} "$B/test-backend-ops" MUL_MAT --dev ROCm0 --case "$CASE_UP" --env GGML_CUDA_MMQ_RDNA35_Q6K_FORCE=$g`.
  Repeat for `$CASE_DN`, `$CASE_UP_Q8`, `$CASE_DN_Q8`. `run.py op` does not
  record sclk; sample sysfs sclk if available and record ramps.
- Compute us/run, effective TF, paired ratios in both directions. **Stop gate
  (pre-registered):** continue to Tier 3/4 only if **both** Q6_K shapes
  (gate/up and down) have gate 1 **>= 1.08× faster** than gate 0 in both
  interleaved directions (or paired mean >=1.08× with CI < 0.5× effect), with
  the Q8_0 sibling gate0-vs-gate1 drift <=1 % as the system-drift control. If
  either Q6_K shape is <1.08× or loses, or the Q8_0 control drifts >1 % and
  does not settle on rerun, **stop**: no KLD/PPL, no e2e, no production patch;
  record evidence and re-rank. Do not amend thresholds or add arms in this
  branch.

**Tier 3 — numeric/policy hard gate (same binary, gate 0 vs gate 1, only after
Tier 2 passes; KV fixed `--ctk q8_0 --ctv q5_1`).**

**Floor classification (decided before GPU work):** Q6_K dequant-to-F16 +
`Cijk` hipBLAS uses **F16 activations**; MMQ uses **Q6_K weight decode to
int8×scales + q8_1-quantized activations** via int8 WMMA. This is **not** a
reduction re-association and does not preserve the exact operation set
(dequant+convert+Cijk vs `quantize_mmq_q8_1`+MMQ). It is a different
activation-precision/compute path. Per `AGENTS.md` rule 1 and the iter26
floor-selection table, the measured re-batching floor (**0.0114 mean KLD /
2.5 % top-p / 1.06 % PPL**) is reserved for changes that re-associate the same
exact arithmetic; it **must not be borrowed** for this path, and an arbitrary
intermediate tolerance (e.g. 0.001) is not allowed. The required gate is the
**same-binary control floor**:

- gate-on vs gate-off, same binary/config/KV, must match the same-binary
  control: **mean KLD ~0.000000, max KLD <= ~4.3e-5 (local max <=5e-5),
  top-p 100 %, identical PPL** at each shape. Report full mean/median/99.9 %/
  max KLD, top-p and PPL values.
- Any gate-on vs gate-off drift above that control floor is a **hard numeric
  reject**: no retune, no substitute floor, no switching to the 0.0114
  re-batching floor. (If the observed drift is nonzero but inside the
  re-batching floor, record it as information only and still reject under the
  current policy; accepting a precision-path trade would require a separate
  pre-registered policy decision, not an ad-hoc exception here.)
- Also run a same-binary **gate-0 vs gate-0 null pair** on `-c512 --chunks4
  --ub512` and report its control floor (expect mean ~0, max <=4.3e-5, top-p
  100 %, identical PPL); any gate-0 determinism failure is a stop.

Shapes that exercise the Q6_K prefill path at **ub512** (both arms fixed
`--batch 512 --ub 512`):

```bash
NAN=/var/home/fine/gitclones/llama.cpp/models/Nanbeige4.3-3B-Q6_K.gguf
export BENCH_MODEL="$NAN"
PP="$B/llama-perplexity"
BASE="--env-base GGML_CUDA_MMVQ_FQ=2 --env-base LLAMA_IDX_K_RAW=1 --env-base GGML_CUDA_MMQ_RDNA35_Q6K_FORCE=0"
TEST="--env-test GGML_CUDA_MMVQ_FQ=2 --env-test LLAMA_IDX_K_RAW=1 --env-test GGML_CUDA_MMQ_RDNA35_Q6K_FORCE=1"
bench/run.py k i27-kld-ub512 "$PP" "$PP" --dev ROCm0 --ctk q8_0 --ctv q5_1 \
  --ctx 512 --chunks 4 --batch 512 --ub 512 $BASE $TEST
bench/run.py k i27-kld-4096 "$PP" "$PP" --dev ROCm0 --ctk q8_0 --ctv q5_1 \
  --ctx 4096 --chunks 1 --batch 512 --ub 512 $BASE $TEST
# null control (gate 0 both sides):
bench/run.py k i27-kld-null-ub512 "$PP" "$PP" --dev ROCm0 --ctk q8_0 --ctv q5_1 \
  --ctx 512 --chunks 4 --batch 512 --ub 512 $BASE \
  --env-test GGML_CUDA_MMVQ_FQ=2 --env-test LLAMA_IDX_K_RAW=1 \
  --env-test GGML_CUDA_MMQ_RDNA35_Q6K_FORCE=0
```

- `-c512 --chunks4 --ub512` exercises the 512-token Q6_K prefill batch
  (`ne11=512 > 256`, gate active). `-c4096 --chunks1 --ub512` exercises deeper
  KV accumulation at the same 512-token path; it fits the 3B model under the
  27 G guard (verify headroom; do not run 8K/12K KLD without planner approval).
  If `-c4096` OOMs/refuses under 27 G, report it; do not substitute a different
  shape or extrapolate.
- **Decode guard:** `bench/run.py ppl` at `--ctx 12288 --ub 1 --chunks 1`
  `--ctk q8_0 --ctv q5_1` gate 0 vs gate 1 (two tags, same binary; decode
  selects MMVQ before MMQ and is excluded by the gate): expect identical PPL
  at the control floor; any drift is a reject. Include the same
  `GGML_CUDA_MMVQ_FQ=2 LLAMA_IDX_K_RAW=1` env.

**Tier 4 — e2e and mechanism (same binary, gate 0 vs gate 1, only after Tier
2 + Tier 3 pass).**

- Headline prefill `pp2048` at depths **0, 16384, 65536, and 131072 if budget
  and GTT headroom allow** (Nanbeige 3B + q8_0/q5_1 KV fits under the 27 G
  guard; the iter26 estimate was ~5.4 GiB KV at 128K — check sysfs GTT first;
  if 128K is not run, record the omission explicitly and do not extrapolate).
  Use same-binary order-reversed arms `off1,on1,on2,off2`:
  `bench/run.py b abs i27-pp-d${D}-r${R}-g${g} "$B/llama-bench" ${D} --pp 2048 --tg 0 --ctk q8_0 --ctv q5_1 --ub 512 --batch 2048 --dev ROCm0 --reps 5 --env GGML_CUDA_MMVQ_FQ=2 --env LLAMA_IDX_K_RAW=1 --env GGML_CUDA_MMQ_RDNA35_Q6K_FORCE=${g}`
  with g sequence `0,1,1,0` (add a third reversed round at d0/16K if near the
  bar or CI >1 %). Compute paired deltas `on/off - 1`, both directions and mean;
  report sclk and raw tags. Because the Q6_K share shrinks with depth, d0 and
  16K are the primary speed points; 64K/128K are non-regression points.
- Decode no-regression guard: `tg128` order-reversed `off1,on1,on2,off2` at
  the same depths (`--pp 0 --tg 128 --reps 5`, same KV/ub/batch gates),
  expected flat; paired mean >= -1 % at every depth, not both directions
  losing.
- Groot generic guard (because Q6_K dense dispatch also touches Groot's ~10 %
  Q6_K BLAS share): if the winning gate is intended for shared `suite.json`
  env (not solely a Nanbeige-specific experiment), run Groot `pp2048` at d0
  and 16K with BF16 KV (`-ctk bf16 -ctv bf16` per GrootChat), gate 0/1
  order-reversed same-binary; require no regression (>= -1 % both directions
  not losing; report paired deltas). If Groot regresses, do not ship the gate
  in a shared env; record the conflict for the verdict.
- Mechanism trace: both gates at 16K, `--no-bins` as the Phase-2 Nanbeige
  traces, same `--ctk q8_0 --ctv q5_1`, `--model "$NAN" --pp 2048 --tg 0
  -r 3`:
  `bench/run.py p i27-trace-16k-g${g} "$B/llama-bench" 16384 --model "$NAN" --pp 2048 --tg 0 -r 3 --ctk q8_0 --ctv q5_1 --dev ROCm0 --no-bins --env GGML_CUDA_MMVQ_FQ=2 --env LLAMA_IDX_K_RAW=1 --env GGML_CUDA_MMQ_RDNA35_Q6K_FORCE=$g`.
  Verify gate 0 launches baseline `dequantize_block_q6_K<__half>` +
  half/float convert + `Cijk`; gate 1 launches the existing
  `mul_mat_q<Q6_K,128,...>` + `quantize_mmq_q8_1` for the dense Q6_K MUL_MATs,
  with Q6_K dequant/convert/Cijk gone (or reduced to only non-Q6_K work),
  unchanged `flash_attn_ext_f16<128,128,32,2>`/KV dequant/Q8_0 MMQ call counts,
  no new kernels/scratch/trap/fallback, Q6_K MMQ metadata still 211 VGPR/0
  spills; trace time reduction consistent with Tier 2 and e2e share. If
  `--no-bins` total differs from the Phase-2 207.21 s baseline by >10 %
  unexplained, stop and refresh baseline before ruling. Report GTT base/peak/
  tail if allocation changes.

**Tier 5 — delivery only after accept.** Commit on `iter27-q6k-mmq-ub512`;
add `patches/hip-mmq-q6k-rdna35-force.patch` at series position 8 and a
`patches/manifest.tsv` row (`no-pr` + one-line reason unless owner approves an
upstream ref; credit/link prior art in docs, not commit messages); update
`STACK.md`, `HISTORY.md`, and after acceptance `BENCHMARKS.md`/README headline
tables (Nanbeige has no published rows yet; add baseline/candidate rows with
date/tag/base/flags) and `bench/suite.json` only if the suite ships this model
(code default stays 0/off). Remove Stage-0 perf/eval fixtures and iteration
wording; run `python3 bench/tools/check_docs.py` and `uvx ruff check/format
bench`. Never put upstream PR/issue numbers in commit messages; do not
comment/push upstream without owner approval (PR #34900 remains open). On
reject, delete the worktree/branch and retain raw runs.

## Accept criteria

Per `bench/docs/TUNING-ROLES.md` §“What counts as an accept” and `AGENTS.md`:

1. **Correctness (hard):** Q6_K targeted `MUL_MAT --test` at gate 0 and gate 1
   passes on the `n=512` eval fixture (and broader Q6_K suite if run) with
   identical pass counts; Q8_0 sibling and Q6_K `MUL_MAT_ID` tests pass and are
   dispatch-invariant; no trap/`NO_DEVICE_CODE`/fallback; ineligible
   shapes/MoE unchanged.
2. **Quality (hard; binary control floor, not re-batching):** same-binary
   gate-0 vs gate-0 null pair at control (mean KLD ~0, max <=~4.3e-5, top-p
   100 %, identical PPL); gate-1 vs gate-0 on **both** `-c512 --chunks4 --ub512`
   and `-c4096 --chunks1 --ub512` (KV fixed `q8_0/q5_1`, shipped gates fixed)
   must meet the **same-binary control floor**: mean KLD ~0.000000, max
   <= ~4.3e-5 (local max <=5e-5), top-p 100 %, identical PPL. Report full
   mean/median/99.9 %/max KLD, top-p and PPL for each shape. **Any drift above
   control is a hard numeric reject** — do not apply the 0.0114/2.5 %
   re-batching floor, do not retune or substitute a tolerance; the mechanism
   changes activation precision/compute path, not merely reduction order.
   Decode-shaped PPL guard (`--ctx 12288 --ub 1 --chunks 1`) must be identical;
   any drift rejects.
3. **Speed — Stage-0 decisive op:** both Q6_K shapes (gate/up
   `m=10752,n=512,k=3072` and down `m=3072,n=512,k=10752`) must be **>=1.08×
   faster** than gate 0 in both interleaved directions (or paired mean >=1.08×
   with CI <0.5× effect), with Q8_0 sibling gate0/gate1 control drift <=1 %.
   If either shape is <1.08× or loses: stop, no production patch, no KLD/e2e;
   record evidence and re-rank.
4. **Speed — e2e project bar (same-binary order-reversed `pp2048`, `-r 5`):**
   paired mean **>= +2.0 % at d0 and 16K** (both paired directions positive;
   third reversed round if near bar/CI >1 %); paired mean **>= -1.0 % at 64K
   and 128K** (not both directions losing; report exact gains), because Q6_K
   share shrinks with depth and the mechanism is shallow/mid-context only. If
   128K is not run, record it explicitly. `tg128` paired mean **>= -1.0 %** at
   0/16K/64K (and 128K if run), not both directions losing. Groot generic
   guard (if shared-env shipping) must be **>= -1.0 %** at d0/16K paired, not
   both directions losing. No below-bar exception pre-registered (not
   bit-exact, no capacity return, no removed-work-only waiver).
5. **Generic + gate contract:** `GGML_CUDA_MMQ_RDNA35_Q6K_FORCE` default off
   (`0`/unset), invalid value warns and stays off; only RDNA3.5, Q6_K, dense
   `n_experts == 0` eligible; MUL_MAT_ID/MoE and earlier `FORCE_CUBLAS`/
   smem/arch guards unchanged; no model/layer/shape constants; gate=0 off path
   exact baseline dispatch/codegen/symbol contract (zero device-object
   metadata/disassembly/symbol diffs, no new instantiations); gate=1 reuses
   existing compiled kernels only.
6. **Mechanism:** gate-1 trace shows the existing `mul_mat_q<Q6_K,128,...>` +
   `quantize_mmq_q8_1` replacing `dequantize_block_q6_K` + convert + `Cijk`
   for dense Q6_K, unchanged flash/KV/Q8_0 call counts, no new
   scratch/kernel/fallback/trap, trace time consistent with Tier 2/e2e; GTT
   reported and no regression.
7. **Delivery hygiene:** reviewer accepts diff/evidence before commit; Stage-0
   fixtures removed for production; `check_docs.py` and `uvx ruff` pass; no
   upstream PR/issue numbers in commit messages; on rejection worktree/branch
   deleted, raw runs retained.

## Risks and what would prove the plan wrong

- **Main falsifier — MMQ is slower at ub512:** the existing `ne11<=256` cutoff
  may already be right. Dequant+convert is only ~14.5 % of the d0 Q6_K path;
  `Cijk` hipBLAS may have higher effective throughput than the 16-WMMA Q6_K MMQ
  kernel, and `quantize_mmq_q8_1` adds work. If either Q6_K Stage-0 shape is
  <1.08× (or loses), the forced-MMQ hypothesis is falsified; stop at Tier 2.
  The ub256/128 e2e slowness is not a contradiction either way because it
  confounds ubatch size with kernel selection.
- **Numeric policy:** because F16 dequant+hipBLAS vs q8_1 MMQ changes activation
  precision/compute path, it is not an exact re-association; the binary control
  gate is intentionally strict and may reject a fast path with nonzero KLD.
  That is a pre-registered reject, not a reason to loosen the floor. If the
  observed KLD is above control (even inside 0.0114), take the numeric reject;
  a precision-trade policy would be a separate planner/owner decision, not an
  ad-hoc escape here.
- **Off-path/codegen leakage:** host-only `mmq.cu` should leave all device
  objects unchanged, but default-off runtime branches can perturb host/device
  codegen on this ISA. If gate=0 differs from baseline in target kernel
  metadata/disassembly/symbols or object set, stop/revise before measurement.
- **Selection mismatch:** if `ggml_cuda_mmq_get_J_best` does not select a
  compiled Q6_K J=128 config for n=512 on RDNA3.5 (or fallback path differs),
  the probe is measuring the wrong kernel; Tier 0 must verify compiled
  instances/J selection; trace Tier 4 must show the actual MMQ symbol.
- **No deep win:** even a real Stage-0 win is only ~+0.9 % at 64K and ~+0.5 % at
  128K at the pre-registered r=1.08, and does not raise context/memory ceiling;
  a sub-bar deep result is expected and is not a reason to fail the shallow/mid
  bars, but a deep regression (>1 % paired) is a reject.
- **Measurement noise/resources:** ±2–3 % thermal/clock drift and shared 65 W
  package; use order-reversed `-r 5`, sclk, Q8_0 drift control, no busy jobs;
  if control drift >1–2 % or clocks do not ramp, discard/rerun. `run.py p` and
  `k`/`ppl` do not record sclk in `summary.tsv` in this harness; sample sysfs
  separately. 128K e2e budget is long; check GTT and record omissions rather
  than substituting shapes.
- **Baseline/precondition mismatch:** if `$BENCH_SRC/llama-iter27` lacks the
  expected upstream commits or the baseline source differs from the threshold
  description, stop and return to planner; do not build on an unverified base.

## Next if it fails

Return raw evidence to the planner; do not improvise a threshold, config-row or
model-specific variant in the iteration branch. Discard the probe worktree/
branch and retain raw runs. Re-rank per `CHECKLIST.md`, `bench/HANDOFF.md` and
`bench/results/MODEL-ISA-AUDIT-2026-12-19.md`:

1. **Stage-0 <1.08× (forced-MMQ hypothesis falsified) or numeric/policy reject:**
   no production patch; record op table, static metadata, control drift, and any
   KLD/PPL evidence. Next candidates in HANDOFF order after iter27:
   - long-context floor diagnostics: decode traces for Nanbeige q8_0/q5_1
     (`nanbeige-q5-1-kv-decode`, currently low — likely promote) and Groot BF16
     decode conversion; native q5_1 template/no-whole-cache-conversion only if
     the trace shows real cost;
   - Inkling indexed-bias D128 attention spill — generic dispatch Stage-0
     (`inkling-attn-indexed-spill`; actual `<128,128,64,1,false,true>` 90
     spills/224 B/30.2 % d16k; compiled `<128,128,32,1>` 29 spills /
     `<128,128,16,1>` 4 spills);
   - Inkling NVFP4 MoE MMQ software-unpack prior-art/Stage-0
     (`inkling-nvfp4-moe`; 51.9 % d0/44.0 % d16k; exact MUL_MAT_ID shape; do
     not assume a large win);
   - Groot/Qwen/Gemma SWA D256 WMMA spill mechanism
     (`wmma-d256-spill-probe`; all compiled D256 variants spill);
   - ceiling matmul items: `q4-mulmat-ubatch` (Gemma Q4_0), Gemma SWA D256
     attention; then serving/ISA/upstream backlog.
2. **Stage-0 passes but KLD above the pre-registered binary control floor:**
   numeric reject per policy; no retune/substitute floor; do not ship; take the
   ranked candidates above and record the full KLD/PPL stats for a future policy
   discussion.
3. **Stage-0 passes and KLD passes but e2e fails +2 % at d0/16K:** reject/no-ship;
   park sub-bar result with a reopen condition (new trace/kernel evidence or a
   bundled win); do not silently ship; re-rank above.
4. **64K/128K regression beyond -1 %, decode/Groot regression, or gate
   leakage:** reject; restore exact baseline off path; no shape exceptions;
   return to planner.
5. **Precondition/host failure (missing ancestry, compiled Q6_K J128/MMQ
   absent, wrong TuneD, busy package, binary failure):** stop and report; fix
   baseline/host and rerun Tier 0 before any GPU matrix on an unverified base.
