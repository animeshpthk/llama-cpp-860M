# TUNING-PLAN — iter21

## Target

Exact Gemma-4 E4B attention optimization #2: **evaluate enabling the existing
RDNA WMMA (`flash_attn_ext_f16` / `BEST_FATTN_KERNEL_MMA_F16`) path for
`head_dim = 512` full-attention prefill**. Generic dispatch/tiling only; no
approximate work reduction (top-k, block-sparse, KV eviction, linear/low-rank,
SWA substitution, precision reduction) and no new kernel in this iteration.

Measured driver (`bench/results/GEMMA4-PREFILL-PROFILE-2026-12-16.md`,
`gemma-4-E4B-it-qat-UD-Q4_K_XL.gguf`, q8_0 KV, shipped gates, production
`-ub 512`, per 2048-token prefill):

| depth | pp2048 t/s | total ms | full `flash_attn_tile<512,512,8,4>` ms | share | SWA `flash_attn_ext_f16<256,256,16,4>` ms |
|---:|---:|---:|---:|---:|---:|
| 0 | 955.2 | 2122.3 | 127.5 | 11.7 % *(all flash)* | 124–127 |
| 16K | 575.7 | 3534.4 | 1489 | 42.1 % | ~127 |
| 32K | 419.1 | 4862.7 | 2822 | 58.0 % | ~127 |
| 64K | 273.8 | 7453.6 | 5417 | 72.7 % | ~127 |
| 128K | 162.2 | 12592.7 | 10547 | 83.8 % | ~127 |

Full-attention head 512/512, GQA 4 (`config.json`: 8 Q heads, 2 KV heads,
`global_head_dim=512`), 4 effective KV layers × 4 ubatches = 16 calls/2048
tokens, ~1.66 TF effective vs measured 4.3 TF FP16 practical peak. At 128K it
is the largest remaining deficit (10.5 s of the 12.6 s prefill); shallow d0 is
dominated by `mul_mat_q` Q4_0 (1575 ms/73.6 %). This iteration is already
narrowed to **one mechanism** (enable the existing WMMA path/config; no config
variants or new kernels) because prior art already tried the config arm on
RDNA4 and the open question is whether gfx1152/RDNA3.5 differs.

## Prior art (checked 2026-12-16, read source/diffs; no upstream comments/pushes)

- **Issue #30838 — "Perf: ROCm/RDNA4 (gfx1201) FlashAttention prefill with
  head size 512 (Gemma 4 global layers) is ~4x less efficient than head 256"**
  https://github.com/ggml-org/llama.cpp/issues/30838 — **directly tested the
  same existing RDNA 512/512 WMMA config**. On gfx1201, D=512 32Q/4KV q8_0:
  stock tile 86.5 ms @kv32768 / 276.6 ms @kv98304; fork removing `Q->ne[0] <=
  256` and using the existing RDNA config rows: **103.5 ms / 310.6 ms
  (+19.7 % / +12.3 % slower than tile)**. Comments on gfx1200: D=256 MMA 33.8
  ms vs D=256 forced tile 73.8 ms; D=512 tile 152.6 ms; a D=512 MMA candidate
  took 183–188 ms vs 152.9 ms tile (**+20.5 %**); a q8_0 loader edit improved
  MMA ~3 % but it was still **+17.1 %** slower. The candidate also failed
  correctness (30/38 seeded D=512 sweep; a 4:1 two-wide grouping workaround
  passed 38/38, cause unknown). **Verdict:** no adoptable D=512 implementation;
  prior art predicts the existing config is slower on RDNA4. gfx1152 differs
  (8 CU RDNA3.5, 256B WMMA path, UMA, measured 1.66 TF tile), so this
  iteration is a bounded validation arm, not an assumed win.
- **PR #34629 (open)** "HIP: use the mma FA kernel for masked attention without
  GQA on RDNA3 and RDNA4" https://github.com/ggml-org/llama.cpp/pull/34629 —
  extends MMA for `gqa_ratio == 1` head <=128/256 with 48/192-column thresholds;
  does not cover D=512/GQA4 and is not adopted.
- **PR #31234 (merged 2026-12-14)** tile kernel reads q4_0/q8_0 K/V directly
  https://github.com/ggml-org/llama.cpp/pull/31234 — already in base; this is
  the current `flash_attn_tile<512,512,8,4, Q8_0,Q8_0>` control path (direct
  in-tile dequant, no whole-cache f16 scratch). Its RDNA3/3.5 selection was not
  measured by the author; our profile is its gfx1152 prefill behavior.
- **PR #34072 (merged)** `vulkan: disable FA q_in_regs on discrete RDNA3 above
  head size 64` https://github.com/ggml-org/llama.cpp/pull/34072 — Vulkan, not
  HIP, but head sizes 256/512/576 gained 36–74 % by not keeping Q in registers;
  relevant to the existing HIP RDNA 512 config's `Q_in_reg=true` (register
  pressure risk). Not a port for this iteration.
- **Issues #33761 / #34167 / #30884** — AMD MMA `ncols2=1` faults/compile
  issues on some RDNA targets; long-context HIP FA garbage at D=256 tied to
  f16 VKQ accumulation (`FATTN_KQ_MAX_OFFSET`). These are the correctness and
  numeric risks for enabling D=512 WMMA.
- **`halo-box/strix-llama.cpp`** local `$BENCH_SRC/llama-strix`:
  `fattn.cu:801–813` explicitly limits AMD WMMA dispatch to `DKQ <=128 ||
  DKQ == 256` and comments that other head sizes hit `NO_DEVICE_CODE`; special
  RDNA3.5 D=256 prefill heuristic at `:809–813` (~30–45 % faster than tile with
  64 columns); README carry-list only claims "WMMA path for D=256 prefill at
  depth, Q8_0 KV tile kernel for decode"; custom `fa7` is fixed D=256/HQ24 and
  is prefill-only. **No D=512 WMMA implementation to port**; `_fq`-style
  dispatch heuristics are for matvec, unrelated.
- **Our merged/fork history:** `fattn-mma-f16.cuh:143–203` already carries
  RDNA 512/512 config rows (lines 192–195) but `fattn-mma-f16.cuh:1916–1921`
  emits `NO_DEVICE_CODE` for `AMD_WMMA_AVAILABLE && DKQ > 256`; upstream
  `fattn.cu:1145` excludes `Q->ne[0] > 256` from WMMA dispatch. No D=512
  enablement exists upstream/strix; no open PR solves it.

**Verdict:** no better prior implementation to adopt. This plan evaluates the
existing path and its existing config only; if it matches the RDNA4 prior-art
result (slower than tile), reject and go to the D=512 Q8_0 tile config target.

## Change

Fresh worktree `$BENCH_SRC/llama-iter21`
(`/var/home/fine/llama-swap/bench/direct/src/llama-iter21`), branch
`iter21-wmma-512` from `89504443d` (`iter16-a1b`). Do not modify
`$BENCH_SRC/llama-fork-dual` (`tools/kld-stream` at `fca76e14b`) or docs source.
Optionally cherry-pick tool-only `fca76e14b` (streaming perplexity log-softmax)
for the 4096-ctx KLD check; it does not touch production paths. Build with
`bench/build_igpu.sh` canonical dual-backend config. No patch file, manifest,
series or doc edit before acceptance.

Env gate (default **off**, same-binary A/B): **`GGML_CUDA_FA_WMMA_512`**
(`0`/unset = current dispatch; `1` = allow the head_dim 512 WMMA path). Read
once with the existing cached `getenv` pattern (`static const bool ... =
[](){...}();` in `fattn.cu`, next to `GGML_CUDA_FA_TILE_DECODE` at
`fattn.cu:1115–1118`).

### 1. Host dispatch — `ggml/src/ggml-cuda/fattn.cu:1144–1148`

Current AMD WMMA branch:

```cpp
if ((amd_wmma_available(cc) && gqa_opt_applies && Q->ne[0] <= 256) &&
    Q->ne[0] != 40 && Q->ne[0] != 72 &&
    Q->ne[1] * ncols2 > (Q->ne[0] <= 128 ? 8 : 16)) return BEST_FATTN_KERNEL_MMA_F16;
```

Keep the existing `<=256` condition untouched. Add a separate applied predicate
for the gated 512 arm:

- `amd_wmma_available(cc) && gqa_opt_applies`
- `Q->ne[0] == 512 && V->ne[0] == 512` (`get_best` already rejects mismatched V
  for the `K->ne[0] == 512` switch at `:972–979`)
- `gqa_ratio % 2 == 0` (avoid odd-GQA `ncols2` mapping; `get_ncols2` at
  `:521–574` returns 4/8 for even ratios; Gemma is 4)
- **prefill batch threshold** `Q->ne[1] * ncols2 > 64` (for GQA 4, `ncols2=4`
  ⇒ `Q->ne[1] >= 17` tokens; production `-ub 512` gives 2048). This keeps
  decode (`ne[1]=1`, product 4), small speculative verify batches and small
  prompts on the current path, following #28867's threshold lesson; it is
  independent of `-ub` and generic in shape. For odd `ne[1]` / partial tiles,
  existing kernel guards handle padding; test case coverage below.
- softcap is allowed by MMA for DKQ=512 (`fattn-mma-f16.cuh:1889`) but Gemma
  E4B has attention logit_softcap 0 (config confirms final softcap only);
  gate must not admit unsupported bias/kv_rows combinations — the function's
  earlier indexed-bias, kv_rows, mask-head and `gqa_opt_applies` checks at
  `:928–1040` remain above this branch and keep them excluded.

Return `BEST_FATTN_KERNEL_MMA_F16` only when gate is on and the predicate holds;
otherwise fall through unchanged to TILE (current direct q8_0 tile). No change
needed to `ggml_cuda_flash_attn_ext_get_alloc_size` (`fattn.cu:1173–1211`): it
calls the same `ggml_cuda_get_best_fattn_kernel`, so `BEST_FATTN_KERNEL_MMA_F16`
sets `need_f16_K = need_f16_V = true` (`:1195–1198`) automatically; gate-off
keeps `need_f16 = false` for TILE q8_0 (`:1189–1192`). Check `ggml-cuda.cu`
op support probe uses the same selector (no second gate path).

### 2. Device code guard — `ggml/src/ggml-cuda/fattn-mma-f16.cuh:1916–1921`

Current:

```cpp
#if defined(AMD_WMMA_AVAILABLE)
    if (ncols1*ncols2 < 16 || DKQ > 256) { NO_DEVICE_CODE; return; }
#endif
```

Without this change, dispatching head 512 traps (`NO_DEVICE_CODE` / `__trap()`;
strix comments `fattn.cu:802–803` confirm the trap). Change the guard to permit
the reachable D=512/512 configs only, keeping <=256 behavior and unreachable
shapes unchanged:

```cpp
#if defined(AMD_WMMA_AVAILABLE)
    if (ncols1*ncols2 < 16 ||
        (DKQ > 256 && !(DKQ == 512 && DV == 512 &&
                        (ncols1*ncols2 == 16 || ncols1*ncols2 == 32)))) {
        NO_DEVICE_CODE; return;
    }
#endif
```

Reachability: `ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1` (`:482–519`)
picks total columns 16 for small `Q->ne[1] <= 16/ncols2` and 32 otherwise for
`AMD && DKQ > 256` (`:512–515`); `switch_ncols2` (`:576–601`) gives `ncols2=4`
for GQA 4, `ncols2=8` for GQA 8, `ncols2=2` for GQA 2 (`get_ncols2` max 8 for
DKQ != 320/576/192, `:558`). Existing RDNA config rows at
`fattn-mma-f16.cuh:192–195` cover `(512,512,ncols=8,16,32,64)`; the reachable
16 and 32 are used. `mma_tile_sizes<512,ncols>` uses the existing RDNA3 branch
(`:1059–1142`; `T_C_KQ` f32, `T_C_VKQ` half2, `tile<16,8>`/`tile<16,16>`
supported by `mma.cuh:311–350,1375–1393,1556–1570`). Keep the device body
scoped to ncols 16/32 to avoid compiling dead 8/64 512 bodies and limit build
time/binary growth; compile cc are only gfx1152 here, but the guard is a
generic capability/head-size/config check, not a model check.

### 3. KV conversion / memory strategy (reuse, no new kernel)

MMA instances are F16/F16 only (`template-instances/fattn-mma-f16-instance-*`
all `f16-f16`); quantized q8_0 K/V cannot be read directly by WMMA. Reuse the
existing whole-cache conversion path:

- `ggml_cuda_flash_attn_ext_get_f16_extra_data` (`fattn-common.cuh:74–112`)
  appends `K_f16` and `V_f16` per-token-plane to the op's allocated extra
  data when `need_f16_K/V` and type != F16 (Gemma has separate K/V, so both).
  Per full-attention layer at 128K (`n_kv≈131072`, `n_kv_heads=2`, `D=512`):
  `2 × 131072 × 2 × 512 × 2 B = 512 MiB` scratch per FA node (4 nodes can be
  up to ~2 GiB if graph lifetimes overlap; measure GTT, do not assume reuse).
- `launch_fattn` (`fattn-common.cuh:841–916`) converts once per FA call:
  contiguous cache uses `ggml_get_to_fp16_cuda` → `dequantize_block_q8_0_f16`
  (non-contiguous/view falls to `to_fp16_nc_cuda`); no row-list/sparse path
  (kv_rows excluded). Traffic model per 2048-token prefill (16 calls): read
  q8_0 K/V `2176 B/token/layer` + write f16 `4096 B/token/layer` = `6272 B` ×
  `n_kv` × 16 calls: ~1.3 ms @d0, ~17 ms @16K, ~66 ms @64K, ~124 ms @128K at
  102 GB/s DRAM.
- **Fallback for quantized KV:** no direct q8_0 MMA loader in this iteration.
  Gate off or head/GQA/threshold ineligible → current TILE direct q8_0 path
  (control). K/V types unsupported by existing converter are already rejected
  by `ggml_cuda_fattn_kv_type_supported` (`fattn.cu:992–994`) / existing
  converter guards; no new fallback code. If conversion lacks a pointer/type the
  existing MMA <=256 path has the same limitation — correctness tests must
  cover q8_0 and F16, view and contiguous.

### 4. Tests — `tests/test-backend-ops.cpp`

Add to `make_test_cases_eval()` (near D=512 cases `:16572,16580,16583,16868`):
- Gemma E4B full-attn shape `test_flash_attn_ext(512, 512, 2, {4, 1}, 2048,
  512, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0,
  {0,1,2,3}, false, false)` and F16 sibling (`nh=2` = KV heads, `nr23[0]=4` ⇒
  8 Q / 2 KV, GQA 4). Add `kv_view=true` q8_0 sibling too (covers
  `to_fp16_nc_cuda` path; Gemma cache is contiguous but generic gate must be
  safe).
- D=512 GQA 8 `(512,512,4,{8,1},1024,256,...Q8_0)` and GQA 2
  `(512,512,2,{2,1},1024,256,...Q8_0)` (prior-art correctness failures were
  GQA 8; 4:1 must work).
- D=512 GQA 4 softcap `logit_softcap=30.0f` q8_0 case (kernel guard allows
  512; Gemma has 0 but generic path must not mis-handle).
- Batch/threshold sweep at D=512 GQA4 q8_0: `nb` 1, 4, 16, 17, 32, 64, 256,
  512 (decode/small-batch below threshold stays current; correctness both
  gate values; compare CPU reference per case). Add `-ub` shape coverage
  `nb=256/512/1024` (selection threshold is shape-based and ub-independent).
- ALiBi/max_bias (nonzero) and mask-head cases can use existing D=512 eval
  cases; verify they stay on existing path.

Add to `make_test_cases_perf()` (near `:17834–17839`):
- `test_flash_attn_ext(512, 512, 2, {4, 1}, 33280, 512, true, false, 0, 0,
  GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, {0,1,2,3}, false, false)`
  (contiguous q8_0, 130×256 KV cells matching the Gemma 32K prefill shape;
  33280 gives a unique regex-safe `--case "kv=33280,nb=512"` filter avoiding
  the existing 576/512 kv=32768 case). Optionally add F16 perf sibling at a
  distinct `kv` (e.g. `kv=16384`) if needed; q8_0 is production.

## Expected gain

Do **not** use the 128K op share alone as a gain estimate; arithmetic from the
measured profile with conversion included, where `r = tile_time / wmma+conv
kernel time` (kernel only, including conversion; conversion estimate `c` above):

| depth | T total ms | tile ms | conv c ms | e2e gain r=1.0 (parity) | r=1.25 | r=1.30 (strix D256 class lower) | r=1.50 | r=0.80 (prior-art RDNA4 ≈20% slower) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 2122.3 | 127.5 | 1.3 | −0.06 % | +1.15 % | +1.32 % | +1.94 % | −1.56 % |
| 16K | 3534.4 | 1489 | 17 | −0.48 % | +7.9 % | +9.3 % | +13.6 % | −11.0 % |
| 64K | 7453.6 | 5417 | 66 | −0.89 % | +13.6 % | +15.9 % | +23.4 % | −19.0 % |
| 128K | 12592.7 | 10547 | 124 | −0.99 % | +15.8 % | +18.3 % | +26.9 % | −22.0 % |

Formula: `gain = [tile*(1 - 1/r) - c] / T`. Key implications:
- At deep shapes the tile is 73–84 % of e2e, so **any** r > ~1.06 at 16K and
  r > ~1.04 at 128K clears +2 % e2e; prior-art r≈0.8–0.88 gives **−10 to
  −22 %** at deep.
- At d0 (11.7 % share) even r=1.5 gives only +1.9 % e2e; d0 is a no-regression
  guard, not the accept bar.
- The existing RDNA 512 config has `Q_in_reg=true` and large Q_B/VKQ_C tile
  arrays; prior-art #30838 is the central expectation (likely negative or
  parity). Expected outcome is genuinely uncertain/bimodal; the first op-level
  test below is decisive and should stop the expensive matrix if it loses.
- Conversion adds 512 MiB per node scratch and ~17/66/124 ms traffic at
  16K/64K/128K; it must stay included in kernel/op time and GTT reporting.

## Test matrix

Tester subagent only (one GPU owner), `bench/run.py` only, `systemd-run --user
--scope -p MemoryMax=27G -p MemorySwapMax=0` enforced; verify no busy
llama/rocprof process and `gpu-first` active; no build/CPU work during runs;
record sclk mean/max, paired order, and raw tags under
`$BENCH_ROOT/results/runs/`. All arms hold shipped gates fixed on:
`GGML_CUDA_MMVQ_FQ=2 GGML_CUDA_FA_SPARSE_QUANT_KV=1 LLAMA_IDX_K_RAW=1`, q8_0
KV, Gemma model override
`BENCH_MODEL=/var/home/fine/gitclones/llama.cpp/models/gemma-4-E4B-it-qat-UD-Q4_K_XL.gguf`
(`run.py k`/`ppl` has no `--model`; export env; `run.py p` also pass
`--model <gemma>`). Control arm `GGML_CUDA_FA_WMMA_512=0`; test arm `=1`, same
binary `$BENCH_SRC/llama-iter21/build/bin/`.

**Tier 1 — correctness and decisive op check (stop here if failed):**

1. Full correctness both gate values:
   ```bash
   IT=/var/home/fine/llama-swap/bench/direct/src/llama-iter21/build/bin
   GATES="--env GGML_CUDA_MMVQ_FQ=2 --env GGML_CUDA_FA_SPARSE_QUANT_KV=1 --env LLAMA_IDX_K_RAW=1"
   for g in 0 1; do
     bench/run.py op iter21-fa-test-$g "$IT/test-backend-ops" FLASH_ATTN_EXT --test --dev ROCm0 \
       $GATES --env GGML_CUDA_FA_WMMA_512=$g
   done
   ```
   Require full pass on both (base count recorded; e.g. base 4546+new cases),
   including new D=512 GQA 4/8/2, q8_0/F16, view, softcap, threshold and `-ub`
   cases. Focused `--case` runs on each new case if the full suite is too slow
   to isolate a failure.
2. Op perf (decisive mechanism gate), order off/on/on/off, same commands with
   tags `iter21-op-{off1,on1,on2,off2}`:
   ```bash
   bench/run.py op iter21-op-off1 "$IT/test-backend-ops" FLASH_ATTN_EXT --dev ROCm0 \
     $GATES --env GGML_CUDA_FA_WMMA_512=0 --case "kv=33280,nb=512"
   ```
   and gate `=1` for on1/on2/off2. Require the q8_0 D512 GQA4 case to show
   gate-on < gate-off (WMMA+conversion faster than direct Q8_0 tile); if
   `on >= off` (or WMMA faults/falls back), **stop**: reject/no-ship, no Tier 2
   e2e matrix (prior-art expectation is then confirmed).
3. **If op gate shows speedup**, proceed to KLD/PPL before speed claims:
   ```bash
   PP="$IT/llama-perplexity"
   GEM=/var/home/fine/gitclones/llama.cpp/models/gemma-4-E4B-it-qat-UD-Q4_K_XL.gguf
   export BENCH_MODEL="$GEM"
   BASE_ENV="--env-base GGML_CUDA_MMVQ_FQ=2 --env-base GGML_CUDA_FA_SPARSE_QUANT_KV=1 --env-base LLAMA_IDX_K_RAW=1 --env-base GGML_CUDA_FA_WMMA_512=0"
   TEST_ENV="--env-test GGML_CUDA_MMVQ_FQ=2 --env-test GGML_CUDA_FA_SPARSE_QUANT_KV=1 --env-test LLAMA_IDX_K_RAW=1 --env-test GGML_CUDA_FA_WMMA_512=1"
   # Primary Gemma prefill shapes (WMMA fires at each 512-token ubatch):
   bench/run.py k iter21-gemma-kld512 "$PP" "$PP" --dev ROCm0 --kv q8_0 \
     --ctx 512 --chunks 4 --batch 512 --ub 512 $BASE_ENV $TEST_ENV
   bench/run.py k iter21-gemma-kld1536 "$PP" "$PP" --dev ROCm0 --kv q8_0 \
     --ctx 1536 --chunks 1 --batch 512 --ub 512 $BASE_ENV $TEST_ENV
   # Long-KV accumulation check (8 batches; streaming tool fca76e14b recommended to avoid the ~4.1 GiB stock logits reserve; base logits ~2 GiB):
   bench/run.py k iter21-gemma-kld4096 "$PP" "$PP" --dev ROCm0 --kv q8_0 \
     --ctx 4096 --chunks 1 --batch 512 --ub 512 $BASE_ENV $TEST_ENV
   # Qwen4 untouched-head control (restore default BENCH_MODEL for this command):
   unset BENCH_MODEL
   bench/run.py k iter21-qwen-kld512 "$PP" "$PP" --dev ROCm0 --kv q8_0 \
     --ctx 512 --chunks 4 --batch 512 --ub 512 $BASE_ENV $TEST_ENV
   ```
   Gate floor: same-binary control mean KLD 0.000000, max ~4.3e-5 (metric
   floor; observed null max ~5e-5), top-p 100 % on every shape; record
   mean/median/99.9/max/top-p and `Mean PPL(Q)` / `PPL(base)` from logs. MMA
   VKQ accumulation is f16 grouping different from tile (tile also half2; KQ
   f32 on both) and conversion values match the q8_0->f16 converter
   (`fattn-common.cuh:424–427`), so expect possible small non-bit-exact KLD;
   **no numeric exception is pre-registered** — any mean/max/top-p beyond the
   same-binary control floor is a numeric reject (no retune, no substitute
   re-batch floor), and PPL must stay at the control-floor/no-systematic-drift
   level (iter20/GDN precedent records exact strings). If KLD fails, reject and
   stop speed matrix. (Decode PPL `ppl --ctx 12288 --ub 1` is not required
   because the dispatch threshold excludes `Q->ne[1]=1`; if owner requests,
   run with the streaming tool and expect identical.)

**Tier 2 — speed, decode guard, memory (only if Tier 1 passes):**

4. Prefill paired, same binary, order-reversed at **d0, 16384, 65536, 131072**
   (`--pp 2048 --tg 0 --reps 5`; use `--gtt-trace` on the four 128K runs):
   ```bash
   for d in 0 16384 65536 131072; do
     for arm in off1 on1 on2 off2; do
       g=0; [ "$arm" = on1 -o "$arm" = on2 ] && g=1
       bench/run.py b abs iter21-d${d}-$arm "$IT/llama-bench" $d \
         --pp 2048 --tg 0 --kv q8_0 --dev ROCm0 --reps 5 $GATES \
         --env GGML_CUDA_FA_WMMA_512=$g
     done
   done
   ```
   (For 128K add `--gtt-trace`; report base/peak/tail GTT from sysfs JSON away
   from teardown, spaced/verify baseline; expected extra scratch ~512 MiB per
   live full-attention node, up to ~2 GiB for 4 nodes if overlapping. Check
   within 27G and record headroom; no OOM/trap allowed. `--ub 512` is
   production; optional owner-requested `-ub` check at d0/16K for ub
   256/1024/2048 can be added with `--batch 4096` only if budget remains —
   selection threshold is ub-independent and correctness covers nb256..1024.)
5. Decode no-regression `tg128` at 0/16K/64K/128K, order-reversed, gate off/on
   (`--pp 0 --tg 128 --reps 5`, same tags `iter21-tg${d}-{off1,on1,on2,off2}`);
   expected flat (threshold excludes `Q->ne[1]=1`; e.g. 8K pair ~10 min max).
6. Traces proving mechanism and per-kernel time (`run.py p`, marker
   `softcap_f32`, Gemma `--model`, `--pp 2048 --tg 0 -r 3`, q8_0, gate off/on;
   add `--allow-deep-trace` for 64K/128K; optional d0):
   ```bash
   GEM=/var/home/fine/gitclones/llama.cpp/models/gemma-4-E4B-it-qat-UD-Q4_K_XL.gguf
   bench/run.py p iter21-prof-d16384-off "$IT/llama-bench" 16384 \
     --pp 2048 --tg 0 -r 3 --marker softcap_f32 --model "$GEM" --kv q8_0 --dev ROCm0 \
     $GATES --env GGML_CUDA_FA_WMMA_512=0
   bench/run.py p iter21-prof-d16384-on ... --env GGML_CUDA_FA_WMMA_512=1
   # repeat at 65536 and 131072 with --allow-deep-trace
   ```
   Expected gate-off: `flash_attn_tile<512,512,8,4, Q8_0,Q8_0>` 16 calls /
   2048 tokens at 127/1489/5417/10547 ms (d0/16K/64K/128K) and unchanged SWA
   `flash_attn_ext_f16<256,256,16,4>` ~125 ms, no conversion kernel. Gate-on:
   full tile disappears, `flash_attn_ext_f16<512,512,8,4>` (F16 operands) plus
   `dequantize_block_q8_0_f16` conversion kernels (~32 launches per 2048-token
   batch: 2 per FA call ×16 calls; conversion time should follow ~17/66/124 ms
   at 16K/64K/128K); SWA unchanged; total flash time should match Tile/r +
   conversion and scale linearly deep. Verify gate-off trace/kernel counts and
   timings match baseline (no codegen/scratch regression; if VGPR/occupancy
   changes visible, report).

## Accept criteria

Per `bench/docs/TUNING-ROLES.md` "What counts as an accept" and AGENTS:

1. **Quality (hard):** same-binary KLD at the control floor on all Gemma
   shapes (`-c512 --chunks4`, `-c1536 --chunks1`, `-c4096 --chunks1`, all
   `--batch512 --ub512`, q8_0) and Qwen control: mean 0.000000, max ~4.3e-5
   (≤~5e-5 null), top-p 100 %, PPL at control-floor/no systematic drift. No
   exception is pre-registered; failure = numeric reject (no ship).
2. **Correctness:** `test-backend-ops -o FLASH_ATTN_EXT --test` full pass both
   gate off and on, including new D=512 GQA4/8/2, q8_0/F16, view, softcap,
   threshold (nb 1..512) and `-ub` (256/512/1024) cases; no kernel fault,
   `NO_DEVICE_CODE` trap or new unsupported cases.
3. **Speed:** order-reversed paired `pp2048` mean **≥ +2 % e2e** at the primary
   deep shapes **16K and 128K** (and 64K if budget) with both paired order
   directions positive (add a third reversed round if near the bar/CI >1 %);
   `d0` no regression (paired mean ≥ −1 %); `tg128` no regression at
   0/16K/64K/128K (paired mean ≥ −1 %, not both directions losing). If op-level
   gate-on ≥ gate-off, or deep paired results are negative/parity, **reject**:
   no below-bar exception is available (this change is not bit-exact, adds
   conversion work and scratch; does not free capacity).
4. **Mechanism/generic:** trace shows the old tile replaced by
   `flash_attn_ext_f16<512,512,8,4>` + conversion on gate-on at 16K/64K/128K
   with kernel time consistent with measured pair; dispatch condition is
   generic device/head/GQA/batch predicate (no model/layer/shape constants
   beyond 512 config), gate default off, gate-off kernel names/counts/timings
   match base; memory GTT at 128K measured and within 27G (report scratch
   delta/headroom).
5. **Post-accept only after reviewer accepts evidence:** commit diff on the
   iteration branch; add `patches/` entry as series entry 10 with
   `patches/manifest.tsv` line (`no-pr` + one-line justification, or upstream
   ref if applicable; upstream PR/comment requires owner approval and PR #34900
   is open); add `GGML_CUDA_FA_WMMA_512=1` to `bench/suite.json` `ours-hip` env
   (code default 0); update `bench/docs/STACK.md`, `bench/docs/HISTORY.md`,
   `BENCHMARKS.md` and README tables with date/tag/base/flags; run
   `python3 bench/tools/check_docs.py`; never commit upstream PR/issue numbers
   in commit messages (AGENTS rule 10).

## Risks and falsifiers

- **Prior-art negative result (#30838):** existing RDNA config with
  `Q_in_reg=true` was 12–20 % slower than tile on RDNA4. Falsifier: op-level
  `iter21-op` gate-on >= gate-off, or deep e2e negative/parity (<+2 % at
  16K/128K despite tile share). Stop early; do not tune config or write a
  kernel in this iteration.
- **Device guard compile/runtime:** removing `DKQ > 256` may expose
  register spills, compiler abort/illegal instruction (cf. #33761/#34167) or a
  trap if dispatch reaches an unguarded shape. Falsifier: build rc ≠0, kernel
  fault, any correctness case failing. Limit to reachable ncols 16/32 and
  D=512/512; report raw compiler/trace VGPR/scratch if visible.
- **Prior-art D=512 correctness bug:** RDNA4 candidate failed seeded D=512
  cases (GQA 8; 4:1 needed workaround). Falsifier: any new D=512 eval case
  (especially GQA 8 and 4) mismatches CPU reference on either gate value.
- **Numeric gate:** MMA re-associates f16 VKQ accumulation vs tile; long-context
  f16 issues exist (#30884). Falsifier: KLD mean/max/top-p beyond same-binary
  control floor (mean != ~0, max >~5e-5, top-p <100 %) or PPL drift on 512/
  1536/4096 shapes; reject numerically, no retune.
- **Conversion/memory cost:** 512 MiB scratch per live FA node at 128K and
  ~124 ms conversion traffic per 2048 tokens; graph allocator may retain
  multiple nodes (~2 GiB). Falsifier: 128K OOM/27G failure, GTT headroom
  too small, or trace conversion time/overhead larger than estimate; if speed
  passes but GTT grows >~2 GiB, report explicitly for owner capacity review
  (no capacity win claimed).
- **Dispatch threshold / decode leak:** threshold `Q->ne[1]*ncols2>64` must
  exclude decode/verify; falsifier: gate-on trace shows WMMA for small batches,
  `tg128` paired regression >1 %, or decode correctness case differs. `-ub`
  note: condition is `Q->ne[1]`-based, not ub-specific; correctness covers
  nb=256/512/1024; production speed primary is `-ub512`; optional ub sweep only
  if needed.
- **Wrong shape/depth KLD:** `-c512 --chunks4` alone is shallow; include 1536
  and 4096 long-KV shapes so a numeric drift at depth is caught; if 4096 cannot
  fit (27G/27G reserve) use the streaming tool or report that limitation rather
  than extrapolating. Stock ctx1536 reserve is ~1.6 GiB and fits 27G without
  the tool; ctx4096 stock reserve is ~4.1 GiB (fits but streaming preferred).

## Next if it fails

Do not improvise a new mechanism in the iteration branch; return raw evidence
to planner and re-rank:

1. **Op/full-attn kernel slower or no gain (expected from #30838):** reject /
   no-ship; discard branch. Next target is the **RDNA Q8_0 tile config for
   `head_dim=512`** (CHECKLIST #2 bullet / owner labels it #3: direct q8_0 tile
   remains the control path; RDNA Q8_0 tile configs stop at 256 in
   `fattn-tile.cuh`, so 512 q8_0 falls back to the F16 config; tune/add
   `GGML_CUDA_FATTN_TILE_CONFIG_CASE(Q8_0,Q8_0,...)` for 512/512 GQA4 prefill,
   plus tests/KLD; prior art #31234 touched this table). Then the shallow
   Q4_0 `mul_mat_q` ubatch-sensitivity item currently numbered CHECKLIST #3.
2. **Build/trap/correctness failure with existing WMMA config:** reject this
   arm; record compiler/kernel diagnosis; do not tune config rows without a new
   plan. Same fallback: D=512 Q8_0 tile config (no conversion, direct q8_0).
3. **Numeric KLD/PPL failure despite speed:** reject numerically (no
   exception); fallback to direct-tile config work (bit-exact q8_0 loader
   change) and note MMA D512 remains blocked on numerical validation/reduction.
4. **16K/128K speed passes but GTT headroom fails or conversion cost
   dominates:** report capacity/cost data; owner decision required before
   considering split-VKQ or config changes (prior art #30838 asks for
   dedicated 512 configs); no homegrown kernel until a fresh plan.
