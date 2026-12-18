# TUNING-VERDICT — iter24 (Stage-0b test-only probe)

**Reviewer verdict: accept** for the Stage-0b test-only probe diff; **no production patch is accepted by this verdict**. Proceed to the tester **only with the corrected `--case` strings in §Matrix corrections** — the plan's Tier-0b commands as written match zero cases or are ambiguous due to regex/substring-string handling, which is a plan-text command bug, not a diff defect.

Reviewed worktree: `/var/home/fine/llama-swap/bench/direct/src/llama-iter24-probe` (branch `iter24-probe`, based on `98ab422e0`, uncommitted diff).
Context limitation: no shell/git-diff/write tool in this reviewer context; findings are from direct source inspection of the worktree, the plan, `AGENTS.md`, `bench/HANDOFF.md`, `bench/docs/TUNING-ROLES.md`, and `/tmp/opencode/iter24-probe-build.log`. No GPU run and no source edits.

## Findings (severity ordered)

### 1. Blocking matrix command (plan text, not diff) — perf `CASE_Q8`/`CASE_F16` match zero cases
`bench/results/TUNING-PLAN-iter24.md:352-363` (also comment `:191-192`)

- `test-backend-ops` applies `-p` as `std::regex_search` against `tc->vars()` (`tests/test-backend-ops/main.cpp:348-352`), **not** as a comma-separated key/value set. `test_flash_attn_ext::vars()` emits fields in order `hsk,hsv,nh,nr23,kv,nb,mask,sinks,max_bias,logit_softcap,prec,type_K,type_V,permute,kv_view,…` (`tests/test-backend-ops/attention.cpp:338-340`; formatting in `common.h:67-100`; printed form confirmed in `bench/results/TUNING-EVIDENCE-iter14.md:460`).
- Therefore the plan's `CASE_Q8="kv=33280,nb=512,type_K=q8_0,type_V=q8_0"` (and the F16 twin) requires `nb=512,type_K` to be contiguous; the actual vars string has `mask=1,sinks=0,max_bias=0.000000,logit_softcap=0.000000,prec=f32,` between them. The regex matches **0** perf cases; `main.cpp:786-789` prints `error: no test case matches the filters` and returns 1, so `run.py op` dies before measuring anything.
- Additionally, `run.py op` perf mode filters output rows with literal `args.case in ln` (`bench/run.py:888-891,919-925`). Any regex metacharacters such as `.*` or `\[` that pass test-backend-ops then fail `run.py`'s literal row match. Also `kv=33280,nb=512` alone now matches **both** new perf rows (`attention.cpp:2232-2233`), causing `run.py`'s `2 FLASH_ATTN_EXT cases matched` error (the earlier iter21 filter was unique because it had only one q8_0 perf case at that shape; `TUNING-PLAN-iter21.md:226-232`; see `TUNING-VERDICT-iter16.md:83-85`).

**Required fix:** use a unique contiguous literal substring of the printed vars line that includes both `kv=33280,nb=512` and the type fields. Use these in place of `CASE_Q8`/`CASE_F16`:
```bash
CASE_Q8="kv=33280,nb=512,mask=1,sinks=0,max_bias=0.000000,logit_softcap=0.000000,prec=f32,type_K=q8_0,type_V=q8_0"
CASE_F16="kv=33280,nb=512,mask=1,sinks=0,max_bias=0.000000,logit_softcap=0.000000,prec=f32,type_K=f16,type_V=f16"
```
(The `.` in `0.000000` are regex-safe wildcards matching the literal dots and the strings are literal substrings of the printed row.) No implementer revision is needed for this; keep the diff unchanged.

### 2. Blocking matrix command (plan text, not diff) — targeted `--test` filter matches zero eval cases
`bench/results/TUNING-PLAN-iter24.md:364-369`

- `run.py op --test` omits the `perf` subcommand and test-backend-ops `MODE_TEST` builds **only** `make_test_cases_eval()` (`bench/run.py:888`; `tests/test-backend-ops/main.cpp:333-343,388`). The `kv=33280,nb=512` cases live only in `add_perf_cases_attention` (`tests/test-backend-ops/attention.cpp:2231-2233`, function starts `:2141`), so `--test --case "kv=33280,nb=512"` filters out every eval case and exits 1 with `no test case matches the filters` (`main.cpp:786-789`). cfg1–3 would not be exercised at all.
- **Required fix:** run targeted correctness against the eval siblings with:
  ```bash
  for cfg in 1 2 3; do
    bench/run.py op s0-fa-test-cfg${cfg} "$PROBE/test-backend-ops" FLASH_ATTN_EXT \
      --test --dev ROCm0 --case "kv=512,nb=8" --env GGML_CUDA_FA_TILE_512_CFG=$cfg
  done
  ```
  (`kv=512,nb=8` matches the two new eval siblings at `attention.cpp:1702-1703` plus existing `hsk=128,kv=512,nb=8` at `:1929`; all small enough for CPU reference. The Stage-0b shape filter `--case "hsk=512,hsv=512,nh=2,nr23=\[4,1\]"` at plan `:226` also works as a regex in `--test` mode, but note `[`/`]` cannot be used in perf `--case` due Finding 1.) Optionally run cfg0 as control; the plan's loop only requires cfg1–3.

### 3. Process — no implementer targeted-correctness run log observed yet
- `/tmp/opencode/iter24-probe-build.log` shows the canonical dual build reached `[661/662]`, linked `test-backend-ops`, and packaged `dist/bin`, with the new HIP `fattn-tile-instance-q8_0-q8_0-dkq512-dv512.cu.o` compiled at step 249, `libggml-hip.so` linked at step 280, `test-backend-ops/attention.cpp.o` compiled at step 490, and `test-backend-ops` linked at step 586.
- No `run.py op --test` result for cfg1–3 was present under `/tmp/opencode` or `bench/results/runs` at review time. Make the corrected `--test` command (Finding 2) the **first** tester step (one process per cfg) before any op timing; if any cfg fails correctness, drop that variant per plan stop condition 3. Attach the log if the implementer ran it separately.

### 4. Low / informational — CFG template parameter changes all tile-kernel symbol names
`ggml/src/ggml-cuda/fattn-tile.cuh:838`

- Adding the defaulted `int CFG = 0` to `flash_attn_tile` changes the mangled template-id/kernel symbol name for every existing tile instantiation (including CFG=0) even though the config/launch/codegen semantics are unchanged. This is harmless for the Stage-0b test-only probe, but for Stage 1/mechanism traces that expect base kernel-name identity (plan Tier 3), keep this in mind or avoid carrying the extra defaulted parameter in the production patch.
- The CFG=0 kernel body goes through `ggml_cuda_fattn_tile_get_config_cfg<0>` (`if constexpr (CFG != 0)` false → same `get_config`), and host `launch_fattn_tile_switch_ncols1` falls through to the exact baseline launch when cfg is 0/unset/invalid. Optionally verify CFG=0 VGPR/scratch/ISA against the baseline per the `HANDOFF.md` default-off-codegen trap.

### 5. Informational — env is cached once per process
`ggml/src/ggml-cuda/fattn-tile.cuh:1320-1323`

- `static const int cfg = []() { getenv(...); atoi(...); }();` is initialized on the first call to the matching template instantiation. This is correct for the test matrix because `run.py` sets the environment per process; in-process env mutation (e.g. changing cfg inside one `test-backend-ops` run) is intentionally unsupported.

## Matrix corrections (tester command block)

The corrected Tier-0b sequence is:

```bash
PROBE=$BENCH_SRC/llama-iter24-probe/build/bin
CASE_Q8="kv=33280,nb=512,mask=1,sinks=0,max_bias=0.000000,logit_softcap=0.000000,prec=f32,type_K=q8_0,type_V=q8_0"
CASE_F16="kv=33280,nb=512,mask=1,sinks=0,max_bias=0.000000,logit_softcap=0.000000,prec=f32,type_K=f16,type_V=f16"

for cfg in 0 1 2 3 3 2 1 0; do
  bench/run.py op s0-op-hip-q8-cfg${cfg} "$PROBE/test-backend-ops" FLASH_ATTN_EXT \
    --dev ROCm0 --case "$CASE_Q8" --env GGML_CUDA_FA_TILE_512_CFG=$cfg
done
bench/run.py op s0-op-hip-f16 "$PROBE/test-backend-ops" FLASH_ATTN_EXT \
  --dev ROCm0 --case "$CASE_F16"
bench/run.py op s0-op-vk-q8 "$PROBE/test-backend-ops" FLASH_ATTN_EXT \
  --dev Vulkan0 --case "$CASE_Q8"
bench/run.py op s0-op-vk-f16 "$PROBE/test-backend-ops" FLASH_ATTN_EXT \
  --dev Vulkan0 --case "$CASE_F16"

for cfg in 1 2 3; do
  bench/run.py op s0-fa-test-cfg${cfg} "$PROBE/test-backend-ops" FLASH_ATTN_EXT \
    --test --dev ROCm0 --case "kv=512,nb=8" --env GGML_CUDA_FA_TILE_512_CFG=$cfg
done
```

Run the three `--test` arms before the perf loop; keep one GPU owner, `gpu-first`/`performance`, no concurrent build/CPU job, and the `run.py` guards intact.

## Conformance verified (no action)

- **Gate/config key only:** `ggml_cuda_fattn_tile_is_q8_512_ncols32` (`fattn-tile.cuh:403-407`) is restricted to `type_K==Q8_0 && type_V==Q8_0 && DKQ==512 && DV==512 && ncols==32`. No model/layer/expert/shape constants; no production env `GGML_CUDA_FA_TILE_Q8_512`; no RDNA config row added; `GGML_CUDA_FA_TILE_512_CFG` appears only at `fattn-tile.cuh:1321`; probe worktree diff is test-only/uncommitted, no `patches/`/`manifest.tsv` entry.
- **Variants match plan:** `cfg1=(256,2,64,64)`, `cfg2=(256,2,64,32)`, `cfg3=(256,3,64,32)` (`fattn-tile.cuh:414-416,427-429`), matching plan `:200-208`; `cfg0`/unset/invalid falls through to the unchanged RDNA F16-fallback row `(256,2,128,64)` (`fattn-tile.cuh:317`), 58 KiB LDS. Derived LDS 45/41/41 KiB matches plan.
- **Config fully threaded through:** kernel `nwarps`/`nbatch_fa`/`nbatch_K` and `__launch_bounds__` all use `_cfg<CFG>` (`fattn-tile.cuh:839,932,936-938`); host `launch_fattn_tile_q8_512_cfg` uses `_cfg_host<CFG>` for `nwarps`/`nbatch_fa` and passes the `flash_attn_tile<…,CFG>` function pointer to the same `launch_fattn<DV,ncols1,ncols2,…>` signature as baseline (`:1247-1260`, baseline path `:1339-1344`). No missing `nbatch_K` host use. Config getters are consistent between host/device (same `is_q8_512_ncols32`/pack).
- **Gate placement/off path:** `if constexpr` block is inside the `cols_per_block=32` branch of `launch_fattn_tile_switch_ncols1` (`fattn-tile.cuh:1310-1338`), matching the `DKQ=512, DV=512, ncols2=4, Q8_0/Q8_0, !bias_indexed, !use_kv_rows, !use_logit_softcap` condition plus runtime `GGML_CUDA_CC_IS_RDNA(cc)`. CFG 1–3 are only referenced from this block; `launch_fattn_tile_q8_512_cfg` is under `#ifdef GGML_USE_HIP` (`:1246`), so CUDA builds are untouched.
- **Static local env cache:** `static const int cfg` initialized once per matching instantiation (`:1320-1323`); value 0/unset/invalid bypasses all branches and executes the original launch lines. `getenv`/`atoi` include present (`<cstdlib>` at `:9`), matching existing repo style.
- **Compile validity verified:** all derived `static_assert`s pass for cfg1–3 (`nbatch_K` 64/32 divisible by `QK8_0=32`, `nbatch_K/2 % cpy_ne == 0`, `nbatch_fa=64 % 32 == 0`, `nbatch_V=8/4`, `nbatch_V % np == 0`, `DV % nbatch_K == 0`, `static_assert(config != 0)`). Build log confirms the HIP q8_0/dkq512/dv512 instance TU compiled (`step 249` in `/tmp/opencode/iter24-probe-build.log`), `libggml-hip.so` linked (`step 280`), and `test-backend-ops` compiled/linked (`steps 490/586`) without errors from the new code; the flash-attn type combos include `q8_0-q8_0` (log line 38). The only warnings in the log are pre-existing mtmd/server/framework warnings.
- **No register/LDS aliasing issues found by hand:** cfg2/3 `KV_tmp` allocation `64*(16+4)=1280` half2 ≥ V-load usage `nbatch_V*DV/2 = 4*256=1024`; cfg1 `64*(32+4)=2304` ≥ `8*256=2048`; cfg0 baseline unchanged. `KQ` shared size `32*64` half fits `ncols*nbatch_fa`. `Q_tmp` unchanged 32 KiB.
- **Test cases match plan and are unique/grouped:**
  - Eval siblings: `attention.cpp:1702-1703` `(512,512,2,{4,1},512,8,true,false,0,0,GGML_PREC_F32,q8_0/f16,{0,1,2,3},true)` in `add_eval_cases_attention` (`:1250`).
  - Perf cases: `attention.cpp:2232-2233` `(512,512,2,{4,1},33280,512,true,false,0,0,GGML_PREC_F32,q8_0/f16,{0,1,2,3},true)` in `add_perf_cases_attention` (`:2141`).
  - Both are registered `TEST_GROUP_ATTENTION` via `main.cpp:246,258`; no group violation. No duplicate vars: existing `512,512,2,{4,1},512,3` (`:1700`), `512,512,4,{4,1}` (`:2066`), and existing `hsk=128,kv=512,nb=8` (`:1929`) differ; `33280` appears only in the two new perf lines.
  - All args match plan `:189` / Stage-0b perf/eval shape (`mask=true`, `sinks=false`, `max_bias=0`, `logit_softcap=0`, `prec=f32`, identity permute, `kv_view=true`, `n_kv_max=0`).

## Dispatch/shape verification (does it reach the target template?)

- `FATTN_KQ_STRIDE = 256` (`fattn-common.cuh:14`); both `kv=33280` (130×256) and `kv=512` (2×256) satisfy the strides; mask `ne[2] = 1` (default `mask_heads=1` in `attention.cpp:356,410`), `max_bias=0`, `logit_softcap=0`.
- D=512 q8_0 reaches TILE via fallback as the plan says: `get_best_fattn_kernel` accepts `case 512` with `gqa_opt_applies` (`fattn.cu:979-986`), `AMD MFMA` is CDNA-only (`common-arch.cuh:84-90`), WMMA branches require `Q->ne[0] <= 256` (`fattn.cu:1166,1173`), vector requires `Q->ne[0] <= 256` (`:1070`); returns `tile_kernel` = TILE (`:1107-1108,1191`). `tile_shall_use_quant` returns false for D=512 because it only returns true for `64/128/256` (`fattn-tile.cu:133-135`), so TILE is reached by the fallback.
- TILE dispatch: `Q8_0/Q8_0` compiled (`GGML_CUDA_FA_Q8_0_Q8_0`), `D % 32 == 0`, sparse false (`n_kv_max=0` → `fattn.cu:377` returns false) → `ggml_cuda_flash_attn_ext_tile` Q8_0 branch (`fattn-tile.cu:141-153`) → `case 512` (`:65-68`) → `tile_case<512,512,Q8_0,Q8_0>` → `logit_softcap==0` `switch_ncols2<512,512,false,…>` (`fattn-tile.cuh:1502-1504`). `use_gqa_opt` is true (`mask->ne[2]==1`, `max_bias==0`, non-NVIDIA `gqa_limit=INT_MAX`, `K->ne[1] % 256 == 0`, `cuh:1415`); `gqa_ratio=4` → `gqa_ratio % 4 == 0` → `switch_ncols1<512,512,4,…>` (`cuh:1477-1479`).
- In `switch_ncols1`, `max_cols=64` for non-indexed bias (`cuh:1294`); `Q->ne[1] > 16/4=4` is true for both perf `nb=512` and eval `nb=8`; `cols_per_block=32`, so the cfg block (`:1316-1338`) runs and launches `flash_attn_tile<512,512,8,4,false,false,Q8_0,Q8_0,false,false,CFG>` (`ncols1=8,ncols2=4,ncols=32`) with `nwarps=8`, `nbatch_fa=64` for cfg1–3, and the untouched F16-fallback row `(256,2,128,64)` for cfg0. RDNA3 macro includes RDNA3.5 (`common.cuh:76-87`), so the runtime RDNA guard matches gfx1152.
- F16 sibling works as reference: same TILE fallback; tile F16/F16 branch (`fattn-tile.cu:156-160`) → `switch_head_size` case 512 (`:65-68`) → `switch_ncols1<512,512,4,false,F16,F16,…>` → cfg condition false at compile time → RDNA F16 row `(256,2,128,64)` (`cuh:317`) with no host conversion (K/V already F16). Its layout/stride path is independent of the q8_0 gate and is a valid numeric/reference control; the Q8_0/F16 perf pair exercises the direct-dequant vs F16 tile cost comparison the plan asks for.

## Accept criteria / measurement contract

- Stage 0b is a test-only probe; the plan correctly reserves KLD/PPL and paired e2e for Stage 1/Tier 2–3. The later Tier-2 KLD shapes (`-c512 --chunks4`, `-c1536 --chunks1`, `-c4096 --chunks1` at `--ub 512`, q8_0 KV, same-binary control) do exercise this same D=512 q8_0 ncols=32 tile path and hold KV quant/config fixed; the Stage-1 speed bar is the project's ≥2 % e2e at deep shapes with d0/tg128 no-regression guards and KLD at the control floor, with no numeric exception pre-registered (`TUNING-PLAN-iter24.md:466-505`).
- The pre-registered Stage-0b stop gate (≥1.08× decisive op in both interleaved directions, targeted correctness pass; otherwise stop/no production patch) is consistent with the probe's purpose and `TUNING-ROLES.md` §What counts as an accept. Interleaved arm order, same binary, one GPU owner, Vulkan calibration-only, and 27G/gpu-first constraints are all present.

**Return summary:** verdict **accept** for the Stage-0b test-only probe (no production patch), conditional on the tester using the corrected `--case` strings above (perf `CASE_Q8`/`CASE_F16` need contiguous unique vars substrings; targeted `--test` must filter eval cases with `kv=512,nb=8`, not `kv=33280,nb=512`). Verdict file target path: `/var/home/fine/gitclones/llama-cpp-860M/bench/results/TUNING-VERDICT-iter24.md`.
