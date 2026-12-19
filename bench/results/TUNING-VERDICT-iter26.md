# TUNING-VERDICT — iter26

**Verdict: revise** (plan mechanism is sound; the Stage-0 test-only fixture does not exercise the changed path on the target D128 GQA6 shape, and the static off-path comparison evidence has an unresolved discrepancy).

No GPU, no build, no source changes made by this review.

## Findings

### Major / blocking

1. **The new D128 GQA6 eval fixture is ineligible for the gate, so Tier 1 targeted GQA6 correctness is vacuous.**
   - `tests/test-backend-ops/attention.cpp:1619-1620` registers `hsk=128,hsv=128,nh=8,nr23=[6,1],kv=512,nb=8` for `f16/f16` and `q8_0/q8_0`.
   - For GQA6 on RDNA3.5, `get_ncols2` returns `ncols2=2` (`fattn.cu:667-673`), and the gate eligibility requires `Q->ne[1] > 32/ncols2` = `> 16` (`fattn.cu:550`). `nb=8` fails that check for arms 1/2 and arm 3, so every gate launches the baseline kernel; the fixture passes 2/2 under gates 0–3 without entering the gate.
   - The exact GQA6 kernels selected by arms 1/2 (`<128,128,16,2>` and `<128,128,8,2>`) and the GQA6 arm-3 tile branch are therefore **not correctness-compared before Tier 2**. `run.py op` without `--test` runs `test-backend-ops perf` (`bench/run.py:915`, `tests/test-backend-ops/main.cpp:506-511`), which only times; it does not compare outputs. `<128,128,8,2>` is reached in baseline tests by the SWA GQA6 small-nb cases, but `<128,128,16,2>` and GQA6 gate-on paths are not.
   - The full 4717/4717 suite does exercise gates 1/2/3 on other eligible D128 shapes (GQA4/GQA12 `nb=32/64/75` at `attention.cpp:1544,1555`), so the dispatch code is not unvalidated everywhere; the plan's explicit targeted-D128-GQA6 Tier 1 step (`TUNING-PLAN-iter26.md:362-370`) is what is insufficient.
   - **Required fix:** change/add an eligible GQA6 eval sibling, e.g. `kv=512, nb=32` (Q=32 > 16) for both `f16/f16` and `q8_0/q8_0` (unique in eval suite), and update the plan Tier 1 `--case` command/erratum accordingly. Rebuild `test-backend-ops` and rerun targeted gates 0–3 plus full `--test` before tester Stage-0. `HANDOFF.md:197` records the `nb=8` carryover from iter24/25; it is not sufficient for iter26's Q threshold.

2. **Static off-path evidence report overstates what the logs prove.**
   - `/tmp/opencode/iter26-exact-cmp.txt:1-6` reports `disasm_nonpath_diffs=len-diff` for all three MMA F16 template objects and `fattn.cu.o`, and `symbol_name_sets_equal=False` for every compared object plus `fattn.cu.o`.
   - Root causes visible in the comparator: `iter26-exact-cmp.py:33-37` says it ignores `__hip_cuid` but `names()` does not actually strip it (`iter26-objcmp/base.nm.txt:135` vs `probe.nm.txt:135` have different `__hip_cuid_*` names), and line 27 compares raw disassembly including the per-object path/address lines; `len-diff` is unexplained.
   - `/tmp/opencode/iter26-static.txt:1-40` does verify the intended kernels' metadata/counters equal (`meta_equal=True`, `disasm_counters_equal=True`) and all 66 device functions in `fattn.cu.o` equal, and the 172-object list is identical (`iter26-{base,probe}-objs.txt`), with source only changing `fattn.cu` host code. That strongly supports the off-path contract, but the “full disassembly equal / no symbol changes” claim is not established by `exact-cmp.py`.
   - **Required verification (no GPU):** fix the comparator to normalize output path/addresses and ignore `__hip_cuid`, compare all device functions in each MMA/tile object and `fattn.cu.o`, or record an explicit explanation of the `len-diff`; require zero executable-instruction differences for the target kernels and no added/removed device symbols.

### Minor / notes

3. **Fixture correctness details (otherwise conformant):** the new eval cases use constructor defaults `kv_view=true` and explicit `mask=true`, `sinks=false`, `max_bias=0`, `logit_softcap=0`, `prec=f32` (`attention.cpp:353-358`), matching the intended dense/view/mask coverage. The perf cases at `attention.cpp:2202-2203` are unique in `attention.cpp` for `kv=33280,nb=512`; the plan's `CASE_Q8` substring matches the printed `vars()` order (`attention.cpp:338-340`). Tester must still verify the printed literal row before running (per plan).

4. **No production code defect found in the dispatch logic:**
   - Env gate `GGML_CUDA_FA_RDNA35_D128_CFG` (`fattn.cu:489-496`) is cached, default 0, invalid values `0`, values 1–3 accepted; same `atoi` style as `GGML_CUDA_FA_TILE_DECODE` (`fattn.cu:1237-1243`).
   - Arms 1/2 are inserted only after the baseline 32-column/small-Q branch (`fattn.cu:603-623`), guarded by `if constexpr (32 % ncols2 == 0)` / `(16 % ncols2 == 0)`, and eligibility checks `DKQ == DV`, `DKQ <= 128`, RDNA3.5, dense/GQA, no bias, no `src[5]`, no sparse `op_params[4]`, `max_bias == 0`, `logit_softcap == 0`, and `Q->ne[1] > 32/ncols2` (`fattn.cu:501-554`). All target variants are already compiled (no new template objects in the 172-object list).
   - Arm 3 is inside the AMD WMMA branch where baseline returns `MMA_F16` (`fattn.cu:1266-1275`), with dense eligibility and `tile_supported` (`fattn.cu:557-571`) matching the actual tile head/type instantiations: quant tile only for 64/96/128 (`fattn-tile.cu:49-75,141-165`, `fattn-tile.cuh:1428-1444`), F16 fallback for 40/64/72/80/96/112/128. `n_kv_max == 0` ensures `tile_shall_use_sparse` is false, and `get_alloc_size` uses the same selector (`fattn.cu:1310-1323`).
   - `ggml_flash_attn_ext_has_bias` (`fattn.cu:520` via `ggml-impl.h:117-131`) correctly excludes indexed bias; duplicate GQA predicate (`fattn.cu:533-549`) matches baseline (`643-655`, `1027-1047`) except that excluding all bias is a stricter subset. Worth a synchronization comment/nit, not a bug.
   - Logs verified: build rc0 (`iter26-build.log:1291`), 4717/4717 and 3/3 backends on full `--test` gates 0/1/2/3 (`summary.tsv`, log tails), targeted fixture 2/2 gates 0–3, invalid env `abc`/`999` 2/2, ineligible targets 4/4 gates 0–3. The ineligible log contains only indexed-bias/kv_rows/softcap cases, consistent with intent.

5. **Floor contract / tester conditions (confirmed):** Plan `TUNING-PLAN-iter26.md:400-479,530-599` correctly applies the binary control floor only to gate-off-vs-gate-off and decode/non-re-associating guards, and the measured upstream full-vocab re-batching floor (mean KLD ≤ 0.0114, top-p ≥ 97.5 %, PPL relative ≤ 1.06 % with no systematic sign, full stats reported on `-c512 --chunks4 --ub512` and `-c4096 --chunks1 --ub512`, KV fixed `q8_0/q5_1`, same binary, shipped env `GGML_CUDA_MMVQ_FQ=2 LLAMA_IDX_K_RAW=1`) to the exact `ncols1/np` or tile VKQ re-association arms 1–3; approximate work reduction remains rejected. Tester must not use the strict binary floor to reject on-vs-off exact re-association, and must still run gate0-vs-gate0 null control at the strict floor and the decode guard at the strict floor. For arm 3, remember Tier 2 `q8_0/q8_0` measures the Q8_0 tile while production mixed `q8_0/q5_1` takes the F16 tile; record the F16 control and require e2e confirmation.

## Exact checks performed

- Read full `bench/results/TUNING-PLAN-iter26.md`, `bench/docs/TUNING-ROLES.md`, `bench/HANDOFF.md` relevant state.
- Read worktree diff `/tmp/opencode/iter26.diff` and full `ggml/src/ggml-cuda/fattn.cu` modified regions plus surrounding baseline dispatch (`get_ncols2`, `switch_ncols2`, `switch_ncols1`, `get_best_fattn_kernel`, `get_alloc_size`), `fattn-tile.cu`, `fattn-tile.cuh`, `fattn-common.cuh`, `common-arch.cuh`, `ggml.c`/`ggml-impl.h` flash-attn op/params/bias definitions, `test-backend-ops/attention.cpp` constructor/fixtures, `test-backend-ops/main.cpp` perf vs test modes, `bench/run.py` op mode.
- Verified worktree `fattn.cu:486-623,1266-1275` exactly matches diff; compared eligibility predicates against baseline; checked compile-time guard/instantiation lists in `fattn-mma-f16.cuh` and object lists (`iter26-base-objs.txt` vs `iter26-probe-objs.txt`, identical 172).
- Inspected raw logs under `/var/home/fine/llama-swap/bench/direct/results/runs/iter26-*`, `/tmp/opencode/iter26-build.log`, `/tmp/opencode/iter26-static.txt`, `/tmp/opencode/iter26-exact-cmp.txt`, comparator scripts, and objcmp `base/probe` nm/notes/dis outputs.
- Could not write the verdict file due to missing write tool; no worktree/source edits made.

## Required fixes/conditions before tester Stage-0

1. Change/add an **eligible** D128 GQA6 eval fixture (e.g. `nb=32`) for both `f16/f16` and `q8_0/q8_0`; update plan Tier 1 `--case` filter; rebuild `test-backend-ops`; rerun targeted gates 0–3 and full `FLASH_ATTN_EXT --test` (or confirm all four gates on the new binary). Do not ask tester to spend Stage-0 GPU time on the current `nb=8` targeted check as evidence of gate coverage.
2. Resolve/redo the static exact comparison with normalized disassembly/symbol sets so the off-path codegen claim is fully supported (no GPU needed).
3. Tester then follows the plan floor contract above and verifies the unique printed perf row before Tier 2 runs.
