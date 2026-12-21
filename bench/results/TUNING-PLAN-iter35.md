# TUNING-PLAN — iter35

**Checklist item:** `iter14-gemma-recovery-plan` (high/ongoing).
**Worktree / branch / base:** `/var/home/fine/llama-swap/bench/direct/src/llama-iter35`, branch
`iter35-gemma-recovery`, base `d830ee1d3` (upstream `075e6c75d9` + 6 patches; build/baseline
unchanged). Plan only: no code, no build, no GPU in this role.

**Stage 0 status:** **PASSED 2026-12-20** — see `/tmp/opencode/iter35/stage0/stage0-facts.md`.
Facts recorded there: worktree clean at `d830ee1d37c6e1c64e6a813772e1677fbb951804`; merge-base
ancestry verified for `9eb67f8fe` (#32741), `9b2d8001a` (#33682), `d0be57c5e` (#33978),
`fe1563f36` (#31234), `0dd4d2268` (#34421), `51071835c` (#34371) and upstream base
`075e6c75d9`; no patch-8 / `GGML_CUDA_FA_SPARSE_QUANT_KV` remnants; all 8 q8_0 tile template
instances default `use_sparse=false`; `may_use_sparse` is F16-only (`fattn-tile.cuh:437-443`);
HIP `can_use_quant` denies quant when sparse applies (`fattn-tile.cu:91-92`); dense q8_0
loader exists with `use_sparse=false` only (`fattn-common.cuh:496-510`). Old iter22 binaries,
libraries and object files are **gone** (only source worktrees remain); old Stage-3 artifact
comparison is unavailable. Baseline `build-igpu/bin/libggml-hip.so.1.3.0` was restored after
a Stage-0 in-place objcopy incident from a byte-identical copy (sha
`1db9ef3d3268b67b4f12b67a5b37e246252aabbe11e1d0f3503d282f983a5aeb`), mtime restored; all
future object inspection must use scratch copies (never in-place objcopy).

**Stage 1 status:** **STOPPED/COMPLETE at 5/8 runs (2026-12-20) by the old >1 % spread stop
rule** — baseline d830ee1d3 Gemma E4B q8_0 `tg128 -r 5` at 64K: r1 20.51±0.17 (sclk
2942/3000), r2 20.63±0.25 (2942), r2b 20.90±0.10 (2946), r1b 21.40±0.11 (2938) over
19:26→19:39 = **+4.3 % monotonic drift**; 128K r1 16.65±0.12 (2974/3000, 19:40→19:48); raw
dirs `$BENCH_ROOT/results/runs/iter35-cal-gemma-q8-d64k-{r1,r2,r2b,r1b}` and
`iter35-cal-gemma-q8-d128k-r1`, logs `/tmp/opencode/iter35-logs/iter35-cal-*.log`; pre/post
checks clean, binary/lib SHA unchanged. No upstream control claim is made; old iter22 128K
~17.1–17.2 t/s is a different session/base and **not** a control. Per owner direction
2026-12-20, sub-0.5 % per-patch wall-clock proof is **not** required on this shared 65 W APU
(see Path-2 amendment below); deterministic work removal is primary; the remaining Stage-1
runs are not required.

## Target

Restore iter14 A1 — read **q8_0 K/V directly inside the sparse attention tile on RDNA3.5
decode** (`qwen4exp` / Qwen4-35B-A3B IQ4_XS, 10 QSA layers, 16 Q / 2 KV heads, head 256,
GQA 8, q8_0/q8_0 KV, sparse `n_kv_max` row list), removing the per-token q8_0→f16 row
conversions — **on the current 6-patch baseline**, without the iter22 Gemma HIP q8_0
decode regression.

On the current baseline a Qwen4 q8_0 decode converts the listed KV rows to f16 (20
`dequantize_block_q8_0_f16` calls/token, 10 QSA layers × K/V) and then runs the F16 sparse
tile. (`GET_ROWS_RAW` already removes the indexer's separate pooled K gather; do not
double-count that as this target.)

**Largest remaining deficit / why this target.** Current cumulative decode is
~22.25–22.58 t/s (~44.3–44.9 ms/token) at 16K and ~21.36 t/s (~46.8 ms/token) at 64K
(`PMU-DRAM-PROFILE-2026-12-20.md`, `PROFILING-GAPS-2026-12-20.md`; d830ee1d3 build). The
old iter14 trace measured the removed conversion at 1.086 ms/token and the added in-tile
dequantisation at 0.404 ms/token: **net 0.68 ms/token = ~1.5 % at 16K** (~1.45 % at 64K),
depth-flat because only listed rows are converted. Qwen sparse bytes are flat to 64K
(2.690→2.875 GB/token, +1.2 % 16K→64K) and the pure-read roof is 101.4 GB/s net; this is
exact work removal on the current decode stack, not a bandwidth-hint experiment. The
sibling attention path's depth share is why Gemma KV+attention is 32 %→45.6 % of read bytes
at 64K→128K (3.211→4.024 GB/token, 16.17±0.15 t/s at 128K); that makes the Gemma 64K/128K
dense q8_0 guard mandatory.

**The open risk to close before production:** iter22 rejected patch 8
(`hip-fa-sparse-quant-kv`) for a Gemma HIP q8_0 dense decode regression (−3.96 % @64K,
−9.07 % @128K). Stage 1 (revert) restored parity; Stage 2 restored the dense loader source
but still lost 6.45 % because enabling q8_0 `may_use_sparse` instantiated sparse q8 kernels
in the dense head-size TUs; H1 restored `may_use_sparse` to F16-only and recovered 64K
(22.48 vs upstream 22.54). Stage 3 moved sparse q8 kernels into a separate top-level TU:
64K gate0/gate1 matched upstream (22.54 vs 22.52/22.40 vs 22.54/22.55), `FLASH_ATTN_EXT`
4560/4560 both gates, Qwen4 16K gate1-vs-gate0 +2.95 % (mean), but Gemma 128K q8_0 pairs
still showed candidate slower than upstream (pair 1 mean B +2.75 %; recheck mean B +1.52 %,
one order +2.40 %). In old Stage 3 the new file `fattn-tile-sparse-quant.cu` sorted before
`fattn-tile.cu` in `file(GLOB "../ggml-cuda/*.cu")`, inserting mid-list (stage0-facts.md
lines 65–72), so link/fatbin order was not preserved. The residual's cause (codegen/link
layout, gate dispatch, or drift/noise) was never separated; old Stage-3 binaries are gone.
This plan diagnoses/controls it before any production GPU matrix, isolates loader and
kernel instantiation, and proves dense q8_0 Gemma device code/layout unchanged.

## Prior art

Checked 2026-12-20 against upstream PRs/issues (GitHub API/web), strix-llama.cpp and the
source base; Stage 0 additionally verified local merge-base ancestry for the merged commits
listed below. Implementer repeats any needed log checks before editing.

| source | mechanism | measured | disposition here |
|---|---|---|---|
| **PR #32741**, merged `9eb67f8fe` (2026-12-18), https://github.com/ggml-org/llama.cpp/pull/32741 | optimised sparse mask compaction + RDNA2/3/4 sparse tile FA; `may_use_sparse` is F16-only | in base; Qwen prefill 64K 152→245 t/s (+61 %), 4K KLD max 4e-6, d0 unchanged (`UPSTREAMED.md`) | **adopt/keep**; do not modify its mask heuristic or F16 sparse path; extend only the q8 sparse tile branch |
| **PR #33682**, merged `9b2d8001a` (2026-12-07), https://github.com/ggml-org/llama.cpp/pull/33682 | sparse q8_0 decode for MMA via row-list converter (`to_fp16_rows`), not tile | RTX 5090 Qwen4 q8_0 tg128 d16K 124.82→142.41, d64K 92.26→135.64, d128K 67.91→121.93 t/s (+14/+47/+80 %); q4_0 unchanged | in base (non-HIP path); confirms f16 row conversion cost; our RDNA3.5 target is the tile, which still converts rows; do not duplicate its MMA route |
| **PR #31234**, merged `fe1563f36` (dense tile q8_0/q4_0 loader, present in base `fattn-common.cuh:395`) | reads q8_0/q4_0 blocks directly in dense tile loader, dequant in load loop | author reports qwen q8 tile 71.49→82.10 t/s @64K on gfx1201; tile capped at 64 Q cols | **adopt idea**; add a separate sparse-only q8_0 loader specialisation, leave dense loader untouched |
| **PR #30792** (open draft, Woody-Hu), https://github.com/ggml-org/llama.cpp/pull/30792 | native q8_0 KV (and f16 K/q8_0 V) in tile on RDNA3/3.5, no f16 scratch | gfx1151 MiniCPM-V Qwen35moe q8_0 tg: d16K 50.05→59.56 (+19 %), d63K 31.19→50.51 (+62 %); baseline is vec, not sparse tile | not adopted as-is (dense/vec-focused, older base); confirms native q8 tile mechanism; cite only |
| **PR #33978**, merged `d0be57c5e` (Metal), https://github.com/ggml-org/llama.cpp/pull/33978 | skip F16 KV scratch allocation on sparse path | saves ~2048 MiB at 1M ctx on Metal; kernel unchanged | mechanism is allocation gating only; mirror allocation skip when gate+eligible, but claim **no capacity saving** |
| **PR #34075** open (nvmmonkey), https://github.com/ggml-org/llama.cpp/pull/34075 | q4_0 sparse decode row converter (follows #33682) | q4_0 tg128 d128K 50.72→96.07 on RTX 3090; still converts rows to f16 | not adopted: q4_0 row conversion, not direct tile read; out of scope |
| **PR #31802** open draft, https://github.com/ggml-org/llama.cpp/pull/31802 | fused q8_0/q4_0/f8_e4m3 dequant inside MMA flash-attention kernels | Gemma-4-26B q8 +61 % @64K on Ada; changes MMA not tile | not adopted: different kernel/shape path; note overlap, do not port |
| **Issue #33776** open, https://github.com/ggml-org/llama.cpp/issues/33776 | request for CUDA sparse flash attention for quantized K/V (qwen4exp QSA, q4_0/q8_0) | no implementation, 0 merged; notes q4_0 goes to vec | no upstream fix to adopt; this plan is the q8_0 tile subset; q4_0 remains separate |
| `halo-box/strix-llama.cpp` PR #276 (open, risk:high), https://github.com/halo-box/strix-llama.cpp/pull/276 ; commit `4915ae075` keeps HIP FA signatures; no direct sparse q8_0 tile loader found | new SPARSE_ATTN/PLAN ops with quantized KV; HIP q8_0 prefill 1.02–2.77×, decode 0.99–1.13× (Strix Halo, unpaired) | open rewrite, not in base, model/graph-level; too broad/risky for this iteration; cite long-term sibling, do not port |
| **PR #33992** open + merged #29510 `kv_rows` | HIP kv_rows MMA on RDNA3/4; unrelated to sparse-quant tile | — | not relevant; base already carries `use_kv_rows` template plumbing |
| merged history | Stage 0 ancestry verified #32741/#33682/#33978/#31234/#34421/#34371 in `d830ee1d3`; patch 8 rejected (`TUNING-VERDICT-iter22-final.md`) | see iter22 evidence | no better implementation exists for direct sparse q8 tile on gfx1152; homegrown extension justified by #33682's continued row conversion |

## Staged plan

No GPU work until reviewer accepts this plan. One GPU owner (`tester`), `gpu-first`,
`MemoryMax=27G`, `BENCH_ALLOW_BUSY` never set, no build/CPU-heavy work beside measurements.

### Stage 0 — PASSED (2026-12-20; host-only; `stage0-facts.md`)

Recorded facts (no further action needed; commands below were already run and are listed
for audit only):

- Worktree `llama-iter35` clean at `d830ee1d3` (9 commits on upstream `075e6c75d9`: 6
  patches + 2 test commits + CI); no patch-8 source/gate remnants; `patches/series` is
  tracked on bench-repo `main` at `/var/home/fine/gitclones/llama-cpp-860M/patches/series`
  (not in the source worktree; `git show d830ee1d3:patches/series` is invalid), 6 rows,
  no `hip-fa-sparse-quant-kv.patch`.
- Baseline build `/var/home/fine/gitclones/llama-cpp-860M/build-igpu`: `llama-bench` sha
  `cd6ea43b...`, `libggml-hip.so.1.3.0` sha `1db9ef3d...`; baseline tile object dir
  `/var/home/fine/gitclones/llama-cpp-860M/build-igpu/ggml/src/ggml-hip/CMakeFiles/ggml-hip.dir/__/ggml-cuda/template-instances/`
  (28 tile objects; 8 q8_0, all dense only; baseline lib `.hip_fatbin` size `0x674e4f8`,
  extracted dump sha `e8fbd87c...`).
- Old iter22 artifacts (`llama-bench`/libraries/objects/build dirs) are gone; only source
  worktrees remain. Old Stage-3 TU was inserted before `fattn-tile.cu` by the CMake glob
  (`../ggml-cuda/*.cu`), not appended last.
- **Use scratch copies for all object section extraction**; never in-place `llvm-objcopy`.
  Before Stage 1/2, re-verify and record the SHA-256 of `build-igpu/bin/llama-bench`,
  `build-igpu/bin/libggml-hip.so.1.3.0` (and candidate/controls as built).

### Stage 1 — COMPLETED/STOPPED at 5/8 (2026-12-20; raw calibration result)

Result as recorded above: baseline d830ee1d3 `llama-bench` only, Gemma E4B q8_0 `tg128
-r 5`:
- **64K (`d65536`) 4 runs 19:26→19:39:** r1 **20.51±0.17** (sclk 2942/3000), r2
  **20.63±0.25** (2942), r2b **20.90±0.10** (2946), r1b **21.40±0.11** (2938) = **+4.3 %
  monotonic within-arm drift**; old Stage-1 stop rule (>1 % spread) fired.
- **128K (`d131072`) r1 19:40→19:48:** **16.65±0.12** (sclk 2974/3000).
- Raw `$BENCH_ROOT/results/runs/iter35-cal-gemma-q8-d64k-{r1,r2,r2b,r1b}`,
  `iter35-cal-gemma-q8-d128k-r1`; logs `/tmp/opencode/iter35-logs/iter35-cal-*.log`;
  pre/post checks clean, binary/lib SHA unchanged.
- The old >1 % spread stop is **removed/superseded** by the owner amendment; no further
  Stage-1 runs are scheduled. `llama-upstream-dual` (`98c03e148c`, not `075e6c75d9`) is
  not a valid parity control and was not used; old iter22 128K ~17.1–17.2 t/s is a
  different session/base and not a control. Equalizing hot/cold via preconditioning/sensor
  logging may be tried as an optional cheap diagnostic if useful, but is not a blocker.
- Budget for reference: observed 64K 4-run block ~13 min, 128K ~8 min/run (~32 min for a
  4-run block); no `-r 5` abbreviation. Stage-2/Stage-3 wall-clock blocks must be designed
  around this observed drift (order-balanced/interleaved blocks). Optional in-run sysfs
  diagnostics (clock/temp/PPT/CPU-freq sampler being added to `bench/run.py`) may be
  recorded when available; not a gate.

### Stage 2 — candidate build + host-only dense-code/layout equivalence proof (implementer; reviewer checks; ~20–30 min host work after build)

**Question:** Does the candidate leave every dense q8_0/q4_0/f16 gfx1152 kernel's device
code, metadata, and linked address/order unchanged versus a **same-path baseline** built
from the same source path, while adding sparse q8_0 kernels only in a separate appended
TU? No GPU matrix until this proof passes.

**(a) Build a same-path baseline first (before applying the patch).** Use the canonical
script with explicit env (run inside `steambox`; `/tmp/opencode` is visible there as in
iter22 builds — verify with `test -d /tmp/opencode`); nothing written into repo
`dist`/`build-igpu`:

```bash
cd /var/home/fine/gitclones/llama-cpp-860M
distrobox enter steambox -- bash -lc \
  'test -d /tmp/opencode && cd /var/home/fine/gitclones/llama-cpp-860M && \
   SRC=/var/home/fine/llama-swap/bench/direct/src/llama-iter35 \
   BUILD=/tmp/opencode/iter35-build \
   OUT=/tmp/opencode/iter35-baseline-dist \
   SKIP_DEVICE_CHECK=1 JOBS=$(nproc) bench/build_igpu.sh'
```

Never leave `OUT` default `dist` or `BUILD` default `build-igpu`. Snapshot baseline proof
under `/tmp/opencode/iter35-baseline-proof/` from scratch copies: dense object list under
`/tmp/opencode/iter35-build/ggml/src/ggml-hip/CMakeFiles/ggml-hip.dir/__/ggml-cuda/template-instances/`,
extracted gfx1152 device objects (`llvm-objdump --offloading` / `.hip_fatbin` dump on
**copies**), per-kernel symbol/metadata lists and disassembly, and `libggml-hip.so.1.3.0`
kernel symbol/address/order dump.

**(b) Implement, rebuild in the same build dir** (`BUILD=/tmp/opencode/iter35-build`,
`OUT=/tmp/opencode/iter35-dist`) and prove:

- Whole-object SHA-256 is **not** the sole gate across different source paths (compare
  same path here, but still note `GGML_ASSERT` embeds `__FILE__`/line info; host path or
  assert-string-only differences are allowed). The decisive proof is the **gfx1152 device
  code**: extracted device object code/disassembly of every dense q8_0/q4_0/f16 tile kernel
  identical to the same-path baseline, device metadata (VGPR/SGPR/LDS/spills/static
  instruction counts) identical, and linked `libggml-hip.so.1.3.0` kernel symbol ordering
  and addresses identical (new sparse kernels only appended at end). Also compare the
  baseline `build-igpu` dense object path for sanity; if a path/metadata normalization
  difference appears in host-only strings, record it explicitly, never waive any dense
  device code/metadata/address/order difference.
- New sparse q8 kernels exist only in the new TU with `use_sparse=true, block_q8_0`;
  no sparse kernel appears in any dense q8/q4/f16 TU; `build.ninja` shows new TU compiled
  once and linked last; new launcher guarded by `GGML_USE_HIP && GGML_CUDA_FA_Q8_0_Q8_0`
  with the new TU's `build.ninja` compile line carrying `-DGGML_CUDA_FA_Q8_0_Q8_0=1`
  (non-q8 HIP configure omits TU and `fattn-tile.cu` compiles with macro 0, no undefined
  symbol); sparse loader has both `oob_check=false/true` instantiations; `need_f16_K ==
  false && need_f16_V == false` in the sparse launch call.
- Host gate-off path (`can_use_quant`, dispatch) matches baseline apart from the new
  predicate symbol; dense loader source and `may_use_sparse` unchanged.

**Stop/re-plan:** any dense gfx1152 device code, metadata, kernel address or ordering
change -> do not run GPU; fix isolation/CMake placement or return to planner. If only host
path/assert strings differ, document and continue only after reviewer confirms device proof
is exact.

### Stage 3 — final candidate correctness and acceptance matrix (implementer then reviewer, then tester)

Only after Stage 2 passes and reviewer accepts the diff. Run the Test matrix below. The
final diff is production-gated; no probe-only diff is submitted. (Stage 1 is existing-binary
diagnostic only; all exploratory artifacts stay under `/tmp/opencode/iter35-*` and are not
committed.)

**Stage-3 result (2026-12-21; Stage-3b result):** all 61 non-PPL runs rc=0: full `FLASH_ATTN_EXT --test`
4719/4719 both gates, targeted `n_kv_max=2051` 4/4 both; trace mechanism confirmed; Qwen
wall brackets positive all depths; Gemma guards within/unresolved band; null/Gemma KLD at
control floor; invalid-env/GTT clean. Stock `llama-perplexity --ctx 12288 --ub 1 --chunks 1
--kv q8_0` was kernel-OOM-killed on both gates (rc=-9; collateral session-service kills
including `llama-swap.service`, since restarted), so Stage-3b used the tool-only streaming
perplexity build on candidate libs. Stage-3b parity passed (`ctx2304` stock vs stream
`[1]7.0939,` / `PPL=7.0939±0.53335` identical) and decode runs completed rc=0 without OOM,
but **criterion (a) failed**: gate0 printed `[1]4.7690,` / `PPL=4.7690±0.14651` vs gate1
`[1]4.7646,` / `PPL=4.7646±0.14682` (difference 0.0044 at 4 dp, 0.092 %). Any digit drift
fails the pre-registered identity rule. **Decision: REVERSE / BLOCKED — candidate is not
accepted or shipped; Stage-3c below must diagnose and re-gate.** All other Stage-3 evidence
is retained (see `TUNING-EVIDENCE-iter35.md`); do not repeat stock full-vocab PPL on this
host.

## Change

**Worktree/branch:** `/var/home/fine/llama-swap/bench/direct/src/llama-iter35`, branch
`iter35-gemma-recovery`, from `d830ee1d3`. Do not modify `/var/home/fine/gitclones/igpu-build`
or `build-igpu/bin`; build/scratch only under `/tmp/opencode/iter35-*` (explicit `SRC`,
`BUILD`, `OUT` as in Stage 2; no repo `dist`/`build-igpu` writes).

**Gate:** `GGML_CUDA_FA_SPARSE_QUANT_KV`, default **0/off**; `=1` enables direct q8_0/q8_0
K/V read in the sparse tile for RDNA3.5 decode only: `#ifdef GGML_USE_HIP`,
`GGML_CUDA_CC_IS_RDNA3_5(cc)`, `Q->ne[1] <= 2`, type_K==Q8_0 && type_V==Q8_0, compiled
pair (one of the default `q8_0-q8_0` instances), block-aligned, no indexed bias, no
`kv_rows`, logit_softcap == 0, `ggml_cuda_flash_attn_ext_tile_shall_use_sparse` true, and
a native RDNA q8 config exists for the launch's `(DKQ,DV,ncols2)`. Invalid/unset = off
(optionally warn once for invalid non-0/1); no model/layer/expert/shape constants.

**Exact eligible/instantiated set (finding 9).** `ggml_cuda_fattn_tile_get_config_amd_impl`
contains only F16 entries; the Q8_0 rows are only in `config_amd_rdna_impl`
(`fattn-tile.cuh:335-345`): head 64 ncols 4, head 128 ncols 4/8/16/32, head 256 ncols
4/8/16/32. The sparse launch requires `DKQ > 64`, `ncols2 > 1`, `!use_logit_softcap`,
`Q->ne[1] <= 2`, and `launch_fattn_tile_switch_ncols2` for DKQ 128/256 only ever selects
ncols2 8/4/2/1; ncols2=2/1 have no Q8 config and decline (F16 fallback), and 16/32 are
unreachable by that switch. Therefore the **only** eligible sparse q8 launch set is
`(DKQ,DV,ncols2) = (128,128,{4,8})` and `(256,256,{4,8})` (head 256 GQA8 = target).
The predicate must use the same native config check (`config_amd_rdna_impl(Q8_0,Q8_0,DKQ,DV,ncols2) != 0`,
not requiring the F16-only `config_amd_impl` entry), decide ncols2 exactly as
`launch_fattn_tile_switch_ncols2`, and for any other `(head,ncols2)`/config/path decline and
fall back to the baseline F16 conversion + F16 sparse tile. Instantiate only those four
sparse kernels; no dead 512/576/192 kernels.

**Files (exact planned edits):**

| file | change |
|---|---|
| `ggml/src/ggml-cuda/fattn-common.cuh` | add a **new sparse-only** `flash_attn_load_tile_dequant_sparse` (or equivalent separate `flash_attn_load_tile_impl` specialisation) with conditions `use_cp_async=false`, `use_sparse=true`, `KV_indirection=true`, `use_swizzle=false`, `T_src=block_q8_0`, `T_dst=half2` and the `T_dst=float` portability sibling (`ne=4`, mirroring dense `dequantize_V_q8_0<float,4>`), **supporting both `oob_check=false` and `oob_check=true`** instantiations. Mirror the existing F16 sparse loader **exactly**: `const int64_t i_KV = max(indices[k_VKQ_0 + min(i, i_sup - 1)], 0);` for **every** copy including padded/OOB slots, filling padded slots with the clamped last row — **no `oob_check` zero branch** (same for both oob_check values). Preserve `dequantize_V_q8_0<half,8>` operands/rounding (`half2 d = __half2half2(block.d); d * make_half2(qs...)`) and `j_0` partial-block handling (`KV + i_KV*stride_KV`, `j_0 + k*cpy_nv + l`). Do not modify dense `flash_attn_load_tile_dequant` or its `use_sparse=false` specialisations. |
| `ggml/src/ggml-cuda/template-instances/fattn-tile-sparse-quant.cu` (new; **not** matched by top-level `../ggml-cuda/*.cu`, `mmq*`, `mmf*`, or `fattn-tile-instance-*` globs) | explicit instantiation of only the four sparse q8 kernels `flash_attn_tile<DKQ,DV,1,ncols2,false,false,Q8_0,Q8_0,false,true>` for `(128,128,{4,8})`, `(256,256,{4,8})`, plus host launcher `ggml_cuda_flash_attn_ext_tile_sparse_quant(ctx,dst)` mirroring the `launch_fattn_tile_switch_ncols1` sparse launch arguments (`ncols1=1`, nwarps/nbatch_fa from config, `need_f16_K/V=false`, `use_sparse=true`). **Entire new TU body guarded by `#if defined(GGML_USE_HIP) && GGML_CUDA_FA_Q8_0_Q8_0`**; CMake sets `GGML_CUDA_FA_Q8_0_Q8_0=1` on this source only when appending it for q8_0-q8_0 (exact edit in CMake row; default q8 build sees 1, non-q8 HIP build omits TU and never references symbols), verify/assert `need_f16_K == false && need_f16_V == false` in the launch call, and decline anything outside the exact eligible set. |
| `ggml/src/ggml-cuda/fattn-tile.cuh` | add declarations under `#if defined(GGML_USE_HIP) && GGML_CUDA_FA_Q8_0_Q8_0` for the eligibility predicate and launcher; **do not change** `ggml_cuda_flash_attn_ext_tile_may_use_sparse` (stays F16-only) or `launch_fattn_tile_switch_ncols1` dense path. |
| `ggml/src/ggml-cuda/fattn-tile.cu` | in `ggml_cuda_flash_attn_ext_tile`, before the normal quant path, dispatch to the separate sparse launcher only if gate+eligibility is true; in `ggml_cuda_flash_attn_ext_tile_can_use_quant`, return true for that same eligibility so `ggml_cuda_flash_attn_ext_get_alloc_size` skips the f16 row scratch. Wrap the new call sites in `#if defined(GGML_USE_HIP) && GGML_CUDA_FA_Q8_0_Q8_0` (existing common.cmake property sets this macro 0/1 on `fattn-tile.cu`; non-q8 HIP build compiles no call), so no undefined symbol when the new TU is omitted. Gate off must take exactly the baseline branch (`can_use_quant` false for sparse q8; fallback f16 conversion + F16 sparse tile); **no `fattn.cu` dispatch heuristic changes**. |
| `ggml/cmake/common.cmake` | **exact edit** inside `function(ggml_cuda_fattn_instances DIR OUT_SRCS)` after the `foreach (COMBINATION IN LISTS FA_COMBINATIONS)` loop at line 131 and before `set(${OUT_SRCS} ${SRCS} PARENT_SCOPE)`: `if (GGML_HIP AND "q8_0-q8_0" IN_LIST FA_COMBINATIONS)` / `set(SPARSE_Q8_SRC "${DIR}/template-instances/fattn-tile-sparse-quant.cu")` / `list(APPEND SRCS "${SPARSE_Q8_SRC}")` / `set_property(SOURCE "${SPARSE_Q8_SRC}" APPEND PROPERTY COMPILE_DEFINITIONS GGML_CUDA_FA_Q8_0_Q8_0=1)` / `endif()`. Existing line 112 sets `GGML_CUDA_FA_Q8_0_Q8_0=1/0` on `fattn.cu`/`fattn-tile.cu`; the new explicit `set_property` supplies the same macro to the new TU (the property is not inherited). Since `ggml/src/ggml-hip/CMakeLists.txt:63-70` appends `SRCS` after `file(GLOB "../ggml-cuda/*.cu")` + mmq + mmf, the new TU is **last** in `GGML_SOURCES_ROCM`; top-level glob does not see it; mmq/mmf/tile globs do not match it; CUDA/MUSA builds have `GGML_HIP` false and omit it entirely. Verify `build.ninja` shows the new TU compiled once, last, with `-DGGML_CUDA_FA_Q8_0_Q8_0=1`, and non-q8 HIP configure omits it with `fattn-tile.cu` compiled `GGML_CUDA_FA_Q8_0_Q8_0=0`. |
| `ggml/src/ggml-cuda/fattn-tile-sparse-quant.cuh` (optional) | declarations may live here instead of `fattn-tile.cuh`; include from both TUs. | 
| `tests/test-backend-ops/attention.cpp` | add eval cases at both gates: Qwen4 GQA8 `hsk=256,hsv=256,nh=2,nr23=[8,1],kv=16384,nb=1,n_kv_max=2051` (partial-row list: `n_kv_max=2051` is not a multiple of `FATTN_KQ_STRIDE=256`), second KV capacity `kv=8192` same `n_kv_max=2051`, and dense/prefill twin `nb=4` same `n_kv_max=2051` (gate must decline `Q->ne[1]>2` and fall back), plus F16 sparse control. **Do not call `kv=5376` a partial tile** (`5376 = 21*256` is a whole stride count). Existing `attention.cpp` q8 sparse cases (mostly GQA12/perf, e.g. lines 1871–1883, 2187, 2221–2226) must also pass on gate1; full gate1 suite covers fallback paths. | 

**Off path:** env unset/0 -> no new kernel launched, no new allocation, `tile_can_use_quant`
and dispatch identical to baseline; Stage 2 device/layout proof; baseline binaries
untouched. If a configuration is not compiled/eligible (including non-RDNA3.5, non-q8,
non-eligible ncols2/head, softcap/bias/kv_rows), predicate declines and uses the baseline
F16 conversion path.

**Mechanism:** q8_0 sparse decode gets `TILE` from patch 4 (`fattn.cu:1140`), then
`tile_can_use_quant` returns false because `shall_use_sparse` is true, so `launch_fattn`
runs `to_fp16_rows_cuda` on the sparse `KV_max` row list (20 `dequantize_block_q8_0_f16`
launches/token) then the F16 sparse `flash_attn_tile`. Gate 1 routes eligible q8_0/q8_0
decode to the new sparse q8 kernel, whose sparse loader reads q8_0 blocks for the same
`i_KV` indices and dequantises in registers into the same shared `KV_tmp` layout; KQ/VKQ
arithmetic and index compaction are unchanged. This removes the 20 conversion launches and
f16 row scratch round-trip while dense Gemma q8_0 (D512/GQA4 tile, D256/GQA4 vec) is
untouched.

## Expected gain

Arithmetic from the measured profile (old iter14 trace on decode stack; current wall from
`PMU-DRAM-PROFILE-2026-12-20.md` / `PROFILING-GAPS-2026-12-20.md`, current baseline build
d830ee1d3): removed `dequantize_block_q8_0_f16<true,true>` 20 calls/token = **1.086 ms/token**
on the old trace; in-tile q8_0 dequantisation measured **0.404 ms/token** (old
`flash_attn_tile` 0.707→1.111 ms) => **net ≈0.68 ms/token**. Re-derive:
- 16K wall ≈ 1000/22.25 = **44.9 ms/token** → 0.68/44.9 ≈ **+1.51 %** (old iter14 measured
  +1.14–1.44 % at 16K; re-measure on current base).
- 64K wall ≈ 1000/21.36 = **46.8 ms/token** → 0.68/46.8 ≈ **+1.45 %** (depth-flat).
- 8K (~42.9 ms wall) ≈ **+1.6 %**; old iter14 measured +1.9–2.5 %.

This is below the old ≥2 % speed bar and below the APU's measurable wall-clock
resolution (Stage-1 64K drift alone was 4.3 %). Current wall-clock is therefore **limited by
drift**; the primary expected evidence is the trace/static deterministic removal (20
`dequantize_block_q8_0_f16` calls + row reads/writes + f16 scratch traffic removed minus
in-tile dequant cost), with the old ~0.68 ms/token net removal as the estimate to
re-verify on the current stack, not a guaranteed e2e percentage. Acceptance uses the
owner-approved Path-2 amendment below (exact deterministic work removal + bit-exact
quality + wall-clock non-regression band + gross guard trip), not a per-patch ≥0.5 %
paired-mean wall-clock bar. Cumulative e2e confirmation is deferred until accumulated
exact work removals exceed this APU's noise floor. No capacity/memory claim (A1 memory
saving was withdrawn below noise; not ≥100 MB measured).

## Test matrix

All measurements through `bench/run.py` only, one GPU owner (`tester`), `gpu-first`,
`ROCM0`, `MemoryMax=27G`, `BENCH_ALLOW_BUSY` unset, no builds/CPU-heavy work in the window,
`-r 5`, same-binary gate0 vs gate1 with `--env GGML_CUDA_MMVQ_FQ=2 --env
LLAMA_IDX_K_RAW=1` on both arms and `--kv q8_0` fixed; Gemma model
`/var/home/fine/gitclones/llama.cpp/models/gemma-4-E4B-it-qat-UD-Q4_K_XL.gguf`; Qwen
default model; raw under `$BENCH_ROOT/results/runs/iter35-*`. Baseline control for Gemma is
the unchanged `build-igpu/bin/llama-bench` (`d830ee1d3`, same commit), not stale upstream
`98c03e148c`.

| arm / tag | binary / comparison | shape / depth | purpose |
|---|---|---|---|
| `iter35-cal-gemma-q8-d64k-{r1,r2,r2b,r1b}` / `d128k-r1` | baseline `build-igpu/bin/llama-bench` only (same binary repeated) — **completed/stopped as recorded** | Gemma E4B, q8_0, `tg128`, 64K/128K, `-r 5` | Stage-1 calibration record: 64K 20.51→21.40 (+4.3 % drift), 128K r1 16.65; no upstream parity claim |
| `iter35-gemma-q8-g0-vs-base-d{64,128}k` | **candidate gate0 vs baseline `build-igpu/bin/llama-bench`** (`b pair`, order-balanced/interleaved `A,B,B,A` blocks; candidate env gate0/default; baseline ignores unknown gate env) | Gemma E4B, q8_0, `tg128`, 64K/128K | **mandatory** dense q8 guard: verify new appended TU did not change dense Gemma; ±3 % block band / −3 % gross trip catches iter22 −4 %/−9 % |
| `iter35-gemma-q8-g{0,1}-d{16,64,128}k` | candidate vs itself gate0/gate1; order-balanced/interleaved blocks; wall-clock ±3.0 % block-mean band, gross trip catches iter22 −4 %/−9 % | Gemma E4B, q8_0, `tg128`, 16K/64K/128K | **mandatory** gate must be null on dense Gemma, no gross regression |
| `iter35-gemma-f16-g{0,1}-d64k` | candidate gate0/gate1 | Gemma E4B, f16 KV, `tg128`, 64K | f16 guard/null control |
| `iter35-qwen-g{0,1}-d{8,16,64}k-r{1,2}` | candidate gate0/gate1 same binary; order-balanced/interleaved bracket tags `g0-r1,g1-r1,g1-r2,g0-r2` (repeat as r3/r4 if near boundary); single wall rule (bracketed block mean < −3.0 % rejects, −3.0…+3.0 % unresolved); trace deltas primary | Qwen4 IQ4_XS, q8_0, `tg128 -r 5`, 8K/16K/64K | primary target wall-clock + deterministic work-removal arms; 16K headline, 64K co-primary, 8K shallow |
| `iter35-pp2048-g{0,1}-{qwen,gemma}` | candidate gate0/gate1, order-balanced blocks | `pp2048` @16K Qwen & Gemma E4B; Qwen @64K if feasible | prefill guards (decode-only gate; no gross regression) |
| `iter35-trace16-g{0,1}` | candidate `run.py p` Qwen @16K `tg128` (`--pp 0`) | 16K trace cap | mechanism proof: `dequantize_block_q8_0_f16<true,true>` gone/down ≥80 %; q8 sparse `flash_attn_tile<256,256,1,8,...,Q8_0,Q8_0,false,true>` 10 calls/token; kernels/token down ~20–40; tile per-call growth < removed conversion (R4) |
| `iter35-op-fa-test-g{0,1}` | candidate `test-backend-ops FLASH_ATTN_EXT --test` (`run.py op ... --test`) | both gates, full FA eval suite | full correctness incl. new Qwen4 GQA8 q8 sparse cases, partial `n_kv_max=2051`, dense nb=4 twin, existing q8 sparse/fallback cases |
| `iter35-op-q8-sparse-g{0,1}` | targeted `--case` new cases both gates | 16K/8K, `n_kv_max=2051`, nb=1 and nb=4 twin | targeted correctness/perf op; record `run.py op` sclk |
| `iter35-ppl-decode-g{0,1}` | candidate `run.py ppl --ctx 12288 --ub 1 --chunks 1 --kv q8_0` | Qwen4 decode-shaped (last ~4K tokens n_kv≥8K fires q8 sparse) | **path-exercising exactness**: stock tool OOM-killed both gates, no result; replaced by Stage-3b streaming tool `iter35-ppl-decode-stream-g{0,1}` (see Stage-3b; same-binary gate0/gate1 printed per-chunk/PPL lines identical) |
| `iter35-kld-null-g{0,1}` | candidate `run.py k --ctx 512 --chunks 4 --kv q8_0` gate0 vs gate1 | `-c512 --chunks4` is **blind** to decode-only gate; null sanity | control floor: mean ~0.000000/−9e-6, max ≤4.3e-5, top-p 100 % |
| `iter35-gemma-kld-g{0,1}` | candidate `k` Gemma E4B `--ctx 512 --chunks 4 --kv q8_0` gate0/gate1 | dense Gemma q8 | guard KLD at control floor (baseline Gemma control mean −0.000000, max 0.000038–0.000051, top-p 100 %) |
| `iter35-invalid-env` / GTT | gate unset/0/2/invalid | load/op | invalid/unset = off, no allocation/behavior change; record GTT (no capacity claim) |

**Commands (representative; tester expands per matrix):**

```bash
BIN=/tmp/opencode/iter35-dist/bin
BASE=/var/home/fine/gitclones/llama-cpp-860M/build-igpu/bin/llama-bench
MODEL=/var/home/fine/gitclones/llama.cpp/models/gemma-4-E4B-it-qat-UD-Q4_K_XL.gguf
# Mandatory candidate gate0 vs baseline Gemma pairs (repeat order-balanced brackets as
# needed; single wall rule: bracketed block mean < −3.0 % rejects; −3.0 %…+3.0 % unresolved)
bench/run.py b pair iter35-gemma-q8-g0-vs-base-d64k "$BIN/llama-bench" "$BASE" 65536 \
  --pp 0 --tg 128 --kv q8_0 --dev ROCm0 --reps 5 --model "$MODEL" \
  --env GGML_CUDA_MMVQ_FQ=2 --env LLAMA_IDX_K_RAW=1 \
  --env GGML_CUDA_FA_SPARSE_QUANT_KV=0
bench/run.py b pair iter35-gemma-q8-g0-vs-base-d128k "$BIN/llama-bench" "$BASE" 131072 \
  --pp 0 --tg 128 --kv q8_0 --dev ROCm0 --reps 5 --model "$MODEL" \
  --env GGML_CUDA_MMVQ_FQ=2 --env LLAMA_IDX_K_RAW=1 \
  --env GGML_CUDA_FA_SPARSE_QUANT_KV=0
# Same-binary gate0/gate1 arms (order-reversed, repeat blocks as needed)
bench/run.py b abs iter35-gemma-q8-g0-d128k-r1 "$BIN/llama-bench" 131072 --pp 0 --tg 128 \
  --kv q8_0 --dev ROCm0 --reps 5 --model "$MODEL" \
  --env GGML_CUDA_MMVQ_FQ=2 --env LLAMA_IDX_K_RAW=1 --env GGML_CUDA_FA_SPARSE_QUANT_KV=0
bench/run.py b abs iter35-gemma-q8-g1-d128k-r1 "$BIN/llama-bench" 131072 --pp 0 --tg 128 \
  --kv q8_0 --dev ROCm0 --reps 5 --model "$MODEL" \
  --env GGML_CUDA_MMVQ_FQ=2 --env LLAMA_IDX_K_RAW=1 --env GGML_CUDA_FA_SPARSE_QUANT_KV=1
# Qwen4 target wall-clock arms: gate0/gate1 same binary, order-balanced bracket
# g0-r1, g1-r1, g1-r2, g0-r2 at 8K/16K/64K (repeat as r3/r4 if block near −3 %);
# tags match iter35-qwen-g{0,1}-d{8k,16k,64k}-r{1,2}; default Qwen model.
for spec in "8192 8k" "16384 16k" "65536 64k"; do
  set -- $spec; d=$1; k=$2
  bench/run.py b abs "iter35-qwen-g0-d${k}-r1" "$BIN/llama-bench" "$d" --pp 0 --tg 128 \
    --kv q8_0 --dev ROCm0 --reps 5 \
    --env GGML_CUDA_MMVQ_FQ=2 --env LLAMA_IDX_K_RAW=1 --env GGML_CUDA_FA_SPARSE_QUANT_KV=0
  bench/run.py b abs "iter35-qwen-g1-d${k}-r1" "$BIN/llama-bench" "$d" --pp 0 --tg 128 \
    --kv q8_0 --dev ROCm0 --reps 5 \
    --env GGML_CUDA_MMVQ_FQ=2 --env LLAMA_IDX_K_RAW=1 --env GGML_CUDA_FA_SPARSE_QUANT_KV=1
  bench/run.py b abs "iter35-qwen-g1-d${k}-r2" "$BIN/llama-bench" "$d" --pp 0 --tg 128 \
    --kv q8_0 --dev ROCm0 --reps 5 \
    --env GGML_CUDA_MMVQ_FQ=2 --env LLAMA_IDX_K_RAW=1 --env GGML_CUDA_FA_SPARSE_QUANT_KV=1
  bench/run.py b abs "iter35-qwen-g0-d${k}-r2" "$BIN/llama-bench" "$d" --pp 0 --tg 128 \
    --kv q8_0 --dev ROCm0 --reps 5 \
    --env GGML_CUDA_MMVQ_FQ=2 --env LLAMA_IDX_K_RAW=1 --env GGML_CUDA_FA_SPARSE_QUANT_KV=0
done
# decode exactness / null KLD / op tests
bench/run.py ppl iter35-ppl-decode-g1 "$BIN/llama-perplexity" --ctx 12288 --ub 1 --chunks 1 \
  --kv q8_0 --dev ROCm0 --env GGML_CUDA_MMVQ_FQ=2 --env LLAMA_IDX_K_RAW=1 \
  --env GGML_CUDA_FA_SPARSE_QUANT_KV=1
bench/run.py k iter35-kld-null "$BIN/llama-perplexity" "$BIN/llama-perplexity" \
  --ctx 512 --chunks 4 --kv q8_0 --dev ROCm0 \
  --env-base GGML_CUDA_MMVQ_FQ=2 --env-base LLAMA_IDX_K_RAW=1 --env-base GGML_CUDA_FA_SPARSE_QUANT_KV=0 \
  --env-test GGML_CUDA_MMVQ_FQ=2 --env-test LLAMA_IDX_K_RAW=1 --env-test GGML_CUDA_FA_SPARSE_QUANT_KV=1
bench/run.py op iter35-op-fa-g1 "$BIN/test-backend-ops" FLASH_ATTN_EXT --test --dev ROCm0 \
  --env GGML_CUDA_MMVQ_FQ=2 --env LLAMA_IDX_K_RAW=1 --env GGML_CUDA_FA_SPARSE_QUANT_KV=1
```

KLD note: `-c 512 --chunks 4` packs 4×128-token batches (`Q->ne[1] > 2`), so it is a **null
sanity**, not the path gate; the decode-shaped `ppl --ub 1 --ctx 12288` and new
`FLASH_ATTN_EXT` eval cases are the path-exercising moments. If full-vocab KLD at decode
shape is run (same `--ctx 12288 --ub 1 --chunks 1` under 27G), hold KV fixed q8_0 and use
same-binary control floor; never compare q8_0 vs q4_0.

## Accept criteria

**Pre-registered owner-approved Path-2 amendment (owner direction 2026-12-20; to be recorded
in `TUNING-ROLES.md`/`HISTORY.md` at closeout).** On this shared 65 W APU, sub-0.5 %
per-patch wall-clock proof is not achievable (Stage-1 observed 4.3 % monotonic drift);
deterministic process work removal is primary. A patch is accepted per-patch when **all
of (a)–(g) hold (together with the approved Test matrix)**, per the single decision rule
below; cumulative e2e wall-clock confirmation is deferred until accumulated exact work
removals exceed the noise floor. No capacity/Path-3 claim (A1 memory saving withdrawn
below noise and not claimed).

**Single wall-clock decision rule (used everywhere in this plan):** compare
order-balanced/interleaved same-session blocks and take the **bracketed block mean** as the
only wall-clock statistic. If that mean is **< −3.0 %** (worse than −3.0 %), that is a
**gross regression and rejects**. If **−3.0 % ≤ mean ≤ +3.0 %**, it is **unresolved
drift** and **cannot reject** (and is not acceptance evidence by itself). Per-order values,
repeat blocks and same-sign observations are reported as diagnostics only and refine the
block mean; they do **not** independently reject while the mean remains ≥ −3.0 %.
Positive wall gain >3 % is recorded if seen. This rule is identical for target (c) and
guards (d).

(a) **Bit-exact quality / same-binary control:** Qwen4 decode-shaped `ppl --ub 1 --ctx 12288
    --chunks 1` gate0 vs gate1 printed per-chunk values and PPL identical (or KLD at that
    shape same-binary control floor, mean 0.000000, max ≤4.3e-5, top-p 100 %); **runner for
    this gate is the Stage-3b tool-only streaming `llama-perplexity` on candidate kernel
    libs** because the stock tool OOM-killed at this shape (see Stage-3b); null KLD
    `-c512 --chunks4` at control floor (mean ~−9e-6…0, max ~1e-6, top-p 100 %); Gemma E4B
    `-c512 --chunks4` KLD at baseline control floor. Any digit/logit drift rejects.
(b) **Strict deterministic work removal (primary accept basis, trace/static):** 16K decode
    trace shows the per-token sparse row-list conversion (`dequantize_block_q8_0_f16`,
    20 calls/token = 10 QSA layers × K/V) absent or down ≥80 %; q8_0 sparse
    `flash_attn_tile<...Q8_0,Q8_0,false,true>` present with expected calls (10/token);
    kernels/token down ~20–40; removed conversion reads/writes and f16 row scratch traffic
    accounted against added in-tile q8 dequantisation; added per-call tile time must be
    **less** than removed conversion work (R4: if tile growth ≥ removed conversion, reject);
    device manifests/bytes/launches accounted. No wall-clock magnitude is required for
    acceptance beyond (c).
(c) **Wall-clock non-regression (drift-aware):** same-session order-balanced/interleaved
    blocks on Qwen4 `tg128` at 16K (headline), 64K (co-primary) and 8K shallow, using the
    single decision rule above: block mean < −3.0 % rejects; −3.0 % ≤ mean ≤ +3.0 % is
    unresolved and never rejects. No per-patch ≥0.5 % paired-mean gate and no requirement
    that 128K spread be <0.5 %. Optional in-run sysfs diagnostics (clock/temp/PPT/CPU-freq
    sampler being added to `bench/run.py`) and hot/cold preconditioning may be used
    diagnostically, but are not gates.
(d) **No gross guard regression:** mandatory Gemma E4B HIP q8_0 64K and 128K dense guard
    (candidate gate0 vs baseline `build-igpu` d830ee1d3 binary, and candidate gate1 vs
    gate0), backed by the Stage-2 dense device-code/address/layout proof; plus Gemma E4B
    f16 64K, Gemma/Qwen `pp2048` 16K prefill, Qwen 8K shallow. Same single decision rule:
    bracketed block mean worse than **−3.0 %** rejects (this catches iter22-scale −4 %/−9 %
    dense q8 Gemma regressions); a mean inside ±3.0 % is unresolved and never rejects;
    no OOM/GTT regression.
(e) **Generic/default-off + implementation conditions:** no model/layer/expert/depth/shape
    constants; gate `GGML_CUDA_FA_SPARSE_QUANT_KV` default 0; unset/0 identical to baseline
    (Stage-2 dense device-code/address proof; gate-off correctness/trace/dispatch unchanged);
    arch gate only RDNA3.5 + configuration predicate; unset/invalid/off verified. New
    launcher/TU guarded by `GGML_USE_HIP && GGML_CUDA_FA_Q8_0_Q8_0` with CMake setting
    `COMPILE_DEFINITIONS GGML_CUDA_FA_Q8_0_Q8_0=1` on the new TU only when appended for
    q8_0-q8_0 (and `fattn-tile.cu` guarded by the same macro); sparse loader supports both
    `oob_check=false/true`; `need_f16_K/V=false` verified.

(f) **Tests:** full `FLASH_ATTN_EXT --test` passes on **both** gate0 and gate1 (includes new
    Qwen4 GQA8 q8 sparse cases, `n_kv_max=2051` partial row list, `kv=8192` second capacity,
    dense nb=4 twin, existing q8/GQA12 sparse and fallback cases); dual HIP+Vulkan build
    succeeds; CMake append-last/compile-definition and no dense device/layout change
    verified; `uvx ruff` not relevant (C++ only).
(g) **Stack incrementally:** both arms hold current cumulative stack (`MMVQ_FQ=2
    LLAMA_IDX_K_RAW=1`, baseline `d830ee1d3`); compare against same-commit baseline/current
    binary, not stale 2026-12-17 9-patch rows. Report per-patch incremental trace/work delta
    and wall block; cumulative e2e confirmation deferred until accumulated exact removals
    exceed the APU noise floor.

## Risks and what would prove the plan wrong

- **R1 — Gemma dense q8 codegen/link-layout residual (primary).** Old Stage-3 split TU
  still showed 128K mean deficits 1.52–2.75 %; old binaries are gone, so Stage 2 proves
  device/link isolation on the candidate instead. If Stage 2 shows any dense gfx1152 device
  code/metadata/kernel-address/order change, or the **candidate gate0 vs baseline** or
  **gate1 vs gate0** Gemma 64K/128K guard shows a gross regression (bracketed block mean
  < −3.0 %, catching iter22-scale −4 %/−9 %), candidate is rejected; do not ship a still-slow
  arm. A block mean in −3.0 %…+3.0 % is recorded as unresolved and does not reject.
- **R2 — noise/drift at 128K and 64K.** Stage-1 observed +4.3 % monotonic drift at 64K
  over four runs (20.51→21.40), so sub-0.5 % wall-clock proof is not achievable on this
  65 W APU; per owner direction deterministic work removal is primary and the old >1 %
  Stage-1 stop is removed. Wall-clock uses same-session order-balanced/interleaved blocks
  with the ±3 % unresolved band and −3 % gross trip; cumulative e2e confirmation is deferred
  until exact removals accumulate past the noise floor. Optional preconditioning/sensor
  logging is diagnostic only, not a blocker.
- **R3 — numerics/index semantics.** Sparse loader must mirror F16 `use_sparse` padding
  exactly (`min(i, i_sup-1)`, `max(...,0)`, no zero branch) for both `oob_check=false/true`
  and `dequantize_V_q8_0<half,8>` operands/rounding and `j_0`; bit-exact PPL/KLD/op tests
  catch any deviation. Any drift is a defect.
- **R4 — in-tile dequant eats conversion.** Old net 0.68 ms (0.404 ms tile growth). If
  current q8 `flash_attn_tile` per-call growth ≥ removed conversion, deterministic work
  removal is not achieved; stop/replan; no more loader variants.
- **R5 — gate leak / shape hardcoding.** Predicate matches launch config exactly (eligible
  set derived from native RDNA config table; decline otherwise); leaks show in Gemma
  64K/128K or prefill guards; no model/head/GQA hardcoding.
- **R6 — build/portability.** Explicit `SRC`/`BUILD`/`OUT` env; nothing in repo
  `dist`/`build-igpu`; new TU placed in non-globbed `template-instances/`, appended last
  via `ggml_cuda_fattn_instances`, `GGML_HIP`-guarded, launcher/new-TU guarded by
  `GGML_USE_HIP && GGML_CUDA_FA_Q8_0_Q8_0` with CMake `set_property` adding
  `GGML_CUDA_FA_Q8_0_Q8_0=1` to the new source (non-q8 HIP omits it, `fattn-tile.cu` calls
  guarded); both `oob_check` values; `need_f16_K/V=false` verified; float sibling; dual
  build and both gate tests pass.
- **R7 — measurement hygiene.** One GPU owner, `gpu-first`, no build/quantizer/compressor
  during measurements, same-session order-balanced blocks, verify sclk/no OOM, no
  `BENCH_ALLOW_BUSY`. Optional in-run sysfs diagnostics (clock/temp/PPT/CPU-freq sampler
  being added to `bench/run.py`) are recorded when available but are not gates. Object
  inspection only on scratch copies, never in-place objcopy.
- **R8 — prior art.** Stage 0 ancestry verified; implementer repeats only needed log
  checks before editing. If a newer open PR directly fixes sparse q8 tile, stop and
  re-plan to test it as an arm (no upstream comments/pushes).

**What would prove the plan wrong:** Stage 2 dense device-code/address proof cannot be met;
or the trace/static proof fails to show strict deterministic work removal (conversion
`dequantize_block_q8_0_f16` 20 calls/token not removed, or q8 sparse tile growth ≥ removed
conversion); or a Gemma 64K/128K guard shows a gross regression (bracketed block mean
< −3.0 %, iter22-scale −4 %/−9 %); or quality/generic-default-off/tests fail. Wall-clock
block mean in −3.0 %…+3.0 % (including 4.3 % observed drift) is **not** a rejection basis
and is not acceptance evidence by itself. Then no production patch accepted; record and
re-rank.

## Stage-3b — decode-shaped exactness via tool-only streaming perplexity (2026-12-21; owner-approved; pending)

**Why:** Stage-3 stock `llama-perplexity --ctx 12288 --ub 1 --chunks 1 --kv q8_0` was
kernel-OOM-killed on both gates because stock `perplexity.cpp` reserves
`n_ctx * n_vocab * 4` when `num_batches > 1`. This left only criterion (a)'s
path-exercising decode PPL missing (all other Stage-3 evidence is rc=0/control-floor).
Use the existing open tool-only streaming implementation (`pr/perplexity-stream` worktree
`/var/home/fine/llama-swap/pr-worktrees/llama-pr-perplexity`, commit `ef35ec7d8`; equivalent
`tools/kld-stream` `fca76e14b` in `$BENCH_SRC/llama-fork-dual`): per-batch log-softmax/KLD
with no `logits.reserve`, PPL/logits identical, tool-only patch to
`tools/perplexity/perplexity.cpp`. No upstream comments/pushes; do not touch the candidate
kernel diff or the packaged candidate `iter35-dist`.

**OOM safety note:** the stock OOM incident also killed unrelated session services
(including `llama-swap.service`, since restarted). Before Stage-3b verify no active
`llama-bench|llama-perplexity|llama-server|llama-mtmd-cli|rocprofv3` or heavy CPU jobs,
`tuned-adm active` = `gpu-first`, `platform_profile` = `performance`, and
`llama-swap.service` active/healthy (`systemctl is-active llama-swap`; if not, report/stop
and restore it per host procedure). Run only under `bench/run.py`'s 27G scope with no other
memory-heavy process; never repeat stock full-vocab PPL at this shape. If any scope/child
is OOM-killed or journal shows collateral service kills, stop immediately, do not retry,
report the evidence and re-plan (do not put session services at risk).

### Stage-3b-1 — implementer: tool-only scratch build (no GPU)

```bash
# 1. Export/verify the tool-only patch (only tools/perplexity/perplexity.cpp)
git -C /var/home/fine/llama-swap/pr-worktrees/llama-pr-perplexity \
  diff ef35ec7d8^ ef35ec7d8 -- tools/perplexity/perplexity.cpp \
  > /tmp/opencode/iter35-ppl-stream/perplexity-stream.patch
# verify patch touches ONLY tools/perplexity/perplexity.cpp and matches the streaming
# patch (~+88/-49; no ggml/src or src edits); apply --check against candidate worktree
git -C /var/home/fine/llama-swap/bench/direct/src/llama-iter35 \
  apply --check /tmp/opencode/iter35-ppl-stream/perplexity-stream.patch
# 2. Back up candidate tool source, apply tool patch only; candidate kernel source untouched
cp /var/home/fine/llama-swap/bench/direct/src/llama-iter35/tools/perplexity/perplexity.cpp \
   /tmp/opencode/iter35-ppl-stream/perplexity.cpp.orig
git -C /var/home/fine/llama-swap/bench/direct/src/llama-iter35 \
  apply /tmp/opencode/iter35-ppl-stream/perplexity-stream.patch
# 3. Build ONLY tool targets in the existing candidate build dir (kernel libs must not rebuild)
test -d /tmp/opencode/iter35-build
sha256sum /tmp/opencode/iter35-build/bin/libggml-hip.so.1.3.0 \
  /tmp/opencode/iter35-dist/bin/libggml-hip.so.1.3.0 \
  /tmp/opencode/iter35-dist/bin/llama-perplexity > /tmp/opencode/iter35-ppl-stream/sha-before.txt
distrobox enter steambox -- bash -lc \
  'cmake --build /tmp/opencode/iter35-build --target llama-perplexity-impl llama-perplexity -j$(nproc)'
# 4. Package a scratch dist: candidate bin/libs plus only streaming tool/impl overridden
rm -rf /tmp/opencode/iter35-ppl-stream-dist
mkdir -p /tmp/opencode/iter35-ppl-stream-dist/bin
cp -a /tmp/opencode/iter35-dist/bin/. /tmp/opencode/iter35-ppl-stream-dist/bin/
cp -f /tmp/opencode/iter35-build/bin/llama-perplexity \
      /tmp/opencode/iter35-ppl-stream-dist/bin/llama-perplexity
cp -f /tmp/opencode/iter35-build/bin/libllama-perplexity-impl.so \
      /tmp/opencode/iter35-ppl-stream-dist/bin/libllama-perplexity-impl.so
# 5. Restore candidate tool source and verify candidate build/source untouched otherwise
cp /tmp/opencode/iter35-ppl-stream/perplexity.cpp.orig \
   /var/home/fine/llama-swap/bench/direct/src/llama-iter35/tools/perplexity/perplexity.cpp
git -C /var/home/fine/llama-swap/bench/direct/src/llama-iter35 \
  diff -- tools/perplexity/perplexity.cpp   # must be empty
sha256sum /tmp/opencode/iter35-ppl-stream-dist/bin/libggml-hip.so.1.3.0 \
  /tmp/opencode/iter35-dist/bin/libggml-hip.so.1.3.0 \
  /tmp/opencode/iter35-dist/bin/llama-perplexity \
  /tmp/opencode/iter35-ppl-stream-dist/bin/llama-perplexity > /tmp/opencode/iter35-ppl-stream/sha-after.txt
```

**Build/checks:** candidate `iter35-dist` remains original (`libggml-hip.so.1.3.0` sha
`370e4166bdc581a214ea2ddd450082eb313ab5428ce2368b217fc94c9fffe437`; candidate
`llama-perplexity` sha `cab317f36112a2beb193c895f46658e0727b93ea1bcef6912f7d0f8ab4bd03bb`);
scratch dist `libggml-hip.so.1.3.0` and other kernel libs are byte-identical to candidate;
only scratch `llama-perplexity` / `libllama-perplexity-impl.so` differ (record shas);
candidate worktree kernel diff/name list unchanged and tool file restored; no repo
`dist`/`build-igpu` writes; no upstream action. If `/tmp/opencode/iter35-build` is absent,
tool libs differ, or kernel lib sha changes, stop and re-plan (do not rebuild candidate
libs into scratch).

### Stage-3b-2 — tester: streaming tool validation + exactness gate

All through `bench/run.py`, one GPU owner, `gpu-first`, `MemoryMax=27G`, no
`BENCH_ALLOW_BUSY`, no build/CPU job inside the window; logs/raw under
`$BENCH_ROOT/results/runs/iter35-ppl-*` and `/tmp/opencode/iter35-logs/iter35-ppl-*`.

1. **Optional tool-parity control at a small safe streaming shape** (cheap, strongly
   recommended; `n_batch=2048 < n_ctx=2304` => `num_batches=2`, stock fits):

```bash
STOCK=/tmp/opencode/iter35-dist/bin/llama-perplexity
STREAM=/tmp/opencode/iter35-ppl-stream-dist/bin/llama-perplexity
bench/run.py ppl iter35-ppl-stream-parity-stock "$STOCK" \
  --ctx 2304 --batch 2048 --ub 512 --chunks 1 --kv q8_0 --dev ROCm0 \
  --env GGML_CUDA_MMVQ_FQ=2 --env LLAMA_IDX_K_RAW=1 --env GGML_CUDA_FA_SPARSE_QUANT_KV=1
bench/run.py ppl iter35-ppl-stream-parity-stream "$STREAM" \
  --ctx 2304 --batch 2048 --ub 512 --chunks 1 --kv q8_0 --dev ROCm0 \
  --env GGML_CUDA_MMVQ_FQ=2 --env LLAMA_IDX_K_RAW=1 --env GGML_CUDA_FA_SPARSE_QUANT_KV=1
```

Require rc=0 both, streaming path actually taken (`num_batches>1`), and identical printed
chunk/PPL numeric lines (e.g. `[1]...` / `PPL = ... ± ...`; ignore only timing/tokenization
lines). If mismatch, stop: tool patch/build is suspect; do not use for the gate.

2. **Decode-shaped exactness (required primary gate for criterion (a)):** same streaming
   binary, both gates, `--ctx 12288 --batch 2048 --ub 1 --chunks 1 --kv q8_0`; streaming
   removes the full-vocab reserve and `num_batches=6` exercises the streaming path. Last
   ~4K tokens have `n_kv >= 8192`, exercising the sparse q8 decode path.

```bash
bench/run.py ppl iter35-ppl-decode-stream-g0 "$STREAM" \
  --ctx 12288 --batch 2048 --ub 1 --chunks 1 --kv q8_0 --dev ROCm0 \
  --env GGML_CUDA_MMVQ_FQ=2 --env LLAMA_IDX_K_RAW=1 --env GGML_CUDA_FA_SPARSE_QUANT_KV=0
bench/run.py ppl iter35-ppl-decode-stream-g1 "$STREAM" \
  --ctx 12288 --batch 2048 --ub 1 --chunks 1 --kv q8_0 --dev ROCm0 \
  --env GGML_CUDA_MMVQ_FQ=2 --env LLAMA_IDX_K_RAW=1 --env GGML_CUDA_FA_SPARSE_QUANT_KV=1
```

Require both rc=0, no OOM/kill (check `journalctl` window; services healthy), scratch
`libggml-hip` sha still candidate `370e4166...`, and **identical printed per-chunk/PPL
numeric lines at 4 dp** between g0 and g1 (log both full outputs; tokenization timing lines
may differ). If any digit differs, that is an exactness defect -> reject/revise, do not
ship.

3. **Fallback only if streaming PPL cannot run** (tool/build/environment failure; not if
   outputs differ): run the existing candidate server greedy digest at a sparse-exercising
   depth, same binary and args:

```bash
BIN=/tmp/opencode/iter35-dist/bin
bench/run.py server iter35-qwen-greedy-g0 "$BIN/llama-server" \
  --np 1 --ctx 12288 --pp 10240 --tg 64 --ignore-eos --reps 1 --dev ROCm0 \
  --env GGML_CUDA_MMVQ_FQ=2 --env LLAMA_IDX_K_RAW=1 --env GGML_CUDA_FA_SPARSE_QUANT_KV=0
bench/run.py server iter35-qwen-greedy-g1 "$BIN/llama-server" \
  --np 1 --ctx 12288 --pp 10240 --tg 64 --ignore-eos --reps 1 --dev ROCm0 \
  --env GGML_CUDA_MMVQ_FQ=2 --env LLAMA_IDX_K_RAW=1 --env GGML_CUDA_FA_SPARSE_QUANT_KV=1
```

Require both rc=0, no OOM/collateral service kill, identical `content_sha256`,
`content_len`, `predicted_n=64` and `tokens_sha256` when emitted, and GTT within control;
record fallback rationale. This fallback is path-exercising decode identity but not
full-vocab PPL; it may close criterion (a) only as the documented owner-approved fallback
when streaming PPL cannot run. If both primary and fallback cannot run or fail, stop/block
(no shipping).

### Stage-3b observed result (2026-12-21) — FAIL on decode exactness

- Tool-only build checks passed: candidate vs stream dist differ only in
  `libllama-perplexity-impl.so`; scratch `libggml-hip.so.1.3.0` sha equals candidate
  `370e4166...`; candidate `iter35-dist` and tool source restored; no OOM/service kill in
  the Stage-3b window; both decode runs rc=0 (~525 s / ~500 s).
- Parity control `ctx2304 batch2048 ub512 chunks1 gate1`: stock and streaming both
  `[1]7.0939,` / `PPL = 7.0939 +/- 0.53335`; timestamp-stripped logs byte-identical.
- **Decode gate `ctx12288 batch2048 ub1 chunks1 q8_0` same streaming binary:**
  - gate0: `[1]4.7690,` / `PPL = 4.7690 +/- 0.14651`
  - gate1: `[1]4.7646,` / `PPL = 4.7646 +/- 0.14682`
  - **0.0044 (0.092 %) difference at 4 dp — FAILS criterion (a) "identical printed numeric
    lines; any digit drift rejects".** The printed ± is token dispersion, not run-to-run
    noise; same-binary deterministic identity is required. No retry/server fallback was run.
  - **Decision: reverse/replan — not accepted/shipped.** See Stage-3c for diagnosis and
    corrective stage.

### Stage-3b acceptance rule

- **Pass (closes criterion (a), accept Stage 3):** tool-only scratch build/check clean
  (only `tools/perplexity/perplexity.cpp` patched; candidate kernel lib/source and
  `iter35-dist` unchanged; scratch kernel libs equal candidate sha); optional small parity
  identical if run; **decode-shaped `iter35-ppl-decode-stream-g{0,1}` printed numeric lines
  identical at 4 dp**, both rc=0, no OOM/collateral service damage. Then all (a)–(g) hold
  with existing Stage-3 evidence -> accept per owner Path-2 amendment; closeout/ship may
  proceed (final diff/evidence review and docs still per contract).
- **Fail:** any decode PPL digit difference -> exactness defect (revise/reject, no ship);
  any OOM/collateral service kill or tool build/lib mismatch -> stop, report, do not retry
  blindly; if primary cannot run and fallback server digests are identical, record fallback
  and accept only as documented owner-approved fallback; if fallback missing/differs ->
  **blocked**, no accept/ship, re-plan/re-rank.

**OOM record / future rule:** stock full-vocab `llama-perplexity --ctx 12288 --ub 1`
OOM-killed both gates and collateral session services on 2026-12-20/21; use the streaming
per-batch tool (or small stock shapes only) for any future decode-shaped full-vocab PPL on
this host, verify session services are healthy before/after, and keep the 27G scope guard.

## Stage-3c — diagnose gate0/gate1 decode PPL divergence and re-gate (2026-12-21; pending; candidate reverse/replan)

**Status:** Stage-3b failed criterion (a); candidate is **not accepted and not shipped**.
Re-open planning/implementation only for this exactness failure, then re-run the required
matrix on the revised diff. No code/build/GPU in this planner step.

### Diagnosis from source and Stage-3b evidence

| candidate cause | evidence / exact source | assessment |
|---|---|---|
| **Sparse q8 tile kernel uses a different tile config than gate0 F16 sparse tile (most likely primary cause)** | Gate0 falls back to F16 sparse `flash_attn_tile<256,256,1,8,false,false,F16,F16,false,true>`, whose compile-time/runtime config comes from the **F16 RDNA table** (`fattn-tile.cuh:305`: head 256/ncols2=8 `nthreads=128, occ=6, nbatch_fa=32, nbatch_K=256`). Gate1 new q8 sparse kernel uses the **Q8_0 RDNA table** (`fattn-tile.cuh:343`: `128,6,32,128`). Only `nbatch_K` differs: **256 vs 128**. `flash_attn_tile_iter` derives `nbatch_V = (DV % nbatch_K == 0 ? nbatch_K : nbatch_K*2/3) * nbatch_fa / DV` (`:697`): **32 vs 16**. Thus K is processed in one 256-wide chunk vs two 128 chunks (with an extra `__syncthreads`) and V in one 32-row loop vs two 16-row loops, changing half2 `VKQ` accumulation/codegen order. Other eligible heads also differ (head128/ncols4,8 F16 occ8 vs Q8 occ6; head256/ncols4,8 nbatch_K 256 vs128), so **no eligible gate1 q8 sparse kernel has the same tile config as gate0 F16**. `VKQ` is half2 (`FAST_FP16_AVAILABLE`), so accumulation rounding/order can shift PPL by ~0.1 % while dequantized tile values are identical. Old 4.7672 may reflect an old base/config fallback (old base/stack differs; old worktrees' binaries gone — verify old source if accessible); it is not a current control. | **Primary hypothesis; directly fixable generically** by making sparse q8 tile use the F16 config row for launch config (dense Q8 table untouched). |
| Dequant arithmetic (`dequantize_V_q8_0<half,8>` vs `dequantize_block_q8_0_f16`) | `fattn-common.cuh:395-415` computes `half2 d = __half2half2(x[ib].d); ((half2*)dst)[l0/2] = d * make_half2(qs[l0], qs[l0+1])`, reading `x[ib].qs + iqs`. Baseline row converter `convert.cu:82-92` computes `__hmul2(make_half2(qs.x,qs.y), __half2half2(d))` from the same block bytes. Same q8 scale half, same signed-int8→half, half2 multiply (commutative; verify `operator*` lowers to same `v_pk_mul_f16`/`__hmul2` in Stage-3c-0). New sparse loader `fattn-common.cuh:1139-1203` writes 16 B (`tmp` 4×half2) to same `tile_KV + i*stride_tile + k*cpy_ne`; `ne=8`, `cpy_ne=4`, `cpy_nv=8`, `j_0=0` for head256/ncols8 (`nbatch_K=128` multiple of 32) and head128 (`nbatch_K=64`); clamp `max(indices[k_VKQ_0 + min(i, i_sup - 1)], 0)` matches F16 sparse loader `:238-240` (no zero branch); padded/tail slots expected masked out. | **Expected bit-identical values in shared tile; not primary.** Verify operator/intrinsic and offsets in host ISA audit; if audit finds any difference, fix sparse-only loader exactness instead. |
| Allocation/graph layout (`can_use_quant` true skips f16 scratch) | Gate1 `can_use_quant` returns true (`fattn-tile.cu:91-97`), so `ggml_cuda_flash_attn_ext_get_alloc_size` (`fattn.cu:1208-1228`) sets `need_f16=false`; `launch_fattn` converts vs reads in-place (`fattn-common.cuh:825-899`). Graph tensor offsets/addresses can differ; no arithmetic or dispatch change, no scale/operand change. | **Not expected to alter arithmetic**, but changes buffer alignment/layout; check no alternate kernel/alignment path; low priority. |
| Measurement / nondeterministic PPL noise | Stock-vs-stream parity at ctx2304 identical `7.0939/0.53335`; both decode gates same streaming binary and identical libs. Streaming `process_logits` accumulates per-thread `local_nll` in double under a mutex at thread exit (`perplexity.cpp:109-145`) with dynamic task order; double-sum order error is ~1e-12, far below the 0.0044 PPL / ~11 nats total difference. No same-gate repeat was run at ctx12288. | **Requires repeat/reproducibility check**, but magnitude + concrete config mismatch favor deterministic arithmetic/config difference. |

**Old iter14 4.7672:** old stack/base (`fb7c8e979` era, different patched base/upstream and likely different tile config table) is not comparable; current gate0 `4.7690` vs old `4.7672` is `+0.0018` (+0.038 %) and gate1 `4.7646` vs old `-0.0026` (-0.055 %), both base-confounded. Old identical behavior is design intent only, **not evidence** that current gate1 is exact; the pre-registered criterion requires current same-binary gate0=gate1 identical. If this is real numerical divergence, acceptance is rejected until corrected and re-gated; old 4.7672 cannot excuse it.

### Stage-3c-0 — host-only source/ISA audit (implementer + reviewer, no GPU; ~15 min)

1. Confirm from `fattn-tile.cuh`/`fattn-tile.cu`/new TU that gate0 F16 sparse and gate1 q8
   sparse launch configs differ exactly as above for every eligible `(DKQ,DV,ncols2)`:
   print `get_nthreads`, `get_occupancy`, `get_nbatch_fa`, `get_nbatch_K` for F16 vs Q8
   rows; quantify `nbatch_V`.
2. Extract/disassemble candidate gfx1152 device kernels on **scratch copies** (never in-place
   objcopy): compare `flash_attn_tile<256,256,1,8,...F16,F16,...true>` vs
   `<...Q8_0,Q8_0,...true>` `.note` metadata (VGPR/SGPR/LDS, nbatch loops) and the
   dequant instructions in q8 sparse loader vs `dequantize_block_q8_0_f16` (verify
   `v_pk_mul_f16`/`__hmul2` identical; no fused/rounding difference; check `j_0`, block
   address, tail clamp); check `can_use_quant`/alloc path has no dispatch/arithmetic effect.
3. If old iter22/iter14 worktree/source is readable, inspect old A1 config selection to
   confirm whether it fell back to F16 config (explains old 4.7672); do not use old binary
   numbers as a control.
**Pass:** config mismatch is the only material arithmetic/order difference (loader value
path verified equivalent) -> implement Stage-3c-1 config-parity fix. **If audit instead
finds a loader/dequant discrepancy** (wrong intrinsic/rounding, offset, block index, clamp,
`j_0`, stride): stop and fix that sparse-only discrepancy first (do not modify dense q8
loader unless independently justified). **If no discrepancy found:** proceed to repeat
screen (below) before any speculative code change.

### Stage-3c-1 — generic config-parity fix (implementer; reviewer accepts revised diff; no GPU yet)

Make the new sparse q8 q8 tile consume the **F16 tile config row** for its config-derived
compile-time and launch values, while keeping all dense q8/q4/f16 kernels and the Q8 config
table untouched:

- In `fattn-tile.cuh`, add constexpr config-type selectors keyed on the existing
  template parameters (`use_sparse`, `type_K`, `type_V`) so only `use_sparse=true` with
  q8_0/q8_0 maps config lookups to `GGML_TYPE_F16`; use them for `__launch_bounds__`, the
  `static_assert(get_config(...) != 0)`, and `nwarps`/`nbatch_fa`/`nbatch_K` (`get_config`
  lines ~773-874). Keep the existing template signature unchanged (no dense symbol/signature
  churn); `use_sparse=false` and F16 sparse instantiations compile exactly as before.
- In new TU `template-instances/fattn-tile-sparse-quant.cu`, host launcher queries
  `get_nthreads/get_nbatch_fa(F16,F16,DKQ,DV,ncols2,cc)` (and matching kernel instantiation
  tag); predicate requires both native q8 config row and the matching F16 config row to
  exist (all current eligible heads 128/256 ncols4/8/16/32 have F16 rows; no model/shape
  constants). If Stage-3c-0 finds a loader defect, apply the corresponding sparse-only
  exact arithmetic fix instead.
- Rebuild candidate (scratch `BUILD=/tmp/opencode/iter35-build`, `OUT=/tmp/opencode/iter35-dist-fix`)
  and rebuild tool-only streaming dist against it (`/tmp/opencode/iter35-ppl-stream-dist-fix`,
  same Stage-3b patch/restore/hash procedure; candidate `iter35-dist` unchanged; new scratch
  `libggml-hip` sha recorded). Re-run Stage-2 dense device-code/address proof: dense objects
  and existing kernel symbols/addresses unchanged; only the q8 sparse kernel's config/code
  and new TU change; confirm new sparse q8 kernel config metadata equals F16 sparse kernel
  (`nwarps=4, nbatch_fa=32, nbatch_K=256`, `nbatch_V=32`, occupancy 6 for head256/ncols8).
- **Stop/replan** if dense objects/addresses/symbols change or q8/F16 sparse configs still
  differ. Reviewer must accept the revised diff and issue a new final diff verdict (old
  verdict covers the rejected diff only).

### Stage-3c-2 — tester: reproducibility screen + required exactness + re-gate

All through `bench/run.py`, one GPU owner, `gpu-first`, `MemoryMax=27G`, no
`BENCH_ALLOW_BUSY`, no CPU-heavy work; streaming tool only (never stock full-vocab PPL).
`sclk`/OOM/journal/service health checks as Stage-3b.

1. **Cheap sparse-path reproducibility screen (ctx 8192, ~6 min/arm, ~12 min pair):**
   `n_ctx=8192=32*256` and `n_kv>=8192` with `n_kv_max=2051` still satisfies the sparse gate
   (`4*2051 >8192` -> `n_gather<=4*n_kv` true), so this is a cheaper decode-shaped path test.
   Run order-reversed g0/g1 pair on the **current** candidate first if the host audit is not
   conclusive; after the fix, run on `STREAM_FIX` (if pre-fix pair shows difference, use it
   as the reproduced baseline):

```bash
STREAM_FIX=/tmp/opencode/iter35-ppl-stream-dist-fix/bin/llama-perplexity
# current-candidate baseline (before fix, optional diagnostic):
#   iter35c0-pre-ctx8192-g0 / -g1 on /tmp/opencode/iter35-ppl-stream-dist/bin/llama-perplexity
bench/run.py ppl iter35c0-ctx8192-g0 "$STREAM_FIX" \
  --ctx 8192 --batch 2048 --ub 1 --chunks 1 --kv q8_0 --dev ROCm0 \
  --env GGML_CUDA_MMVQ_FQ=2 --env LLAMA_IDX_K_RAW=1 --env GGML_CUDA_FA_SPARSE_QUANT_KV=0
bench/run.py ppl iter35c0-ctx8192-g1 "$STREAM_FIX" \
  --ctx 8192 --batch 2048 --ub 1 --chunks 1 --kv q8_0 --dev ROCm0 \
  --env GGML_CUDA_MMVQ_FQ=2 --env LLAMA_IDX_K_RAW=1 --env GGML_CUDA_FA_SPARSE_QUANT_KV=1
# repeat in reverse order (g1 then g0) to test reproducibility if either arm differs
```

Require fixed-candidate printed numeric lines identical at 4 dp and repeat-stable; if not,
stop/re-plan (config parity did not resolve; isolate loader arithmetic and/or streaming
PPL determinism before any new fix).

**Stage-3c-2 Step-1 observed result (2026-12-21) — FAIL; candidate stays REVERSE/BLOCKED.**
Tester ran only the forward pair (`g0` then `g1`, not order-balanced yet) on the fixed
candidate streaming dist; note the reviewer low finding: the fixed dist was written to
`/tmp/opencode/iter35-ppl-stream-dist` (not `-fix`), and both runs used
`/tmp/opencode/iter35-ppl-stream-dist/bin/llama-perplexity` with
`--ctx 8192 --batch 2048 --ub 1 --chunks 1 --kv q8_0 --dev ROCm0` and the common env
`GGML_CUDA_MMVQ_FQ=2 LLAMA_IDX_K_RAW=1` + gate `0|1`. Candidate `libggml-hip.so.1.3.0`
sha `6d6774cc0b48781fb1fb9fcf214c6e5784e39d8c5ff5e53ffbd16ef24c6f2cb8` on both dists,
candidate vs stream dist differ only in `libllama-perplexity-impl.so`, worktree
`tools/perplexity/perplexity.cpp` diff 0, pre/post checks clean, no OOM/service kills.

| tag | rc | elapsed | printed | raw dir |
|---|---:|---:|---|---|
| `iter35c-ctx8192-g0` | 0 | 362.3 s | `[1]7.3911,` / `PPL = 7.3911 +/- 0.29910` | `$BENCH_ROOT/results/runs/iter35c-ctx8192-g0/` |
| `iter35c-ctx8192-g1` | 0 | 343.8 s | `[1]7.3940,` / `PPL = 7.3940 +/- 0.29879` | `$BENCH_ROOT/results/runs/iter35c-ctx8192-g1/` |

**Difference 0.0029 at 4 dp (+0.039 %), not repeat-tested yet — fails the pre-registered
4-dp identity requirement.** Tester stopped before the reverse pair, Step-2 `ctx12288` and
Step-3 matrix. The `±` values are token dispersion, not run-to-run noise. Decision remains
**REVERSE/BLOCKED — not accepted/shipped**; Stage-3d below is the required diagnosis before
any further GPU matrix.

2. **Required decode-shaped exactness gate (`--ctx 12288 --batch 2048 --ub 1 --chunks 1
   --kv q8_0`) on `STREAM_FIX`, order-balanced with repeat (`g0,g1,g1,g0`):**

```bash
bench/run.py ppl iter35c0-ppl-decode-g0-r1 "$STREAM_FIX" \
  --ctx 12288 --batch 2048 --ub 1 --chunks 1 --kv q8_0 --dev ROCm0 \
  --env GGML_CUDA_MMVQ_FQ=2 --env LLAMA_IDX_K_RAW=1 --env GGML_CUDA_FA_SPARSE_QUANT_KV=0
bench/run.py ppl iter35c0-ppl-decode-g1-r1 "$STREAM_FIX" \
  --ctx 12288 --batch 2048 --ub 1 --chunks 1 --kv q8_0 --dev ROCm0 \
  --env GGML_CUDA_MMVQ_FQ=2 --env LLAMA_IDX_K_RAW=1 --env GGML_CUDA_FA_SPARSE_QUANT_KV=1
bench/run.py ppl iter35c0-ppl-decode-g1-r2 "$STREAM_FIX" \
  --ctx 12288 --batch 2048 --ub 1 --chunks 1 --kv q8_0 --dev ROCm0 \
  --env GGML_CUDA_MMVQ_FQ=2 --env LLAMA_IDX_K_RAW=1 --env GGML_CUDA_FA_SPARSE_QUANT_KV=1
bench/run.py ppl iter35c0-ppl-decode-g0-r2 "$STREAM_FIX" \
  --ctx 12288 --batch 2048 --ub 1 --chunks 1 --kv q8_0 --dev ROCm0 \
  --env GGML_CUDA_MMVQ_FQ=2 --env LLAMA_IDX_K_RAW=1 --env GGML_CUDA_FA_SPARSE_QUANT_KV=0
```

Require all four runs rc=0, no OOM/collateral service kill, scratch `libggml-hip` sha equals
new candidate, and **all printed per-chunk/PPL numeric lines identical at 4 dp across both
gates and both order positions** (gate1 expected to match gate0's current `4.7690`-class
value; not old 4.7672). Any digit drift, non-repeatability, OOM, or lib mismatch rejects the
revised candidate; stop and replan (do not accept or ship).

3. **Re-run full required quality/acceptance matrix on the revised candidate** (because the
   diff/config changed): full `FLASH_ATTN_EXT --test` both gates (expect 4719/4719),
   targeted `n_kv_max=2051` 4/4 both, null KLD `-c512 --chunks4` and Gemma KLD control
   floor, decode stream tags above, plus trace16 mechanism proof and Qwen/Gemma wall/guard/
   prefill/invalid-env/GTT arms per Stage-3 matrix (config change can alter sparse kernel
   timing). Re-derive notes/evidence; old Stage-3 evidence applies to the rejected diff and
   cannot be carried over for acceptance.

### Stage-3c accept rule

- **Pass:** Stage-3c-0/1 host proof clean (generic F16-config parity or sparse-only loader
  exactness fix; dense objects/symbols/layout unchanged; new scratch libggml sha recorded);
  fixed-candidate ctx8192 screen identical and repeat-stable; required ctx12288 streaming
  PPL **all four g0/g1 runs identical printed numeric lines at 4 dp**, rc=0, no OOM; full
  re-run matrix (tests/KLD/trace/wall/guards) satisfies (a)–(g), including unchanged
  deterministic work removal and guard band; reviewer accepts revised diff/new verdict.
  Only then accept/re-close; still not shipped before final verdict/closeout.
- **Fail:** any PPL digit difference, non-repeatability, config parity not actually
  matched, dense layout change, OOM, or re-run guard/test failure -> **REJECT/BLOCK**,
  update evidence, do not ship; re-plan. If config parity still leaves a deterministic
  difference, next isolate (host-loader ISA audit and, if needed, a targeted differential
  attention/logit run) rather than changing shapes/adding knobs.
- **Old 4.7672:** not an accept/reject control; quantify only as differing base/stack
  context (`+0.0018` gate0, `-0.0026` gate1 vs old). Current same-binary gate0=gate1 is the
  only exactness criterion.

## Stage-3d — diagnose the fixed-candidate ctx8192 mismatch (observed 2026-12-21; next Stage-3e)

**Stage-3d observed results (2026-12-21, tester; fixed candidate lib `6d6774cc…`):**
- **Stage-3d-1 repeat:** deterministic — g0 printed `[1]7.3911,` / `PPL=7.3911±0.29910` twice
  (`iter35c-ctx8192-g0`, `-g0-r2`); g1 printed `[1]7.3940,` / `PPL=7.3940±0.29879`
  twice (`-g1`, `-g1-r2`). Run-to-run nondeterminism is ruled out.
- **Stage-3d-2 fixed-candidate trace (`iter35c-trace16-g{0,1}`, rc=0, no OOM):**
  - gate0 F16/F16 sparse `flash_attn_tile<256,256,1,8,false,false,(type)1,(type)1,false,true>`
    decode **1280 calls**, LDS 21504, Scratch 40, VGPR 160, WG `(32,4,1)`, Grid
    `(32,48,2)` (= `parallel_blocks=12`); 160 prefill calls Grid `(16384,24,2)`; dense q8
    10 calls Grid `(32,32,2)`; `<true,true>` converter 2560 calls.
  - gate1 q8 sparse `flash_attn_tile<256,256,1,8,false,false,(type)8,(type)8,false,true>`
    decode **1280 calls**, LDS 21504, Scratch 52, VGPR 160, WG `(32,4,1)`, Grid
    `(32,48,2)` — **grid/workgroup/LDS/VGPR parity confirmed**; prefill 160 F16 calls Grid
    `(16384,24,2)`; `<true,true>` absent, `<false,false>` 20 calls same as gate0.
  - **Performance regression:** q8 sparse tile mean **117.3 us**, total **150.1 ms** vs
    gate0 F16 sparse **72.6 us / 92.9 ms**; pre-fix q8 (old Q8 config) was **58.5 us /
    74.8 ms**. Trace `flash_attn` class g1 160.1 ms vs g0 102.8 ms; total g1 trace 5006.1 ms
    vs g0 5131.5 ms (still 125 ms/128 tokens lower overall); median bins 40.1 vs 39.2 ms.
    The config-parity fix roughly doubled q8 tile cost (F16 config `nbatch_K=256`,
    `nbatch_V=32`, LDS 21504, spills 12/scratch52 vs old Q8 config `nbatch_K=128`,
    `nbatch_V=16`, LDS 13312, spill0).
  - **Critical limitation of this trace:** `iter35c-trace16-*` runs at depth 16K, so during
    decode `n_kv` is always `>= 16384`; it therefore verifies only the `n_kv >= 8192`
    regime and cannot see the `n_kv < 8192` selection boundary.

**Question:** is the ctx8192 `7.3911` vs `7.3940` difference a deterministic q8-sparse-kernel
effect after config parity, or same-binary run-to-run nondeterminism? No production change is
justified until the same-gate repeat answers this; no accept/ship or re-run of the full matrix
while the pre-registered identity rule fails.

**Diagnosis / narrowed causes (source audit, current candidate sha `6d6774...`):**

1. **Config parity is now real but runtime grid parity is unverified.** Post-fix q8 sparse
   kernels use the F16 RDNA rows in kernel (`fattn-common.cuh:1205-1216`,
   `fattn-tile.cuh:773-874`): head256/ncols4,8 `nthreads=128, occ=6, nbatch_fa=32,
   nbatch_K=256, nbatch_V=32`; head128/ncols4,8 `128,8,64,64,32`. Metadata matches F16 on
   LDS (`10752/12288/19200/21504`) and `max_flat_workgroup_size=128`; deltas are SGPR
   `53 vs 55` (head256/ncols8), private `40 vs 52`, spills `10 vs 12`, VGPR is equal `160`.
   Expected occupancy is **6** for head256/ncols8 from both LDS (`floor(128 KiB/21504)=6`,
   matching the iter24 46,080 B→2 blocks/WGP rule) and VGPR (`floor(512 KiB/(160*32*4))=6`);
   SGPR 53/55 round to the same wave allocation, scratch is not occupancy-limiting. With
   `nsm=4`, `Q->ne[1]=1`, `ntiles_dst=2`, `ntiles_KV=ceil(2051/32)=65`, the
   `parallel_blocks` loop (`fattn-common.cuh:1001-1028`) should pick **12** (gate0 F16 and
   gate1 q8), i.e. decode grid blocks `(1,12,2)` ↔ rocprof `Grid_Size=(32,48,2)`,
   workgroup `(32,4,1)`. **Confirmed by Stage-3d-2 fixed-candidate trace** (`iter35c-trace16-g{0,1}`):
   both gates decode Grid `(32,48,2)`, WG `(32,4,1)`, LDS 21504, VGPR 160; the old
   `iter35-trace16-*` pre-fix rows (`370e4166...`, VGPR 144, Grid Y=14) are superseded.

2. **A path difference between the failed screen depth and the traced depth was found.**
   At `ctx8192`, gate0 F16 conversion takes the **full-cache**
   `dequantize_block_q8_0_f16<need_check,false>` branch, not the row-list
   `<true,true>` branch that ran in the 16K trace. In `to_fp16_rows_cuda`
   (`convert.cu:294-313`) the row-list path is used only when
   `(n_rows+1)*nparts < nparts_all`: `ne00=K->ne[0]*K->ne[2]=512` (`nparts=ceil(512/2048)=1`),
   `n_rows=n_kv_max*n_lists=2051`, `nparts_all=ceil(512*n_kv/2048)=ceil(n_kv/4)`, so
   `2052 >= n_kv/4` is true for every sparse-active step at ctx8192 (`n_kv<=8192`; threshold
   `n_kv<=8208`), while at 16K trace `n_kv>8208` used row-list conversion (20 calls/token).
   Both kernels should write the same half values (same `v_cvt_f16_i16`+`v_pk_mul_f16`
   dequant mapping), but the old Stage-3c-0 ISA audit only extracted a row-converter
   instantiation (`convert.s` reported as `<false,true>`), not the full-cache
   `<need_check,false>` variant, which must be audited on the current object; a value
   difference there would directly move PPL. At ctx12288 gate0
   switches from full to row-list conversion mid-run at `n_kv≈8208`.

3. **Remaining in-kernel arithmetic candidates are narrow but not yet excluded.**
   `dequantize_V_q8_0<half,8>` (`fattn-common.cuh:394-426`) and the converter both use
   `v_cvt_f16_i16` + `v_pk_mul_f16`; the sparse loader (`:1135-1203`) mirrors F16 sparse
   indexing/clamp (`min(i,i_sup-1)`, `max(...,0)`), chunk geometry, tile strides and both
   `oob_check` values; eligible configs have `nbatch_K` a multiple of 32 so `j_0=0`. KQ
   accumulation is explicit `v_dot2_f32_f16` volatile asm; VKQ uses `v_pk_fma_f16` in both
   kernels; config parity fixes the loop count/order (`nbatch_K=256`, `nbatch_V=32`) and
   there is no `-ffast-math`/`-ffp-contract` in `compile_commands.json`. Spills (10→12) are
   value-preserving. Therefore either the two kernels still differ in some compiled
   arithmetic/ordering detail (check the **current post-fix** disassembly, not pre-fix
   `sparse-q8.cu.o.s`), or the cause is outside the tile arithmetic.

4. **Graph-layout side effect of skipping the f16 scratch.** With gate1,
   `can_use_quant` returns true (`fattn-tile.cu:81-102`), so
   `ggml_cuda_flash_attn_ext_get_alloc_size` (`fattn.cu:1192-1229`) omits the f16 row
   scratch: at ctx8192 that is `2 × 512 × n_kv × 2 B × 10 layers ≈ 160 MiB` less graph
   allocation (at ctx12288 ≈240 MiB); tensor addresses/offsets after each KQV tensor shift.
   CUDA buffer/tensor alignment is 128 B (`ggml-cuda.cu:1424`, VMM alloc `:724`), so
   `%16/%64/%128` alignment-class checks are expected unchanged, but any address-, size- or
   graph-plan-dependent dispatch must be ruled out; this is the leading non-kernel
   alternative explanation if isolated q8 sparse op outputs are bit-identical.

5. **Actual nondeterminism candidates in the decode graph.** HIP build has no
   `GGML_CUDA_USE_CUB` (`common.cuh:110-112`; absent from `compile_commands.json`), so MoE
   `ggml_argsort_top_k` (`llama-graph.cpp:2552`) uses `GGML_OP_ARGSORT` → bitonic
   (`argsort.cu:268-308`, deterministic), not `top_k_radix`. QSA indexer uses
   `ggml_top_k` (`qwen4exp.cpp:1152`) → with `ncols<=1024` bitonic, but once
   `n_pool>1024` (QSA `kpool=4`, `n_sel=2051`; `n_pool` is padded to 64 and crosses
   1024 at ~4K tokens, i.e. inside the sparse-active region at ctx8192) `ggml_cuda_op_top_k`
   uses `top_k_radix_cuda` (`top-k.cu:322-378`) whose
   `top_k_radix_gather` writes strictly-greater picks via
   `atomicAdd(&state->greater_count,1)` (`:206-211`), i.e. **arbitrary output order**.
   However `fused_kv_rows` is disabled on this host (run logs lines 31-32:
   "Flash Attention over K/V rows ... set to disabled"), so `sel_group=0` and Qwen4 uses
   the n_kv-wide mask path; the selected set from radix top-k is deterministic
   (integer histogram counts, column-order tie fill), and `ggml_top_k_mask`
   (`top-k-mask.cu:56-80`) writes each selected cell independently, so order should not
   reach arithmetic. Verify `fused_top_k_mask` is enabled in these logs and that no
   order-sensitive consumer exists. No other GPU atomic is reachable in decode
   (`count-equal`/`internal-ops`/`quantize` unused; `allreduce` unused). Streaming
   `process_logits` accumulates per-thread doubles and joins them under a mutex
   (`perplexity.cpp:109-145`); the thread-order double rounding is ~1e-12 nats, far below
   the ~3 nats total that 0.0029 PPL corresponds to. So source analysis does **not**
   identify a deterministic arithmetic difference, but same-gate repeat is mandatory.

**Stage-3d-0 — host-only audit (no GPU; ~10–15 min; implementer or planner-review):**
- Verify candidate artifacts/shas unchanged (`iter35-dist` & stream dist libggml
  `6d6774cc...`; worktree `d830ee1d3`, 6-file diff + new TU); never edit the worktree in
  this diagnostic step.
- On a scratch copy of the **current** build object dir (`/tmp/opencode/iter35-build`;
  object `template-instances/fattn-tile-sparse-quant.cu.o`, and baseline F16 sparse
  kernel `fattn-tile.cu.o`), extract gfx1152 kernel `.text`/metadata and compare
  `flash_attn_tile<256,256,1,8,false,false,Q8_0,Q8_0,false,true>` vs the F16 sparse
  sibling: exact counts/order of `v_dot2_f32_f16`, `v_pk_fma_f16` vs
  `v_pk_mul_f16`/`v_pk_add_f16`, dequant `v_cvt_f16_i16`/`v_pk_mul_f16`, loop structure,
  and metadata (expect identical arithmetic skeleton except loader/dequant). Compare
  both `convert.cu` converter instantiations `<need_check,true>` (row-list) and
  `<need_check,false>` (full, ctx8192 path) against the sparse loader.
- Recompute occupancy/parallel_blocks from the current metadata (LDS/VGPR/SGPR rounding)
  and the expected decode grid; also confirm `get_best_fattn_kernel` selects TILE for both
  gates (`fattn.cu:1060/1140`) and the new launcher queries F16 config values
  (`fattn-tile-sparse-quant.cu:49-184`).
- Audit `to_fp16_rows_cuda` full vs row-list branches for value equivalence on the
  permuted K/V view (`ne00=512`, token-major layout, `nb11` token stride, `nb12` head
  stride) and record the depth-dependent branch switch above.
- Confirm allocation/alignment: `get_alignment=128`, tensor addresses remain 128-aligned
  when scratch is omitted; list any dispatch heuristic in the decode path whose result can
  depend on addresses or allocation size (git grep checks in `ggml-cuda.cu`, `norm.cu`,
  `getrows.cu`, `mmq*.cu`, `fusion.cu`, `top-k-mask.cu`).
- Confirm nondeterminism audit above from current run log (grep for info lines omitted at
  warning level; optionally a `--verbose` 1-token load is not needed), `top_k`/`argsort`
  paths, and reachable atomics.
- **Stop/rule:** if audit finds a concrete deterministic defect (e.g., full-vs-row
  conversion mismatch, wrong head/token stride for an eligible config, differing
  FMA/rounding, wrong occupancy driver), write it up and go directly to a sparse-only fix
  per Stage-3d-3 rules (no GPU matrix until fixed). If no defect is found, proceed to
  3d-1 immediately.

**Stage-3d-1 — same-gate repeat screen at ctx8192 (tester; 2 runs ≈12 min; cheapest
decisive test):** use the existing fixed streaming binary
`/tmp/opencode/iter35-ppl-stream-dist/bin/llama-perplexity`, same args as Step 1, under
`bench/run.py`, one GPU owner, `gpu-first`, `MemoryMax=27G`, no build/CPU-heavy work,
pre/post checks and journal/OOM/service checks as Stage-3c-2. Complete the reverse pair
(two runs, order `g1` then `g0`; total bracket `g0,g1,g1,g0`):

```bash
STREAM=/tmp/opencode/iter35-ppl-stream-dist/bin/llama-perplexity
bench/run.py ppl iter35c-ctx8192-g1-r2 "$STREAM" \
  --ctx 8192 --batch 2048 --ub 1 --chunks 1 --kv q8_0 --dev ROCm0 \
  --env GGML_CUDA_MMVQ_FQ=2 --env LLAMA_IDX_K_RAW=1 --env GGML_CUDA_FA_SPARSE_QUANT_KV=1
bench/run.py ppl iter35c-ctx8192-g0-r2 "$STREAM" \
  --ctx 8192 --batch 2048 --ub 1 --chunks 1 --kv q8_0 --dev ROCm0 \
  --env GGML_CUDA_MMVQ_FQ=2 --env LLAMA_IDX_K_RAW=1 --env GGML_CUDA_FA_SPARSE_QUANT_KV=0
```

- **Repeat-stable per gate** (g0-r2 `[1]7.3911,`/`PPL=7.3911±0.29910`; g1-r2
  `[1]7.3940,`/`PPL=7.3940±0.29879`) → deterministic difference confirmed; continue to
  3d-2 (do not start Step-2 ctx12288 or the matrix yet).
- **Either gate changes digits** (including cross-swapping or both becoming equal) →
  run-to-run nondeterminism in the same-binary control; the pre-registered identity
  criterion is not met and this is not a candidate arithmetic defect. Stop/re-plan: record
  raw logs; inspect nondeterminism source/owner decision on the gate; do not patch the
  candidate kernel for it.
- **OOM/kill/SHA mismatch** → stop/report, no retry.

**Stage-3d-2 — fixed-candidate launch/grid parity trace (tester; ~3 min GPU; only if 3d-1
repeat-stable):** run `bench/run.py p` on the fixed candidate `iter35-dist` for both gates
at 16K (`llama-bench 16384 --pp 0 --tg 128 --dev ROCm0 --kv q8_0`, common env gates
`MMVQ_FQ=2 LLAMA_IDX_K_RAW=1` + `GGML_CUDA_FA_SPARSE_QUANT_KV=0|1`; tags
`iter35d-trace16-g{0,1}`). Confirm:
- gate1 q8 sparse decode rows: kernel
  `flash_attn_tile<256,256,1,8,false,false,Q8_0,Q8_0,false,true>`, workgroup `(32,4,1)`,
  `Grid_Size=(32,48,2)` (= blocks `(1,12,2)`, i.e. `parallel_blocks=12`), LDS `21504`,
  VGPR `160`, scratch `52`; no `dequantize_block_q8_0_f16<true,true>` calls;
- gate0 F16 sparse decode rows have the same decode grid `(32,48,2)`/workgroup/LDS/VGPR
  (ignore prefill/ubatch rows where `blocks.y=6`); gate0 shows the row-list converter at
  16K (20 calls/token), consistent with the depth-dependent branch in diagnosis 2;
- if grid/VGPR/LDS differ (e.g. `Grid_Size_Y=56`/`parallel_blocks=14`, or occupancy not
  equal), launch parity is not actually achieved: fix **only** the sparse launcher/occupancy
  computation to match the F16 sparse grid/resource occupancy (no dense loader/config/table
  change), rebuild, and re-trace before any arithmetic probe.

**Stage-3d-3 — isolate arithmetic vs graph-layout (probe-only, not committed; only if
3d-1 deterministic and 3d-2 grid parity holds):**
- Run a probe-only bitwise differential of the single sparse attention op on the fixed
  candidate: fixed shape `(hsk=256,hsv=256,nh=2,nr23=[8,1],kv=16384,nb=1,n_kv_max=2051)`
  (plus `kv=8192`), fixed q8_0 K/V and F16 mask with deterministic inputs; execute gate0
  and gate1 in separate processes (env is cached at load; same binary) and compare output
  bytes/ULP. Keep the probe under `/tmp/opencode/...`; it is diagnostic only, never
  evidence.
- **If outputs differ:** first check whether the differing stage is the q8 dequant value
  vs converter (compare `dequantize_V_q8_0<half,8>` and both `dequantize_block_q8_0_f16`
  variant outputs on the same blocks) and whether any eligible-config loader index/stride
  is wrong; then compare KQ/VKQ instruction order/FMA contraction in the fixed objects
  against the F16 kernel. Propose a **sparse-only** fix in the q8 loader/kernel/config
  (exactness only; no dense table/loader change, no shape/head/model constants), rebuild,
  and re-verify.
- **If the isolated op outputs are bit-identical** (and grid parity held), the mismatch is
  outside that kernel: compare gate0/gate1 decode kernel traces (`run.py p` or `op` traces)
  for any kernel/grid/launch-list difference beyond the 20 removed conversions (check
  alignment/address-dependent dispatch and graph allocation layout). A sparse-only remedy
  must preserve the baseline graph layout/alignment if that is the cause (or explain and
  fix the changed dispatch without hardening a shape); if no sparse-only cause can be
  isolated, stop and re-plan.
- **Pass/stop:** only an identified, source-level sparse-only defect plus a fixed rebuild
  justifies re-running the matrix. If both isolated-op outputs and kernel lists are
  identical, stop and re-plan — do not add loader variants or waive the exactness rule.

**Stage-3d-4 — re-verification after any fix (tester; only after implementer/reviewer
accepts the sparse-only change and rebuild):** rebuild candidate + tool-only streaming dist
(record new lib shas; dense device/layout proof unchanged); run the ctx8192
order-balanced 4-run bracket `g0,g1,g1,g0` (or existing r1 + reverse pair) and require all
four printed numeric lines identical at 4 dp; then run the required `ctx12288` four-run
`g0,g1,g1,g0` streaming exactness gate (all identical at 4 dp, rc=0, no OOM/service kill);
only then run the full Stage-3c-2 Step-3 matrix (both-gate FLASH_ATTN_EXT tests, targeted
op, null/Gemma KLD, trace16 work-removal, Qwen/Gemma wall/guards/prefill, invalid-env/GTT)
and obtain a new reviewer verdict. Until then the candidate remains REVERSE/BLOCKED; no
partial matrix claim, no shipping.

**Stage-3e — dispatch-selection mismatch found; fix gate1 parity and decide config revert (2026-12-21, updated 02:12; candidate stays REVERSE/BLOCKED)**

**Root cause found by source audit (no GPU needed to confirm the code path):** gate1
changes the **kernel selected** over a depth range where gate0 baseline does not use the
sparse tile. `ggml_cuda_get_best_fattn_kernel` (`fattn.cu:1059-1062`) early-returns
`BEST_FATTN_KERNEL_TILE` for any RDNA3/3.5 case where `tile_shall_use_quant(cc, dst)` is true.
For gate1, that calls `tile_can_use_quant` → `ggml_cuda_flash_attn_ext_tile_sparse_quant`
(`template-instances/fattn-tile-sparse-quant.cu:49-115`), which returns true as soon as
`shall_use_sparse` is true and the ncols/config checks pass — it **omits the baseline
gate0 selection conditions** of the later HIP path (`fattn.cu:1126-1143`), in particular:

```c++
// fattn.cu:1126-1143 (gate0 path for quantized decode):
const bool quantized_kv = ...;
const bool fast_convert = ggml_is_contiguously_allocated(K) && ggml_is_contiguously_allocated(V) &&
    (!GGML_CUDA_CC_IS_RDNA(cc) || n_kv >= 8192);
const int gqa_tile_min = !RDNA3_5 ? 12 : tile_decode_env >= 0 ? tile_decode_env : 8;
if (tile_kernel != NONE && gqa_opt_applies && gqa_ratio % 2 == 0 &&
    (!quantized_kv || Q->ne[1] > 2 || (gqa_ratio >= gqa_tile_min && fast_convert)) &&
    ggml_cuda_flash_attn_ext_tile_shall_use_sparse(cc, dst, Q->ne[0], V->ne[0]))
    return BEST_FATTN_KERNEL_TILE;
```

Consequences at the required streaming shapes (verified source path):
- `K->ne[1]` is the **padded** KV length (`n_kv = max(256, pad(used_max_p1,256))`;
  `llama-kv-cache.cpp:1316-1329`) and is constant per-step in 256-cell increments.
- On `--ctx 8192` / `--ctx 12288`, `shall_use_sparse` becomes true once `n_kv >=
  2*n_kv_max` (`n_kv_max=n_sel` grows to 2051; padded `n_kv` reaches **4352** around
  token ~4096; exact transition must be confirmed from `n_sel`/`n_kv` in host audit).
- For `n_kv` in `[~4352, 7936]`:
  - **gate1** returns early at `fattn.cu:1062` via the predicate → runs the **q8 sparse
    TILE kernel**;
  - **gate0** has `fast_convert == false` (`n_kv < 8192`), so line 1060 is false, line 1140
    is false, and `can_use_vector_kernel` (`:1176-1188`) returns **`BEST_FATTN_KERNEL_VEC`**
    for quantized decode (`Q->ne[1] <= 2`).
  Different algorithms over thousands of tokens → deterministic PPL difference of the
  observed size, **independent of tile config/arithmetic**. At `n_kv >= 8192`, gate0 takes
  the F16 sparse TILE (`:1140`) and gate1 takes the q8 sparse TILE (`:1060`); after
  Stage-3c config parity they now have identical grid/resource/config, which the 16K-depth
  trace verified — but that trace only exercises `n_kv >= 16384`, so it never saw the
  `[4352, 7936]` selection range. This also explains why config parity did not change the
  PPL mismatch and why the target `n_kv_max=2051, kv=16384` op tests (all of which run
  `n_kv >= 8192`) passed.
- Predicate differences also miss `gqa_tile_min` (GQA4 with `Q->ne[1]<=2` is eligible for
  gate1's ncols2=4 but baseline line 1140 requires `gqa_ratio >= 8` on RDNA3.5) and
  `gqa_opt_applies`/contiguity/is-allocated checks. The predicate fix must make gate1's
  sparse-q8 eligibility **exactly equal** to the baseline path's "gate0 would choose the
  sparse tile" condition, not just add `n_kv >= 8192` ad hoc.

**Config-parity fate (recommendation):** revert the Stage-3c config-parity fix from the
production candidate; it did not address the deterministic PPL difference and made the q8
sparse tile ~2× slower (117.3 us vs pre-fix Q8-config 58.5 us; LDS 21504 vs 13312,
scratch 52 vs 0 spill). However, do **not** simply revert to Q8 config without a parallel
fix: the old Q8-kernel resources gave actual occupancy 7 vs F16 sparse occupancy 6, hence
`parallel_blocks=14` vs 12 and different split-K/combine grouping (still deterministic
PPL drift at `n_kv>=8192`). With Q8 config retained, add a **sparse-only launch parity
override** so the sparse q8 launcher selects the same `parallel_blocks` as gate0's F16
sparse kernel: pass `max_blocks_per_sm` override = F16 config-table occupancy
(`ggml_cuda_fattn_tile_get_occupancy(F16,F16,DKQ,DV,ncols)`; 6 for head256/ncols4,8 and 8
for head128/ncols4,8 on RDNA3.5, where this matches the measured actual F16 occupancy) into
`launch_fattn`, keeping the fast Q8-config kernel body (`nbatch_K=128`, `nbatch_V=16`,
LDS 13312, no spills). Source check first: Q8 vs F16 config split order for KQ/VKQ is the
same ascending row order (`k_KQ_0` 0,128 vs 0; `k0+k1` 0..15,16..31 vs 0..31), so with
equal `parallel_blocks` the arithmetic grouping should match; verify in host/ISA audit and
one GPU screen. Dense kernels/config table remain untouched; no model/shape constants.

**Stage-3e-1 — host-only audit (no GPU; ~10 min; implementer):**
1. Confirm the dispatch range above in source and record exact `n_kv`/`n_sel` transition
   for `--ctx 8192`/`--ctx 12288` (padded 256 steps; expected gate1 TILE starts `n_kv=4352`,
   gate0 VEC until `n_kv=8192`). Confirm `tile_can_use_quant`/`tile_shall_use_quant`
   call chain (`fattn.cu:1059-1062`, `fattn-tile.cu:81-102`, `:142-154`) and that gate0
   `best_fattn_kernel` for `n_kv in [4352,7936]` is VEC (`:1176-1188`) while gate1 is
   TILE (`:1060`).
2. Compare old iter14 A1 loader/config intent (plan/evidence; if old source readable) with
   the current new sparse specialization; check full-cache `<false,false>` converter vs
   row-list `<true,true>` and loader arithmetic only as a secondary audit (not the primary
   cause now); verify `dequantize_block_q8_0_f16<false,false>` vs sparse loader mapping for
   completeness and record any residual difference.
3. Verify the config-revert arithmetic claim: Q8 config vs F16 config KQ (`nbatch_K`
   128/256) and VKQ (`nbatch_V` 16/32) accumulation order is the same ascending sequence;
   verify `parallel_blocks` formula with Q8 kernel resources gives 14 without override and
   12 with override = gate0; verify F16 table occupancy = actual measured gate0 occupancy
   for all four eligible kernels, and that override affects only sparse q8 launcher.
   If this source proof fails, do not revert config; proceed with predicate-only fix and
   keep F16 config until a separate sparse perf fix exists.
4. Pass/stop: source proof of gate1 selection parity holds → implement 3e-2. If it finds a
   different selection path/condition that must also be matched, include it in predicate;
   if exact parity cannot be expressed without touching `fattn.cu`/dense device code,
   stop and re-plan (do not waive dense device proof).

**Stage-3e-2 — implementer: single candidate rebuild with predicate parity + config
revert/occupancy override (host build ~10–15 min; reviewer accepts revised diff before GPU):**
- In `template-instances/fattn-tile-sparse-quant.cu`, tighten the predicate to exactly
  mirror gate0's sparse-TILE selection for quantized decode: `K/V` contiguity,
  `(!RDNA || n_kv >= 8192)` (gate only RDNA3.5), `gqa_opt_applies` conditions (including
  `gqa_ratio >= gqa_tile_min` with same `GGML_CUDA_FA_TILE_DECODE` env/default 8 logic,
  mask/max_bias/alignment checks and `gqa_ratio % 2 == 0`), plus existing `Q->ne[1] <= 2`,
  logit_softcap 0, type/head/config/`shall_use_sparse` checks. Keep `fattn.cu` untouched
  (host predicate in new TU; no dense device/host symbol churn).
- Revert Stage-3c F16-config selectors/`fattn-tile.cuh` changes and new-TU launcher config
  query to the Q8 config row (`ggml_cuda_fattn_tile_get_nthreads/…(Q8_0,Q8_0)`); retain
  required config-row existence checks (Q8 + F16/AMD rows used by baseline sparse tile).
- Add a sparse-only `max_blocks_per_sm` override path in `launch_fattn` (default 0 =
  unchanged for every existing caller/dense path), used only by the new sparse quant
  launcher with `ggml_cuda_fattn_tile_get_occupancy(F16,F16,DKQ,DV,ncols)` so
  `parallel_blocks` matches gate0 (12 for head256/ncols8 decode). No dense loader/config
  table changes.
- Build candidate + tool-only streaming dist in scratch (`iter35e-dist`,
  `iter35e-ppl-stream-dist`), record new `libggml-hip` sha, check dense device objects/
  symbols/address proof unchanged vs baseline (as Stage-2; re-run `convert` object checks),
  reviewer accepts revised diff. If reviewer requires split arms, build predicate-only
  first; time cost +~25 min (see time budget).

**Stage-3e-3 — cheapest decisive GPU screen (tester; ONE gate1 run ~6 min):**
Gate0 behavior is unchanged by the predicate (gate0 takes the same baseline path; g0
`7.3911` already repeated twice), so screen only gate1 on the rebuilt streaming dist:

```bash
STREAM=/tmp/opencode/iter35e-ppl-stream-dist/bin/llama-perplexity
bench/run.py ppl iter35e-ctx8192-g1 "$STREAM" \
  --ctx 8192 --batch 2048 --ub 1 --chunks 1 --kv q8_0 --dev ROCm0 \
  --env GGML_CUDA_MMVQ_FQ=2 --env LLAMA_IDX_K_RAW=1 --env GGML_CUDA_FA_SPARSE_QUANT_KV=1
```

- **Pass:** prints `[1]7.3911,` / `PPL = 7.3911 +/- 0.29910` identical at 4 dp to the
  repeated gate0 control → dispatch mismatch confirmed and exactness restored on this
  candidate. Proceed to 3e-4 formal gates.
- **Fail with old `7.3940` unchanged:** predicate did not change gate1 selection (wrong
  dist/sha, another early TILE path, or a condition still true in `[4352,7936]`); stop,
  host-audit, rebuild; no further GPU until fixed.
- **Fail with a different value:** selection parity fixed but arithmetic/loader or
  parallel_blocks/occupancy override differs; do not run more matrix. Fallback A: rebuild
  predicate-only with current F16 config and run this same 6-min gate1 screen (isolates
  whether config revert caused it). If still non-identical, do Stage-3d-3 arithmetic
  isolation: (i) probe-only force-row-list converter g0 at ctx8192 (env probe in
  `dequantize_block_q8_0_f16_rows_cuda`, one ~6 min run compare to 7.3911/7.3940);
  (ii) compare fixed-object dequant/KQ/VKQ instruction sequences and `parallel_blocks`;
  fix only the sparse loader/launcher. If fallback F16-config predicate-only screen passes,
  keep F16 config as exact candidate; test config perf recovery only after exactness
  acceptance or as separate arm if time permits.
- Also confirm new candidate `libggml-hip` sha recorded and no OOM/kill/SHA mismatch.

**Stage-3e-4 — formal exactness + re-verification (original plan; for final Stage-3e superseded by Owner-approved reduced matrix below):**
1. **Trace16 mechanism/perf check** (`iter35e-trace16-g{0,1}`, ~3 min): verify both gates
   sparse tile count 1280, grid `(32,48,2)`, Q8-config metadata restored (`LDS 13312`,
   metadata VGPR 138 / trace VGPR 144, scratch 0; expected), and q8 sparse tile mean back
   near pre-fix (~58.5 us, well below 117.3; require i.e. <75 us / net trace work-removal
   positive per R4). If tile timing does not recover or R4 fails, record and re-plan (do not
   accept slowdown).
2. **ctx8192 same-binary bracket** `g0,g1,g1,g0` (~24 min; 4 runs):
   - g0 `…=0`, g1 `…=1` with `--ctx 8192 --batch 2048 --ub 1 --chunks 1 --kv q8_0`;
   - require all four printed numeric lines identical at 4 dp, rc=0, no OOM/service kills.
3. **Required ctx12288 exactness** `g0,g1,g1,g0` (~4×9 min ≈36 min): all four printed
   lines identical at 4 dp, rc=0, no OOM/service kills, lib sha unchanged. (At ctx12288
   gate1 TILE now only from `n_kv>=8192`, matching gate0; both use sparse tile for last
   ~4352 tokens; row-list conversion path exercised for `n_kv>=8448`.)
4. **Full Stage-3c-2 Step-3 matrix** only after 2–3 pass: both-gate `FLASH_ATTN_EXT --test`
   (expect 4719/4719), targeted `n_kv_max=2051` 4/4, null+Gemma KLD control floor, trace16
   work removal, Qwen wall/guards d8/d16/d64, Gemma q8 64K/128K vs baseline and gate1/gate0,
   Gemma f16, prefill guards, invalid-env/GTT; reviewer verdict. Any guard regression
   (`< -3.0 %` block mean) rejects; inside ±3 % unresolved.

**Time budget (original 02:12 plan; superseded for final Stage-3e by the owner-approved
reduced matrix cutoff 11:30 below):** 3e-1 host ~10 min; 3e-2 build+review
~15 min; 3e-3 screen ~6 min → ~03:00 if clean; 3e-4 trace 3 min + ctx8192 24 min +
ctx12288 36 min → ~04:05; full matrix ~2.5–3.5 h is tight against 06:30. If predicate+
config screen not passed by ~04:00, or full matrix cannot finish by 06:30, stop/report
blocked (no partial acceptance). If reviewer requests split predicate/config arms, +~25 min
and drop optional diagnostics; prioritize the mandatory exactness gates over full wall matrix.
**Expected gain after 3e:** restores the pre-fix q8 sparse tile speed (~58.5 us vs current
117.3 us, ~2×) while removing the 20 conversion kernels/token; wall-clock guards and
deterministic work-removal evidence still govern accept per Stage-3 (a)–(g).

### Owner-approved reduced Stage-3e-4 re-gate matrix (2026-12-21; supersedes earlier full re-run requirement for final Stage-3e)

**Owner directive (2026-12-21).** For the final Stage-3e candidate, the earlier full
Stage-3c-2 Step-3 re-run requirement is **superseded** by this reduced matrix. Rationale:
the final Stage-3e change is sparse-only (dispatch-selection predicate parity + Q8 config
revert + sparse launcher `parallel_blocks` parity); dense gfx1152 device ELFs/disassembly/
metadata remain **28/28 identical** to the baseline proof and the baseline `.hip_fatbin`
remains an exact byte prefix, so long dense Gemma deep-fill guards and prefill/f16 guards
are waived for this final fix. Prior old-lib evidence is **not** quoted as final; the dense
device proof substitutes only for the waived cells, and all required reduced cells below
must be fresh on the final candidate library. Hard stop is **11:30** (supersedes 06:30 for
this final re-gate).

**Candidate/dist precondition (host, before GPU):** final candidate `libggml-hip.so.1.3.0`
sha **`148c6cbff1979ccadca6afb0e127d9e472088c510a1899f05952de20a15f7e16`** (or the recorded
rebuilt sha if the final build differs; record pre/post); streaming dist verified to differ
from candidate dist only in `libllama-perplexity-impl.so`, tool source restored
(`git diff -- tools/perplexity/perplexity.cpp` empty), candidate worktree/dense device
evidence recorded, `gpu-first`, `MemoryMax=27G`, one GPU owner (`tester`), `BENCH_ALLOW_BUSY`
never set, no build/CPU-heavy work during runs, all tags fresh `iter35f-*`.

1. **Exactness (primary; streaming tool only, never stock full-vocab PPL):**
   - `iter35f-ctx8192-g0` and `iter35f-ctx8192-g1` on the final streaming binary:
     `--ctx 8192 --batch 2048 --ub 1 --chunks 1 --kv q8_0 --dev ROCm0`, common env
     `GGML_CUDA_MMVQ_FQ=2 LLAMA_IDX_K_RAW=1` + gate `0|1`. Expected gate0 control
     `[1]7.3911,` / `PPL = 7.3911 +/- 0.29910`; gate0 same final lib and gate1 must both
     print identical numeric lines at 4 dp and match the control. If either differs from
     the control or from each other: **stop/reject** (do not proceed to matrix/accept).
   - `iter35f-ctx12288-g0` and `iter35f-ctx12288-g1`: same flags with `--ctx 12288`; one
     order-balanced gate0/gate1 pair (single pair under this owner reduction; reverse pair
     optional if exact and time allows; repeat only on mismatch or timing-boundary
     nondeterminism signal). Require both rc=0, no OOM/service kill, identical printed
     per-chunk/PPL numeric lines at 4 dp across both gates.
2. **Trace16 both gates fixed candidate:** `iter35f-trace16-g{0,1}` via
   `bench/run.py p ... 16384 --pp 0 --tg 128 --dev ROCm0 --kv q8_0` with common env + gate.
   Require mechanism evidence: 20 per-token sparse-row `dequantize_block_q8_0_f16`
   conversions gone, q8 sparse tile present (`flash_attn_tile<256,256,1,8,...,Q8_0,Q8_0,false,true>`),
   kernels/token down ~20/token, q8 tile **fast near pre-fix ~58 µs / LDS 13312** (not the
   117 µs / LDS 21504 config-parity regression); record raw trace metadata/headers/calls.
3. **Correctness tests:** full `FLASH_ATTN_EXT --test` both gates
   (`iter35f-op-fa-test-g{0,1}`, record pass counts incl. new head128 case; expect all
   pass, prior 4719/4719) and targeted `--case n_kv_max=2051` both gates
   (`iter35f-op-q8-sparse-g{0,1}`, record pass counts incl. new head128 case; expect 4/4
   plus new cases).
4. **Quality controls:** null KLD `-c 512 --chunks 4 --kv q8_0` on both gates
   (`iter35f-kld-null-g{0,1}`) and Gemma E4B KLD on both gates
   (`iter35f-gemma-kld-g{0,1}` with `BENCH_MODEL=<gemma model>`) at their same-binary
   control floors (null mean ~-9e-6/0, max ≤~4.3e-5, top-p 100 %; Gemma mean -0.000000,
   max ≤~0.000051, top-p 100 %).
5. **Qwen wall brackets:** `iter35f-qwen-g{0,1}-d16k-r{1,2}` (headline 16K) and
   `iter35f-qwen-g{0,1}-d64k-r{1,2}` (co-primary 64K), same-binary order-balanced
   `g0-r1,g1-r1,g1-r2,g0-r2`, `--pp 0 --tg 128 --kv q8_0 --reps 5`; use the single
   wall rule (bracketed block mean `< -3.0 %` rejects; inside ±3.0 % unresolved, never
   rejects). Optional 8K shallow only if time permits.
6. **Guard spot:** Gemma q8 candidate gate0 vs baseline `build-igpu/bin/llama-bench`
   `b pair` at **64K only** (`iter35f-gemma-q8-g0-vs-base-d64k`, ~13 min, `A,B,B,A`) and
   Gemma same-binary gate0/gate1 **16K bracket** (`iter35f-gemma-q8-g{0,1}-d16k-r{1,2}`,
   ~4 min, `g0-r1,g1-r1,g1-r2,g0-r2`); same ±3 % / −3 % block-mean rule. **Waived** for
   final Stage-3e by dense device proof: Gemma 128K baseline/same-binary, Gemma 64K
   same-binary, Gemma f16 64K, and pp2048 prefill guards (decode-only gate; 28/28 dense
   device ELFs/disassembly/metadata + `.hip_fatbin` prefix proof). Invalid-env quick probes
   optional if time; GTT optional (no capacity claim).
7. **Priority and cutoff:** execute in order — host rebuild/dist/SHA check, exactness cell 1,
   trace16 (2), tests (3), KLD (4), Qwen 16K then 64K (5), guard spot (6). Stop cleanly at
   **11:30** with raw `summary.tsv`/logs preserved; any unrun reduced cells are documented
   as pending for the next window. Acceptance only after **all required reduced cells**
   complete successfully plus reviewer acceptance/final verdict; no partial acceptance;
   old-lib evidence remains tied to the old libs and cannot be substituted for fresh cells.
8. **Record explicitly in evidence/verdict:** the owner-approved reduction and every waived
   cell, the dense 28/28 device-code/metadata/fatbin-prefix proof that substitutes for
   waived long dense/prefill/f16 guards, final candidate/stream SHAs, and all fresh
   `iter35f-*` tag results or pending cut-off status.

### Stage-3e-4 final results and decision (2026-12-21) — **FINAL ACCEPT**

**Decision: ACCEPT the final Stage-3e sparse-q8 sparse-tile patch** under the owner-approved
Path-2 deterministic work-removal amendment and the owner-approved reduced Stage-3e-4
re-gate matrix. Reviewer accepted the revised diff (`TUNING-VERDICT-iter35.md`); all required
reduced cells are complete on the final library, including the revived Gemma 64K guard spot.
Accepted artifact: diff `/tmp/opencode/iter35.diff`, sha256
**`452f16bdfd9911a8150525dd8055d060f41a9971359d0e29803b57616871d25c`** (6 files, +339/−3,
including the new untracked TU `ggml/src/ggml-cuda/template-instances/fattn-tile-sparse-quant.cu`),
branch `iter35-gemma-recovery` at base `d830ee1d3`; final candidate
`libggml-hip.so.1.3.0` sha
**`148c6cbff1979ccadca6afb0e127d9e472088c510a1899f05952de20a15f7e16`**; stream dist differs
from candidate dist only in `libllama-perplexity-impl.so`; tool source restored.

**Final evidence reconciled (`TUNING-EVIDENCE-iter35.md` Stage-3e-4, all fresh `iter35f-*`):**
- **Exactness (primary):** ctx8192 gate0 and gate1 both `[1]7.3911,` / `7.3911 ± 0.29910`;
  ctx12288 gate0 and gate1 both `[1]4.7690,` / `4.7690 ± 0.14651`; all rc=0, 4-dp identical,
  no OOM/service kills, library sha unchanged. (`ctx12288` reverse repeat was optional under
  the reduced matrix and not run.)
- **Deterministic work removal (trace16 both gates):** gate1 q8 sparse tile
  `flash_attn_tile<256,256,1,8,false,false,Q8_0,Q8_0,false,true>` 1280 decode calls, mean
  **61.5 µs** / total 78.8 ms, LDS **13312**, trace VGPR 144, scratch 0, WG `(32,4,1)`,
  Grid `(32,48,2)`; gate0 F16 sparse 1280 calls mean 71.4 µs / 91.4 ms, LDS 21504;
  `dequantize_block_q8_0_f16<true,true>` **2560 calls gate0 → absent gate1**; total
  kernels **243,277 → 240,717 (−2560 = −20 kernels/token)**; traced total **5218.8 →
  5088.2 ms**; bin median **39.3 → 38.6 ms**. Removed conversion work (`mean 54.9 µs ×
  2560 ≈ 140.6 ms` per 128-token trace) exceeds added tile cost (q8 tile is faster than
  F16 here) → R4 passes; q8 tile recovered near pre-fix ~58.5 µs, not the 117 µs
  config-parity regression.
- **Correctness/KLD:** full `FLASH_ATTN_EXT --test` **4721/4721 both gates** (includes new
  head128 deep q8 cases; 3/3 backends); targeted `n_kv_max=2051` **6/6 both gates**; null
  KLD mean `-0.000009`, max `0.000001`, top-p 100 % both gates; Gemma E4B KLD mean
  `-0.000000`, max `0.000051`, top-p 100 % both gates; invalid-env/unset/0/2/garbage
  6/6 both gates with expected one-time warnings only.
- **Wall-clock / guards:** Qwen4 64K order-balanced pair **+2.33 %** (both directions
  +2.30/+2.36 %); Qwen4 16K bracket block mean **−1.45 %** (noisy; g0-r2 sd 0.60; inside
  the ±3.0 % unresolved band, not a rejection); Gemma 16K same-binary **−0.11 %** neutral;
  revived Gemma 64K guard spot `iter35f-gemma-q8-g0-vs-base-d64k` rc=0, 800.2 s, A
  21.65/21.61 vs B 21.73/21.68 t/s, paired **+0.37 %/+0.32 %, mean +0.35 %** (candidate
  slightly faster / no regression). Host caveat recorded: `tuned` daemon had OOM-failed at
  12:41 but sticky sysfs matched `gpu-first` at pre-check and `tuned`/`gpu-first` were
  active at post; no run-window OOM/journal kills; tester did not start tuned. Gemma 128K
  baseline/same, Gemma 64K same-binary, f16 64K and pp2048 prefill guards remain **waived**
  by the owner-approved reduced matrix, backed by the dense 28/28 device
  ELF/disassembly/metadata + exact `.hip_fatbin` prefix proof.

**Accept basis / conditions for published numbers:** accept via Path-2 **(a)–(g)** on
deterministic work removal (20 conversions/token gone, −20 kernels/token, q8 tile
61.5 µs < F16 71.4 µs), same-binary exactness and non-regression, not via a per-patch 16K
wall gain. Published rows must state: 16K wall bracket is **unresolved drift-limited
(−1.45 %, inside ±3 %) and not evidence of a speed gain**; 64K order-balanced pair
**+2.33 %**; Gemma 64K guard spot **+0.35 %** vs baseline on final lib; waived long/f16/
prefill guards are **not measured** and are substituted only by the dense device proof;
**no capacity/GTT claim**; cumulative e2e confirmation remains deferred; any future code
change invalidates `148c6c…` and requires re-verdict/re-gate; prior old-lib evidence must
not be quoted for the final patch. No blocking condition remains before closeout; final
acceptance is local and **not pushed**.

**Closeout obligations (scribe/owner; do not push):**
1. Package the accepted diff as **patch #7** in `patches/` (include the untracked new TU),
   append to `patches/series` and add the `patches/manifest.tsv` row with upstream PR/issue
   ref or `no-pr` justification; verify patch numbering/series count matches manifest/STACK.
2. Update `bench/docs/STACK.md` (source, mechanism: sparse-only q8 loader/predicate parity,
   Q8 config revert + sparse `parallel_blocks` override, env gate
   `GGML_CUDA_FA_SPARSE_QUANT_KV` default off, measured final effect/caveats, status
   local accepted/not upstreamed); update `BENCHMARKS.md` and the `README.md` headline table
   with the final tag/date/base/lib `148c6c…`/flags and explicit caveats above; update
   `bench/HANDOFF.md` and result docs; do not cite waived cells as measured.
3. Record the owner-approved **Path-2 deterministic work-removal amendment** in
   `bench/docs/TUNING-ROLES.md` and `bench/docs/HISTORY.md`, plus the owner-approved
   reduced Stage-3e-4 re-gate/waiver record and final accept in `HISTORY.md`.
4. Remove checklist item `iter14-gemma-recovery-plan` via the checklist tools/`checklist.json`
   (generated `CHECKLIST.md`), run `python3 bench/tools/check_docs.py` (and ruff only if
   touching Python), keep scratch/probe artifacts out of the repo, commit locally on `main`
   only — **do not push**; do not commit models/GGUF/PR drafts.

## Next if it fails

Re-rank; do not improvise or add loader variants.
1. **Stage 2 dense-layout proof fails or gross guard regression (iter22-scale):** stop the
   sparse-tile line this cycle; report device/layout evidence; branch not shipped. Next high
   target `muse-adaptive-draft-length` (iter34 plan/worktree prepared) or
   `gemma-swa-decode-profile` / `gemma-q8-producer-fq-overlap` / `qwen4-shortrow-q8-matvec`
   from medium backlog if prioritising Gemma decode.
2. **Deterministic work removal not proven (trace/static) or tile overhead ≥ removed
   conversion:** reject; re-rank to `qwen4-shortrow-q8-matvec`, `strix-decode-fusion-sweep`,
   `gemma-q8-producer-fq-overlap`, or `iter20-mask-bounds-stack` (prefill); record trace
   numbers, do not retune loader.
3. **Gate or quality fails:** fix only a predicate/arithmetic defect within this plan
   (reviewer revise); if it changes sparse index semantics/graph, reject and re-plan.
4. **Wall-clock inside ±3 % band:** not a failure; record as unresolved drift-limited and
   proceed on deterministic work-removal evidence, deferring cumulative e2e confirmation
   until accumulated exact removals exceed the noise floor (owner amendment).
5. **Do not bundle q4_0:** q4_0 sparse tile is a separate KV-type trade (#34075/#33776).
6. **Stage-3d exactness unresolved:** keep candidate blocked — no loader variants, no waived
   4-dp identity, no partial matrix. Nondeterministic same-gate repeat is baseline/tool
   evidence to re-plan (not a candidate patch); a deterministic sparse-only defect goes
   through Stage-3d-4; if isolated op outputs and kernel traces are identical, stop this
   candidate and re-rank (e.g. `qwen4-shortrow-q8-matvec`, `gemma-q8-producer-fq-overlap`).
