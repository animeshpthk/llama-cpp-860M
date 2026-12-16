# MEMORY-VERDICT-B 2026-12-16 — Patch candidate B (adopt PR #33992 HIP kv_rows + local gate)

**Verdict: accept** (ready for tester; no blocking code defects found)

**Post-measure disposition: numeric reject.** Tester KLD at `-c 4096 --chunks 1
--ub 512` gave mean 0.015634 / max 0.635719 / top-p 93.405 % (vs control floor
~0 / 4.3e-5 / 100 %) and decode PPL differed (4.7690 vs 4.7654); no speed tier
run. Branch deleted, worktree restored; see `MEMORY-EVIDENCE-2026-12-16.md`.

Scope reviewed: worktree `/var/home/fine/llama-swap/bench/direct/src/llama-fork-dual`, branch `iter19-mem-pr33992-kvrows` at `8f9fcda8ebafec616a6b459a174311a602770350`, base `fca76e14b`; commits `e0092a6de` (upstream PR head `4fa283ed4b45988f403b0d5b5045a012b41f27de` cherry-pick) and `8f9fcda8e` (`GGML_HIP_KV_ROWS` gate). Production diff is the two PR files (`ggml/src/ggml-cuda/fattn.cu`, `ggml/src/ggml-cuda/fattn-mma-f16.cuh`); local gate is confined to `fattn.cu`. Build log `/tmp/opencode/pr33992-kvrows-build-final.log` rc 0, `ggml commit: 8f9fcda8e`, binary sha `8f9fcda8ebaf`; op logs `$BENCH_ROOT/results/runs/memB-fa-test-hiprows{0,1}/` and `memB-rows-test-hiprows{0,1}/`. Read-only review: no GPU, no build, no edits.

## Plan conformance

- **Adopt PR #33992, no competing code** — `fattn.cu:1024-1050` adds the `nvidia_ok`/`rdna_ok` kv_rows selection with the softcap guard; `fattn-mma-f16.cuh` adds `use_kv_rows` template threading, `KV_indirection`, NO_DEVICE_CODE guards, static exclusivity assert, `get_kernel` selection. No homegrown kv_rows MMA kernel was written. Conditions are generic device/head-size/softcap checks (`amd_wmma_available(cc) && Q->ne[0] <= 256`; `nvidia_ok` unchanged), no model/layer/expert/shape hardcoding.
- **Local default-off gate in the approved place** — `fattn.cu:1025-1031`: static one-time `GGML_HIP_KV_ROWS` read with `atoi(env) != 0`; folded into `rdna_ok`. Unset or `0` leaves `rdna_ok == false`, preserving the pre-PR HIP behavior (non-bias kv_rows still NVIDIA-only). `src/llama-context.cpp` is unchanged, matching plan §Patch candidate B ("add the default-off env check in `fattn.cu`'s `rdna_ok` branch").
- **Off-path identity** — With gate off:
  - non-bias `kv_rows` reaches `fattn.cu:1032-1034` and returns `BEST_FATTN_KERNEL_NONE`, so `ggml_cuda_flash_attn_ext_supported` (`fattn.cu:1241-1243`) is false; `resolve_fused_ops` (`llama-context.cpp:765-770`) disables `fused_kv_rows` and the graph falls back to the mask path exactly as today;
  - `LLAMA_KV_ROWS_DISABLE` unset still runs the same probe that base runs and logs "not supported, set to disabled"; `LLAMA_KV_ROWS_DISABLE=1` skips the probe (`llama-context.cpp:410-418`), numerically the same mask path but different init/log (see Medium 1);
  - dense non-kv_rows kernel selection uses `use_kv_rows=false` (`fattn-mma-f16.cuh:2160` false because `amd_wmma_available` is false on NVIDIA and gate off makes `rdna_ok` false; `get_kernel` falls to the `false,false` instantiation at `:2177/:2183/:2193/:2199`); `NO_DEVICE_CODE` guards keep `use_kv_rows=true` dead outside `AMD_WMMA_AVAILABLE` (`:1903-1908`); `use_sparse` and `use_kv_rows` are mutually exclusive (`:1898`).
  - Op gate-off log confirms unchanged behavior: `4546/4546` passed, all 177 kv_rows cases printed "not supported [ROCm0]" and were skipped (not counted as failures).
- **Commit/doc rules** — Commit messages in the reflog contain no upstream `#<n>` or `@user`; no binaries/GGUF/model files added; no Python changes (lint n/a). No `patches/series`/`manifest.tsv`/`STACK.md` update is expected at this arm stage (same as Patch A: keep experimental default-off until planner/owner accepts).

## Correctness review

- **Dispatcher/probe path** — `ggml_cuda_get_best_fattn_kernel` (`fattn.cu:899-1181`) checks indexed bias first (`:997-1008`), then per-sequence mask (`:1010-1021`), then the kv_rows block (`:1024-1050`), which always returns; kv_rows cannot fall through to the sparse/MMA paths. `ggml_cuda_flash_attn_ext_supported` and the model probe both go through this function, so gate off declines safely and gate on selects MMA/vec only for eligible shapes. Probe shape for Qwen4 (head 256, q8_0 KV) is eligible: `Qwen4 n_embd_head_k = 256`, `indexer_top_k = 2048`, `kpool=4` → `n_sel = 2051` (`qwen4exp.cpp:896`), padded to 256-tile (`:833-835`).
- **Kernel bounds/indices** — With kv_rows, launch passes `n_kv = kv_rows->ne[0]` as `ne11` (`fattn-common.cuh:1088`) and `kv_rows->data` as `KV_rows` (`:1083`); `nb13 = nb23 = 0` shares K/V across slices (`:954-958`). `KV_rows_ptr + sequence*ne11` (`fattn-mma-f16.cuh:2002/2060`) matches `kv_rows [n_kv, n_q_slices]` (`ggml.c:5596-5602`), and the negative padding entries are clamped to row 0 while their column mask is `-inf` (`fattn-common.cuh:168-169`, `:238-240`; same pattern as sparse). `GGML_CUDA_ASSUME(indices != nullptr)` is guarded by `use_kv_rows`, which is only true when `dst->src[5] != nullptr` (`fattn-mma-f16.cuh:2160`). `mask->ne[0] == kv_rows->ne[0]` is asserted in `ggml.c:5598`. The mask load uses compacted mask columns directly; `use_sparse` is forced false when src[5] is present (`fattn.cu:475`, `:373`), and `launch_fattn` asserts `!kv_rows || !use_sparse` (`fattn-common.cuh:786`).
- **Softcap guard** — `fattn.cu:1045-1048` rejects softcap unless head is 128/256/512; with `rdna_ok` head <=256 only 128/256 reach MMA, matching `fattn-mma-f16.cuh:1889` (`DKQ == 128 || 256 || 512`). Head 40/72 still returns NONE (`fattn.cu:1049`). Head >256 (e.g. 512) returns NONE on HIP via `rdna_ok`.
- **Decode/prefill selection on Qwen4** — Prompt row-list path (`n_group=8`) selects MMA kv_rows (`fattn.cu:1049`, `fattn-mma-f16.cuh:2174-2175`); q8_0 decode (`Q->ne[1]==1`, `n_kv % 256 == 0`) selects VEC kv_rows (`fattn.cu:1040-1045`), which supports kv_rows for one query without softcap (`fattn-vec.cuh:579-604`). F16 decode falls to MMA kv_rows. This is intended PR behavior; the pre-existing sparse-tile q8_0 decode path remains intact for non-kv_rows attention.
- **Numerics** — Not bit-exact by design: row-list cells are in pick/extra order plus padding (`qwen4exp.cpp:939-945`) and sums run over grouped list columns, unlike full-mask cell order. `#33007` documents summation-order sensitivity. Therefore KLD above the same-binary control floor is a numeric reject under the plan (no pre-registered exception), and decode PPL equality is a hard gate to report exactly.

## Interaction with our series patches

- **Sparse tile / A1 / sparse-prefill** — No conflict or compile clash. `use_sparse` predicates require `dst->src[5] == nullptr` (`fattn.cu:373`, `:475`), the kv_rows branch returns before the HIP sparse-tile selector (`fattn.cu:1024-1050` before `:1114-1136`), the kernel static-asserts `!(use_sparse && use_kv_rows)` (`fattn-mma-f16.cuh:1898`), and `launch_fattn` asserts `!kv_rows || !use_sparse` (`fattn-common.cuh:786`). Gate on: QSA layers use kv_rows; non-QSA/full-mask layers still use the existing sparse tile/heuristics, so decode sparse tile remains available at both gate values. Gate off: no kv_rows op is built, so QSA layers keep the existing mask/tile path unchanged. No silently different path.
- **Indexed-bias kv_rows** — `fattn.cu:997-1008` returns VEC/TILE before the gate, so indexed-bias kv_rows behavior (on HIP and elsewhere) is unchanged by `GGML_HIP_KV_ROWS`; this matches base and is not a gate leak.

## Findings

### High (blocking)

None.

### Medium (measurement-contract / tester-instruction gaps; no code change required)

1. **Plan's Patch B env arms are stale/wrong for this gated build.** The plan says off=`LLAMA_KV_ROWS_DISABLE=1`, on=env unset/or `GGML_HIP_KV_ROWS=1`. With the local gate, **unset is off**, so the on arm must set `GGML_HIP_KV_ROWS=1`. `LLAMA_KV_ROWS_DISABLE` is tested with `!getenv` (`llama-context.cpp:410-418`), so any value including `=0` disables kv_rows. `GGML_HIP_KV_ROWS=0` and `LLAMA_KV_ROWS_DISABLE=1` both yield the mask path, but differ in probe execution/log ("not supported, set to disabled" vs "LLAMA_KV_ROWS_DISABLE set, disabling kv_rows"). Use a clean single-gate pair: **both arms with `LLAMA_KV_ROWS_DISABLE` unset; base/off `GGML_HIP_KV_ROWS=0`, test/on `GGML_HIP_KV_ROWS=1`**. Also verify the tester shell does not export `LLAMA_KV_ROWS_DISABLE`/`GGML_HIP_KV_ROWS` (run.py `env BASE_ENV extra_env` at `bench/run.py:381-386` inherits parent env; an exported `LLAMA_KV_ROWS_DISABLE` would disable the on arm). Do not use `LLAMA_KV_ROWS_DISABLE=1` on the on arm; optional only as a short off-off log/timing check.
2. **`run.py ppl` commands in the plan omit `--dev ROCm0`.** `ppl` parser defaults `--dev` to `None` (`bench/run.py:1701`) on a dual-backend binary; add `--dev ROCm0` to both PPL arms so the device is explicit and pinned in evidence. KLD already has `--dev ROCm0`.
3. **Required log check not yet exercised.** Op tests prove the kernel/dispatcher, but not that the model probe fired. Tester must check KLD/PPL logs: on arm must contain `resolve_fused_ops: Flash Attention over K/V rows enabled` (`llama-context.cpp:755-756`) and **no** `layer 3 is assigned to device ROCm0 but Flash Attention over K/V rows is assigned to device CPU` / `not supported, set to disabled` (`:740-753`); off arm (`GGML_HIP_KV_ROWS=0`, `LLAMA_KV_ROWS_DISABLE` unset) should show the pre-existing "not supported, set to disabled" warning and no "enabled". `llama-bench` logs suppress INFO; use `llama-perplexity` logs or `run.py server --lv 4`.
4. **Capacity claim is not established by D2.** D2 shows no separate 128 MiB mask GTT spike (compute buffer 571.20 MiB unchanged at 103K/128K), so Patch B is a speed/row-list candidate unless the tester actually measures compute-buffer/peak reduction. Plan accept #4 requires a measured >=100 MiB compute-buffer/peak reduction at 128K for any capacity claim; without that measurement the verdict must be speed-only (or no-better-than-speed). Optional cheap measurement: `run.py server --lv 4 --ctx 131072 --pp 2048 --tg 16 --reps 1` off/on and compare `sched_reserve ROCm0 compute buffer size` (or record "no capacity claim"). Note f16 KV scratch sizing (`fattn-common.cuh:95-108` uses full `ggml_nelements(K/V)`) is identical on both arms at default sparse-quant gate off; if the tester enables shipped gates (`GGML_CUDA_FA_SPARSE_QUANT_KV=1` etc.), state that config explicitly and hold it fixed on both arms.
5. **KLD/PPL gate semantics for tester report.** KLD at `-c 4096 --chunks 1 --ub 512`, q8_0, `--dev ROCm0` is expected non-bit-exact. Report full mean/median/99.9/max KLD/top-p/PPL raw; if mean exceeds the same-binary control floor (0.000000 / max ~4.3e-5 / top-p 100 %), record as an unmodified numeric reject per plan (no retune, no substituting the 0.0114 resolution as a pass). PPL `--ub 1 --ctx 12288 --chunks 1` off/on is a plan hard gate: report exact `Final estimate: PPL = ...` strings; any difference beyond identical output must be reported as a hard-gate miss.

### Low

6. **Gate not duplicated in `ggml_cuda_flash_attn_ext_mma_f16_case`** (`fattn-mma-f16.cuh:2160`). `use_kv_rows = dst->src[5] != nullptr && amd_wmma_available(cc)` does not consult `GGML_HIP_KV_ROWS` (nor head/mask). No current caller bypasses `ggml_cuda_get_best_fattn_kernel`: the only path to `mma_f16_case` is `ggml_cuda_flash_attn_ext` → MMA_F16 (`fattn.cu:1235-1236`), `supports_op` uses `ggml_cuda_flash_attn_ext_supported` (`ggml-cuda.cu:4013`), and the model probe uses the scheduler's support check (`llama-context.cpp:710-757`). Gate-off therefore cannot reach kv_rows MMA. Adding `hip_kv_rows_enabled` there would be defense-in-depth only, not required; if a future direct caller is added, gate both places.
7. **Softcap MMA kv_rows coverage gap.** `tests/test-backend-ops.cpp` has no non-bias `kv_rows` + non-zero `logit_softcap` case; the indexed-bias kv_rows+softcap case goes to the TILE path (`fattn.cu:997-1008`), not the new MMA kv_rows+softcap instantiation (`fattn-mma-f16.cuh:2172-2195`, `fattn.cu:1046`). Qwen4 has `logit_softcap = 0`, so the arm is unaffected; note the compiled softcap branch is untested on HIP.
8. **Head-size kv_rows op coverage** — 146 gate-on cases cover hs 64/96/128/256, GQA 1/2/4/8/12, nb 1/3/8/64/512, n_cells up to 32768, f16/q8_0/q4_0/q5_0/q5_1/q4_1/bf16/f8_e4m3, empty slice, shared-K view, and mask padding/drop; 31 cases remain unsupported as expected (hs 512, iq4_nl, etc.). No kv_rows cases at hs 80/112/192 or 40/72 (40/72 correctly return NONE at `fattn.cu:1049`; 80/112/192 are compiled but untested for kv_rows). Low residual risk; generic guards.
9. **Gate parsing** — `atoi` (`fattn.cu:1028`) means only numeric nonzero (`1`) enables; `"true"` is off. Matches existing env gates; document 0/1 in tester commands.

## Approved tester matrix (bounded for remaining block; ~1 h)

Preconditions: verify `pgrep -af "[l]lama-bench|[l]lama-perplexity|[l]lama-server|[l]lama-mtmd-cli|[r]ocprofv3"` empty; `tuned-adm active` = `gpu-first`; `/sys/firmware/acpi/platform_profile` = `performance`; `env | grep -E 'LLAMA_KV_ROWS_DISABLE|GGML_HIP_KV_ROWS'` empty (especially unset `LLAMA_KV_ROWS_DISABLE`, not even `=0`). Use `BIN="$BENCH_SRC/llama-fork-dual/build/bin"` and confirm summary `sha=8f9fcda8ebaf` (no `+dirty`). Do not rebuild, never set `BENCH_ALLOW_BUSY`.

**Tier 1 — mandatory hard gates (run first, ~20 min):**

```bash
# 1) KLD at the exercising QSA/row-list shape (~2-3 min)
bench/run.py k memB-kld4k "$BIN/llama-perplexity" "$BIN/llama-perplexity" \
  --dev ROCm0 --ctx 4096 --chunks 1 --ub 512 --kv q8_0 \
  --env-base GGML_HIP_KV_ROWS=0 --env-test GGML_HIP_KV_ROWS=1
# log checks:
#   runs/memB-kld4k/kld-test.log: grep "resolve_fused_ops: Flash Attention over K/V rows enabled"
#     and confirm no "layer 3 ... Flash Attention over K/V rows ... CPU" / "not supported, set to disabled"
#   runs/memB-kld4k/kld-base.log: confirm "Flash Attention over K/V rows not supported, set to disabled"
#   both logs: no "LLAMA_KV_ROWS_DISABLE set"

# 2) decode-shaped PPL equality guard (~17 min; note --dev ROCm0 added)
bench/run.py ppl memB-ppl-off "$BIN/llama-perplexity" --dev ROCm0 --ctx 12288 --chunks 1 --ub 1 \
  --env GGML_HIP_KV_ROWS=0
bench/run.py ppl memB-ppl-on  "$BIN/llama-perplexity" --dev ROCm0 --ctx 12288 --chunks 1 --ub 1 \
  --env GGML_HIP_KV_ROWS=1
# compare exact Final estimate/PPL strings; check ppl-on log has "Flash Attention over K/V rows enabled"
```

If KLD exceeds the control floor, record raw as numeric reject and stop the speed matrix (planner decides; plan Next-if-fail #3 rejects B numerically); do not spend the remaining block on speed unless planner explicitly requests raw speed for a possible owner exception.

**Tier 2 — only if KLD is at control floor and >=20-25 min remain (bounded speed/mechanism):**

Use `b abs` with same binary, explicit env per run (plan note: `pair` needs two binaries). Keep both arms on identical config. Order-reversed pairs: `off,on,on,off` per shape, `--reps 5`. Priority order, stop when the block time is up:

```bash
# 16K prefill regression guard (fast; one off/on/on/off round)
bench/run.py b abs memB-16k-r1-off "$BIN/llama-bench" 16384 --pp 2048 --tg 0 --reps 5 --dev ROCm0 --env GGML_HIP_KV_ROWS=0
bench/run.py b abs memB-16k-r1-on  "$BIN/llama-bench" 16384 --pp 2048 --tg 0 --reps 5 --dev ROCm0 --env GGML_HIP_KV_ROWS=1
# 64K / 128K prefill, one off/on/on/off pair each (speed bar if claimed; >=2% both directions)
bench/run.py b abs memB-64k-r1-off  "$BIN/llama-bench" 65536  --pp 2048 --tg 0 --reps 5 --dev ROCm0 --env GGML_HIP_KV_ROWS=0
bench/run.py b abs memB-64k-r1-on   "$BIN/llama-bench" 65536  --pp 2048 --tg 0 --reps 5 --dev ROCm0 --env GGML_HIP_KV_ROWS=1
bench/run.py b abs memB-128k-r1-off "$BIN/llama-bench" 131072 --pp 2048 --tg 0 --reps 5 --dev ROCm0 --env GGML_HIP_KV_ROWS=0
bench/run.py b abs memB-128k-r1-on  "$BIN/llama-bench" 131072 --pp 2048 --tg 0 --reps 5 --dev ROCm0 --env GGML_HIP_KV_ROWS=1
# reverse order (on then off) for each shape to cover both order directions, if time remains
# decode (only if >=15 min left): --pp 0 --tg 128 --reps 5 at 64K and 128K, off/on/on/off
# trace mechanism (only if >=8 min left): one 16K trace on arm, optionally off
bench/run.py p memB-pp16k-on "$BIN/llama-bench" 16384 --pp 2048 --dev ROCm0 --env GGML_HIP_KV_ROWS=1
```

If Tier 2 is curtailed by the block end, return Tier 1 plus whatever paired rows completed and mark the missing cells; do not substitute single-order runs for the both-directions speed bar. Optional 128K compute-buffer log check (`run.py server --lv 4 ...`, off/on) is useful only if a capacity claim is wanted; otherwise record "speed candidate, no capacity claim".

Hard accept conditions restated: full `FLASH_ATTN_EXT` and `ggml_internal_top_k_rows` op tests pass on ROCm0 (already `4546/4546` gate 0 and `4692/4692` gate 1 — the +146 is exactly the 146 of 177 kv_rows cases that become supported; 31 remain unsupported, and 177 print "not supported" gate-off); KLD at the same-binary control floor (`--ctx 4096 --chunks 1 --ub 512`); PPL `--ub 1 --ctx 12288` equality; if a speed claim is made, >=2 % paired e2e at 64K/128K in both order directions with no 16K regression; off-path logs/timings match base; gate generic and default off; trace/log shows mechanism fired. Do not add to `patches/series`/manifest/STACK/docs until planner/owner accepts.
