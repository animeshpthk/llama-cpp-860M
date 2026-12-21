# q8_0 K/V in the sparse tile — iter35 final acceptance (2026-12-21)

**Question.** Restore the iter14 A1 work removal on the current 6-patch
baseline (`d830ee1d3`): in Qwen4 RDNA3.5 decode at `n_kv >= 8192`, can the
sparse attention tile read q8_0 K/V directly instead of running
`dequantize_block_q8_0_f16` over the selected row list before the F16 sparse
tile, without the iter22 Gemma HIP q8_0 dense-decode regression?

**Verdict: ACCEPT as series entry 7** under the owner-approved Path-2
deterministic work-removal amendment and reduced re-gate. Final accepted diff
sha256 `452f16bdfd9911a8150525dd8055d060f41a9971359d0e29803b57616871d25c`
(6 files, +339/−3), final candidate `libggml-hip.so.1.3.0` sha256
`148c6cbff1979ccadca6afb0e127d9e472088c510a1899f05952de20a15f7e16` on base
`d830ee1d3`; gate `GGML_CUDA_FA_SPARSE_QUANT_KV=1` (default off). The patch is
accepted locally only: **not pushed, tagged, or in the current baseline build
yet**; baseline `build-igpu` build13526 and the `igpu` branch remain the prior
6-patch state until the next rebuild/tag.

## Mechanism

- New separate top-level TU `ggml/src/ggml-cuda/template-instances/fattn-tile-sparse-quant.cu`
  contains the four sparse q8_0 tile instances (`(DKQ,DV,ncols2)` =
  `(128,128,{4,8})`, `(256,256,{4,8})`), its host launcher, and the eligibility
  predicate. CMake appends the TU last only for HIP + `q8_0-q8_0`, compiles it
  with `-DGGML_CUDA_FA_Q8_0_Q8_0=1`, and the call sites are guarded by
  `GGML_USE_HIP && GGML_CUDA_FA_Q8_0_Q8_0`.
- New sparse-only q8_0 loader in `ggml/src/ggml-cuda/fattn-common.cuh` reads
  q8_0 K/V blocks inside the sparse tile and mirrors the F16 sparse loader's
  row-list/padding semantics (clamped last row, no `oob_check` zero branch,
  `oob_check=false/true` plus the `float` portability sibling). Dense
  `flash_attn_load_tile_dequant` and `may_use_sparse` (F16-only) are unchanged.
- `ggml/src/ggml-cuda/fattn-tile.cu`/`.cuh` add the gate/eligibility dispatch
  and `can_use_quant` match so the F16 row scratch is skipped for eligible
  sparse q8 decode. The predicate matches gate0 selection: RDNA3.5, `Q->ne[1]
  <= 2`, Q8_0/Q8_0, no bias/kv_rows/logit softcap, `n_kv >= 8192` fast-convert
  selection, contiguous/stride and GQA conditions, and a native RDNA q8 config
  for the launch's `(DKQ,DV,ncols2)`; unset/0/invalid falls back to the baseline
  F16 conversion path. No model/layer/expert/shape hardcoding.
- The sparse launcher passes an explicit trailing `launch_fattn` occupancy
  override using the F16 RDNA table occupancy (6 for head256, 8 for head128);
  dense callers pass 0. After the ODR fix each specialization has a single
  linked `launch_fattn` capsule/definition, verified by disassembly and symbol
  audit.
- `tests/test-backend-ops/attention.cpp` adds `n_kv_max=2051` sparse q8 cases
  including head256 GQA8/GQA12, second KV capacity, `nb=4` dense twin, F16
  sparse control, and head128 GQA8/GQA12 cases (`n_kv >= 8192`).

## Prior art and iter22/iter35 diagnosis

- Prior art: upstream PR #32741 (`9eb67f8fe`, merged in base) supplies the
  sparse tile/mask path but keeps `may_use_sparse` F16-only; PR #33682
  (`9b2d8001a`) does sparse q8 decode via a row-list converter (the same
  conversion cost, non-tile path); PR #31234 (`fe1563f36`) reads q8_0/q4_0
  directly in the dense tile loader; PR #30792 is an older native q8 tile path
  focused on dense/vec. The design extends only the sparse q8 tile branch.
- iter22 rejected the original all-in-one `hip-fa-sparse-quant-kv` for a Gemma
  HIP q8_0 dense decode regression (64K/128K) because enabling q8
  `may_use_sparse` instantiated sparse q8 kernels in the dense head-size TUs.
  The split-TU rewrite left a residual; iter35 isolated the TU, verified the
  dense device code/layout and linkage, then re-derived the final diff.
- iter35 development history (all pre-fix/old-library numbers are **not** final
  evidence): the first candidate showed +2.5–2.9 % Qwen wall but failed
  decode-shaped exactness; Stage-3c config parity did not fix it and slowed
  the tile from ~58.5 to ~117.3 µs. Root cause: the gate1 predicate selected
  the TILE at `n_kv` 4352–7936 where gate0 used VEC. Stage-3e fixed the
  predicate, reverted the Q8 config, and added the explicit occupancy
  override after fixing the ODR defect; exactness then matched and the sparse
  tile returned to 61.5 µs. The 16K wall gain did not survive re-measurement
  (unresolved); the 64K wall gain did. Dense gfx1152 device
  ELFs/disassembly/metadata/symbols are 28/28 identical to the same-path
  baseline, `fattn.cu.o` device code is identical, and baseline `.hip_fatbin`
  is an exact byte prefix with only the new sparse TU appended (167,808 B),
  justifying the reduced re-gate.

## Final reduced re-gate measurements

Owner-approved reduced matrix executed 2026-12-21 in
`gpu-first`/`performance`, `MemoryMax=27G`, one tester via `bench/run.py`;
raw under `$BENCH_ROOT/results/runs/iter35f-*`. Candidate and stream dists
share kernel lib sha `148c6cb...` and differ only in
`libllama-perplexity-impl.so`; tool source restored. All executed cells rc=0;
journal had no OOM/service kills in the windows; final guard spot window
15:34–15:48.

### Exactness and quality (same candidate, both gates)

| check | gate0 | gate1 | result |
|---|---|---|---|
| streaming decode PPL `--ctx 8192 --batch 2048 --ub 1 --chunks 1 --kv q8_0` | `7.3911 ± 0.29910` (`[1]7.3911,`) | `7.3911 ± 0.29910` (`[1]7.3911,`) | identical at 4 dp |
| streaming decode PPL `--ctx 12288 --batch 2048 --ub 1 --chunks 1 --kv q8_0` | `4.7690 ± 0.14651` (`[1]4.7690,`) | `4.7690 ± 0.14651` (`[1]4.7690,`) | identical at 4 dp |
| null KLD `-c 512 --chunks 4 --kv q8_0` | mean `-0.000009 ± 0.000000`, max `1e-6`, top-p `100.000 %` | same | control floor |
| Gemma E4B KLD `-c 512 --chunks 4 --kv q8_0` | mean `-0.000000 ± 0.000000`, max `5.1e-5`, top-p `100.000 %` | same | control floor |
| `FLASH_ATTN_EXT --test` (full) | **4721/4721** (3/3 backends) | **4721/4721** (3/3) | pass |
| targeted `--case n_kv_max=2051` | **6/6** (3/3) | **6/6** (3/3) | includes new head128 GQA8/GQA12 |
| invalid env probes (`unset`, `0`, `2`, `garbage`) | 6/6, no warning for unset/0; once-warn + disable for 2/garbage | — | clean |

### Trace16 (Qwen4 `tg128` @16K, last 128 decode bins)

| metric | gate0 | gate1 |
|---|---:|---:|
| total kernels / traced ms | 243,277 / 5,218.8 ms | 240,717 / 5,088.2 ms |
| median decode bin | 39.3 ms/bin | 38.6 ms/bin |
| `dequantize_block_q8_0_f16<true,true>` | 2,560 calls, 54.9 µs mean, 140.6 ms total | **absent** |
| sparse q8 `flash_attn_tile<256,256,1,8,...,Q8_0,Q8_0,false,true>` | — (F16 sparse tile 1,280 calls, 71.4 µs mean, LDS 21,504, VGPR 160, scratch 40) | **1,280 calls, 61.5 µs mean**, LDS 13,312, VGPR 144, scratch 0, Grid `(32,48,2)`, WG `(32,4,1)` |
| `flash_attn_stream_k_fixup` | absent | absent |

The 20 `dequantize_block_q8_0_f16<true,true>` calls/token (10 QSA layers ×
K/V) are removed; q8 sparse decode launches 10 calls/token; kernels/token drop
by 20; added in-tile q8 work is below the removed conversion work (R4 net
work removal positive) and the q8 sparse tile mean (61.5 µs) is below the
gate0 F16 tile mean (71.4 µs). No `stream_k_fixup` launches.

### Wall-clock

Order-balanced/interleaved same-session blocks; deltas are paired against
gate0 in the same block:

| shape / comparison | gate0 / baseline | gate1 / candidate | paired delta | verdict |
|---|---:|---:|---:|---|
| Qwen4 `tg128` 64K, same binary | 21.18, 21.33 t/s | 21.68, 21.82 t/s | +2.30 %, +2.36 %; mean **+2.33 %** | observed gain |
| Qwen4 `tg128` 16K, same binary | 23.26, 22.63 t/s | 23.12, 22.11 t/s | −0.60 %, −2.30 %; mean **−1.45 %** | unresolved (g0-r2 sd 0.60; inside −3 %…+3 % drift band; no speed claim) |
| Gemma E4B q8_0 `tg128` 16K, same binary | 27.50, 27.42 t/s | 27.46, 27.40 t/s | mean **−0.11 %** | neutral |
| Gemma E4B q8_0 `tg128` 64K, candidate gate0 vs baseline `build-igpu` | 21.65, 21.61 t/s (candidate) | 21.73, 21.68 t/s (baseline) | +0.37 %, +0.32 %; mean **+0.35 %** | guard spot pass |

No OOM or GTT/capacity claim is made; rerun/old-library numbers are not final
evidence.

## Acceptance path and waived cells

- **Path-2 deterministic work-removal amendment (owner 2026-12-20):** on this
  shared 65 W APU, sub-0.5 % per-patch wall-clock proof is not achievable
  (Stage-1 calibration showed +4.3 % monotonic drift at 64K). Acceptance rests
  on bit-exact same-binary quality at path-exercising shapes, strict
  deterministic work removal (trace/static, R4 satisfied), and a drift-aware
  wall-clock non-regression rule: a bracketed block mean `< −3.0 %` rejects;
  `−3.0 %…+3.0 %` is unresolved and never rejects (and is not acceptance
  evidence by itself). Cumulative e2e confirmation is deferred until exact
  removals accumulate beyond the noise floor. See `TUNING-ROLES.md`.
- **Reduced re-gate:** owner-approved because dense gfx1152 device
  ELFs/disassembly/metadata/symbols are 28/28 identical, `fattn.cu.o` device
  code is identical, and baseline `.hip_fatbin` is an exact prefix (new bytes
  are only the appended sparse TU). Executed cells: streaming exactness at
  ctx8192/ctx12288 both gates, trace16 both gates, full FA tests both gates
  plus targeted `n_kv_max=2051`, null + Gemma KLD both gates, Qwen 16K/64K
  wall brackets, Gemma 16K same-binary bracket, Gemma 64K baseline guard spot,
  and invalid-env probes.
- **Waived cells:** full dense Gemma 128K baseline/same-binary, Gemma 64K
  same-binary, Gemma F16 64K, `pp2048` Qwen/Gemma prefill guards, 8K Qwen
  shallow wall, GTT trace, reverse ctx12288 repeat pair. These are waived on
  the dense-device/fatbin proof and the reduced matrix approval; any future
  change touching dense code, metadata, linkage layout, or gate0 dispatch
  invalidates the waiver and requires the full matrix.
- **Guard-spot host note:** during the 15:34–15:48 Gemma 64K pair the TuneD
  daemon was `failed` from an OOM kill at 12:41 IST; `tuned-adm active`
  reported a DBus error and start was access-denied. `gpu_first.py --show`
  confirmed the sticky sysfs profile matched `gpu-first` (`platform_profile
  performance`, boost 1, policies `epp=balance_power gov=powersave
  max_khz=3500000`, DPM card1 `force=auto`, `state=performance`); post-check
  found `tuned` active again (state changed not by tester). Recorded as a
  caveat; no measurement was run under a different profile.

## Disposition and current state

- Accepted locally as series entry **7** (`hip-fa-sparse-quant-kv.patch`);
  orchestrator adds the patch file, manifest row, and `patches/series` line.
  **Not pushed/tagged, no upstream PR, no release rebuild yet.**
- Baseline remains `d830ee1d3` / build13526 / 6 patches in
  `/var/home/fine/gitclones/llama-cpp-860M/build-igpu/bin`; the `igpu` branch
  and tag `igpu-20261217` remain the prior release state. Next rebuild from
  the 7-patch series must include entry 7 and refresh the release matrix.
- Next queued high after closeout: `muse-adaptive-draft-length` (iter34 plan/
  worktree prepared, paused); `iter14-gemma-recovery-plan` checklist item is
  completed by this acceptance and removed by the orchestrator.

## References

- Plan: `bench/results/TUNING-PLAN-iter35.md`
- Raw evidence: `bench/results/TUNING-EVIDENCE-iter35.md`
- Reviewer verdict: `bench/results/TUNING-VERDICT-iter35.md`
- Prior iter14 result (historical): `bench/results/FA-SPARSE-QUANT-KV-2026-12-14.md`
- Raw runs: `$BENCH_ROOT/results/runs/iter35f-*`, `iter35-*`,
  `iter35f-gemma-q8-g0-vs-base-d64k/`; logs `/tmp/opencode/iter35-tester/`;
  device/link proof `/tmp/opencode/iter35e-proof/SUMMARY.md`; diff
  `/tmp/opencode/iter35.diff`.
