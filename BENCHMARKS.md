# Benchmarks

Numbers that this fork actually stands behind. Every row names the command that
produced it, the config it was measured under, and the binary's commit. If a
number here disagrees with the code, the number is the bug (`AGENTS.md` rule 9).

**Last updated: 2026-12-22** — added the accepted patch 8 (iter36) DFlash2
full-block + adaptive verify evidence below (patch 7 iter35 reduced re-gate
note retained); **the published matrix tables in this file remain the prior
`igpu-20261217` tag record** (overnight rebased 9-patch matrix
`ovn-20261216-{qwen,gemma}` on upstream `98c03e148c`, measured 2026-12-17;
prior 2026-12-15 `cfg1215r5` / A1b rows retained below for the older
`330962f16d` base). Patches 7 and 8 are accepted locally on the current
baseline base `d830ee1d3` but are **not release-tagged or pushed**; a refreshed
suite on the next rebuild (including all 8 patches) is still required before
these published tables are replaced.

## Host and shape

| | |
|---|---|
| GPU | AMD Radeon 860M, gfx1152, 8 CU / 4 WGP, 22.35 GiB GTT |
| CPU / RAM | 8-core Zen 5, 30 GiB |
| Stack | kernel 7.3.6, RADV Mesa 26.2.8, ROCm 10.2 (HIP 7.17) |
| Model | Qwen4-35B-A3B UD-IQ4_XS, 19.11 GiB, 39.36 GiB with the Q8_0 engram |
| Shape | `pp2048` at depth, `tg128` for decode; `-fa on -ngl 999 -ctk q8_0 -ctv q8_0` |
| Runtime | `-lm mmap -lzm on -ot per_layer_token_embd=CPU`, `GGML_CUDA_ENABLE_UNIFIED_MEMORY=0` |
| Bounds | `systemd-run --user --scope -p MemoryMax=27G -p MemorySwapMax=0` |
| Host config | `gpu-first` TuneD profile: 65 W package ceiling, CPU boost capped at 3.5 GHz (`bench/host/`) |

Every row below is `-r 5` and the suite runs the arms in alternating order per
depth block, so a monotonic thermal drift cancels instead of loading onto one
build. Run-to-run variance still exists; the `sd` is reported, not hidden.

**Confidence intervals.** Cells read `mean ± 95 % CI` where the CI is the
confidence interval of the mean from the 5 reps:
`t(0.975,4) · sd / √5 = 1.242 · sd` (`sd` is the per-row sample standard
deviation stored in `summary.tsv`, `n = 5`). It covers rep-to-rep variance inside
one run, not drift between runs; the alternating order cancels the latter. The
charts below show the same 95 % CI as error bars.

## Prior published tag `igpu-20261217` — rebased 9-patch vs upstream master, 2026-12-17

Both builds dual-backend (Vulkan + HIP), same upstream base `98c03e148c`:

- **ours** — `igpu-next` = upstream `98c03e148c` + `patches/series` (9
  patches), source `/var/home/fine/gitclones/igpu-build`, dual build
  `/var/home/fine/gitclones/llama-cpp-860M/build-igpu`, released as
  **`igpu-20261217`** (`3bbb570ad9`).
- **upstream** — `$BENCH_SRC/llama-upstream-dual` at `98c03e148c`, no patches.
- Runner: tester subagent, `ovn-20261216-qwen` / `ovn-20261216-gemma` plans
  (`bench/suite.ovn-20261216-{qwen,gemma}.json`), `-r 5`, q8_0 KV,
  `-fa on`, `gpu-first`, 27G guard; clocks maxed 2986-3000 MHz. Ours HIP arms
  hold the three shipped decode gates (`GGML_CUDA_MMVQ_FQ=2
  GGML_CUDA_FA_SPARSE_QUANT_KV=1 LLAMA_IDX_K_RAW=1`); upstream arms are
  ungated. Models: Qwen4-35B-A3B UD-IQ4_XS and Gemma-4 E4B QAT Q4_K_XL.
  Evidence: `bench/results/IGPU-REBASE-2026-12-17.md`; raw runs
  `$BENCH_ROOT/results/runs/ovn-20261216-{qwen,gemma}/`.

### Prefill `pp2048` — Qwen4-35B-A3B (t/s, mean ± 95 % CI)

| depth | ours HIP | upstream HIP | ours Vulkan | upstream Vulkan | ours/up HIP | ours/up Vulkan |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | **405.8** ± 2.6 | 352.6 ± 0.7 | 343.7 ± 1.1 | 348.5 ± 0.9 | +15.1 % | −1.4 % |
| 16K | **307.9** ± 5.0 | 270.4 ± 0.7 | 265.9 ± 2.2 | 263.3 ± 0.7 | +13.9 % | +1.0 % |
| 32K | **288.6** ± 0.6 | 214.1 ± 0.4 | 248.6 ± 0.9 | 248.2 ± 0.8 | +34.8 % | +0.1 % |
| 64K | **269.0** ± 2.1 | 152.1 ± 1.2 | 232.4 ± 1.3 | 232.0 ± 1.9 | **+76.9 %** | +0.2 % |
| 128K | **249.1** ± 2.1 | 97.8 ± 0.4 | 213.0 ± 1.1 | 212.3 ± 0.6 | **+154.7 %** | +0.3 % |

### Decode `tg128` — Qwen4-35B-A3B (t/s, mean ± 95 % CI)

| depth | ours HIP | upstream HIP | ours Vulkan | upstream Vulkan | ours/up HIP | ours/up Vulkan |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | **23.74** ± 0.84 | 21.35 ± 0.60 | 23.09 ± 0.63 | 23.15 ± 0.66 | +11.2 % | −0.3 % |
| 16K | **23.21** ± 0.05 | 19.72 ± 0.02 | 22.40 ± 0.05 | 22.23 ± 0.09 | +17.7 % | +0.8 % |
| 32K | **22.83** ± 0.06 | 18.16 ± 0.05 | 21.23 ± 0.06 | 21.35 ± 0.05 | +25.7 % | −0.6 % |
| 64K | **21.99** ± 0.06 | 15.60 ± 0.04 | 19.77 ± 0.09 | 19.98 ± 0.06 | +41.0 % | −1.1 % |
| 128K | **20.41** ± 0.16 | 12.42 ± 0.07 | 17.48 ± 0.15 | 17.71 ± 0.10 | +64.3 % | −1.3 % |

### Prefill `pp2048` — Gemma-4 E4B QAT Q4_K_XL (t/s, mean ± 95 % CI)

| depth | ours HIP | upstream HIP | ours Vulkan | upstream Vulkan | ours/up HIP | ours/up Vulkan |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 941.7 ± 1.3 | 942.5 ± 2.0 | 1021.8 ± 3.0 | 1020.4 ± 2.8 | −0.1 % | +0.1 % |
| 16K | 574.1 ± 0.3 | 575.8 ± 1.0 | 674.6 ± 1.0 | 674.1 ± 2.6 | −0.3 % | +0.1 % |
| 32K | 419.4 ± 0.8 | 418.8 ± 0.3 | 509.1 ± 1.7 | 509.4 ± 2.6 | +0.1 % | −0.1 % |
| 64K | 273.4 ± 0.4 | 273.5 ± 0.5 | 332.9 ± 2.6 | 331.7 ± 1.4 | −0.1 % | +0.4 % |
| 128K | 161.2 ± 0.4 | 161.3 ± 0.3 | 198.5 ± 2.1 | 199.3 ± 1.4 | −0.1 % | −0.4 % |

### Decode `tg128` — Gemma-4 E4B QAT Q4_K_XL (t/s, mean ± 95 % CI)

| depth | ours HIP | upstream HIP | ours Vulkan | upstream Vulkan | ours/up HIP | ours/up Vulkan |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 31.20 ± 0.26 | 31.27 ± 0.34 | 32.78 ± 0.20 | 32.86 ± 0.19 | −0.2 % | −0.2 % |
| 16K | 27.35 ± 0.22 | 27.85 ± 0.09 | 26.04 ± 0.10 | 26.01 ± 0.11 | −1.8 % | +0.1 % |
| 32K | 24.71 ± 0.06 | 25.58 ± 0.11 | 22.18 ± 0.05 | 22.15 ± 0.07 | −3.4 % | +0.1 % |
| 64K | 20.68 ± 0.06 | 21.97 ± 0.07 | 16.94 ± 0.02 | 16.86 ± 0.04 | −5.9 % | +0.5 % |
| 128K | 15.65 ± 0.07 | 17.26 ± 0.09 | 11.52 ± 0.02 | 11.52 ± 0.01 | −9.3 % | 0.0 % |

Gemma prefill matches upstream on both backends (within ±0.4 %), and Gemma
I/O/serving is at parity on every arm measured. The HIP decode gap at depth is
on the gated ours arm; Vulkan is flat. Same-binary gate-off/on attribution at
64K/128K was +0.5 %/−0.5 % (not the shipped env gates); KV-type attribution
showed the gap is **q8_0-KV only** (f16 KV parity: +0.32 % @64K, +0.07 % @128K)
— carried q8_0 attention-path code, recorded as follow-up. (Fork patches target Qwen4's sparse/indexer decode; Gemma dense has
no Qwen-style indexer.)

### Quality (same-binary and ours-vs-upstream, q8_0 KV)

- Qwen HIP ours vs upstream: mean KLD **−0.000009**, max **0.000001**, top-p
  **100.000 %**; Qwen Vulkan ours vs upstream: mean **0.000001**, max
  **0.000054**, top-p **100.000 %**. Same-binary controls identical to these.
- Qwen HIP↔Vulkan context: mean 0.024050, max 0.980039, top-p 94.020 %, the
  same in ours and upstream. Qwen q8_0→q4_0 context: HIP 0.030683 / 1.077027 /
  93.137 %, Vulkan 0.028567 / 0.848519 / 94.118 %.
- Gemma HIP ours vs upstream and upstream control: mean **−0.000000**, max
  **0.000051**, top-p **100.000 %**; Gemma Vulkan ours vs upstream: mean
  **0.000000**, max **0.000063**, top-p **100.000 %**; Gemma ctx1536/chunks1
  ours vs upstream: mean **−0.000000**, max **0.000050**, top-p **100.000 %**.
- Gemma HIP↔Vulkan context: mean 0.001108, max 0.094732, top-p 98.627 %,
  identical in ours and upstream (cross-backend difference, not a gate).
- Gemma KLD-tool note: the `PPL(base)` column from uint16-reconstructed base
  log-probs is low for Gemma; `Mean PPL(Q)` matches the save-logits run PPL.

### Gemma single/multi-stream serving (`run.py server`, ctx16384, pp512, tg128, reps3, q8_0, ROCm0)

| arm | summary decode t/s | cold / warm reps decode t/s | cache_n | max lat |
|---|---:|---:|---:|---:|
| ours np1 distinct | 28.74 ± 2.10 | 26.32 / 29.87,30.04 | 0→413 | 4.85 s |
| upstream np1 distinct | 28.87 ± 1.99 | 26.57 / 30.14,29.90 | 0→413 | 4.82 s |
| ours np4 distinct kvu0 | 83.58 ± 13.26 | 68.27 / 90.96,91.51 | 0→1654 | 7.50 s |
| upstream np4 distinct kvu0 | 83.51 ± 13.79 | 67.59 / 91.63,91.31 | 0→1654 | 7.57 s |
| ours np4 shared kvu0 | 82.50 ± 16.41 | 63.55 / 92.00,91.94 | 0→2048 | 8.05 s |
| upstream np4 shared kvu0 | 82.75 ± 15.08 | 65.34 / 91.53,91.40 | 0→2048 | 7.83 s |
| ours np4 kvu1 distinct | 80.02 ± 11.10 | 67.21 / 86.44,86.42 | 0→1654 | 7.62 s |
| ours np4 kvu1 shared | 70.38 ± 6.02 | 63.44 / 73.81,73.90 | 0→1020 | 8.07 s |

Charts:

![Qwen4 prefill pp2048 by depth, ovn-20261216](bench/docs/plots/ovn-20261216-qwen4-depth-pp2048-v1.svg)

![Qwen4 decode tg128 by depth, ovn-20261216](bench/docs/plots/ovn-20261216-qwen4-depth-tg128-v1.svg)

![Gemma-4 E4B prefill pp2048 by depth, ovn-20261216](bench/docs/plots/ovn-20261216-gemma4-depth-pp2048-v1.svg)

![Gemma-4 E4B decode tg128 by depth, ovn-20261216](bench/docs/plots/ovn-20261216-gemma4-depth-tg128-v1.svg)

## A1b — raw indexer K gather (accepted 2026-12-15)

Build: `llama-fork-dual` branch `iter16-a1b` (`699cb10cf` + `4245fa2a5`
production, test-only perf-registration dedupe `89504443d`), baseline
`bb24a6211` (upstream `330962f16d` + 8 patches). One binary, shipped gates
fixed on both arms; env `LLAMA_IDX_K_RAW=0` (off, default) vs `=1` (raw
gather + quantized indexer). Raw runs: `i16-*` in `$BENCH_ROOT/results/runs/`.
Evidence: `bench/results/TUNING-EVIDENCE-iter16.md`.

Command per depth/round/arm:
`bench/run.py b abs i16-<depth>-r<r>-<off|on> <ours-hip>/llama-bench <depth>
--pp 0 --tg 128 --reps 5 --kv q8_0 --dev ROCm0 --env GGML_CUDA_MMVQ_FQ=2
--env GGML_CUDA_FA_SPARSE_QUANT_KV=1 --env LLAMA_IDX_K_RAW={0,1}` (prefill:
`--pp 2048 --tg 0`; Vulkan/F16 guards analogous with `--dev Vulkan0` / `--kv
f16`). Order-reversed rounds; rates are t/s means of 5 reps, prefill ± 95 % CI.

| shape | rounds | off | on | delta |
|---|---:|---:|---:|---:|
| decode `tg128` @ 8K | 7 | 22.95 | 22.94 | no regression (median **+0.69 %**; 5/7 positive; one isolated r2-on outlier −4.89 %, side means equal) |
| decode `tg128` @ 16K | 5 | 22.46 | 22.96 | **+2.24 % mean**, +1.77 % median (all 5 positive: +0.31/+1.62/+3.28/+1.77/+4.22 %) |
| decode `tg128` @ 64K | 3 | 20.44 | 21.85 | **+6.85 % mean**, +6.39 % median (+7.84/+6.39/+6.37 %, both orders) |
| prefill `pp2048` @ 16K | 1 | 296.04 ± 3.62 | **298.91 ± 0.59** | +0.97 % |
| prefill `pp2048` @ 64K | 1 | 264.88 ± 0.75 | **267.95 ± 1.11** | +1.16 % |
| F16 KV `tg128` @ 16K (inert) | 1 | 22.74 ± 0.12 | 22.86 ± 0.01 | +0.53 % (noise) |
| Vulkan `tg128` @ 16K (fallback) | 1 | 21.01 ± 0.03 | 20.91 ± 0.03 | −0.48 % (probe disables raw path, no raw node/copy) |

- **Quality**: KLD q8_0 `-c 512 --chunks 4` same binary `=0` vs `=1`: mean
  **−0.000009**, max **0.000001**, top-p **100.000 %** (the same-binary HIP
  control floor); PPL `--ub 1 --ctx 12288 --chunks 1`: **4.7690 ± 0.14651**
  identical on both arms (pass wall 515.89 → 499.71 s, +3.14 % single run).
- **Mechanism (16K decode traces `i16-dec16k-off/on`)**: `k_get_rows`
  2558→1279 calls (137.3→3.6 ms), new `k_get_rows_raw` 1279 calls / 43.6 ms
  (34.1 µs vs old pooled ~104.5 µs), `lightning_indexer_kernel_vec` q8_0
  36.1→18.9 µs/call (46.2→24.2 ms); median decode bin 40.1→39.2 ms (+2.3 %
  kernel-time rate), gather+indexer chain 1.434→0.558 ms/token (−0.876 ms).
  Op perf: `GET_ROWS_RAW` 21.22 µs (74.08 GB/s), `LIGHTNING_INDEXER` q8_0
  13.82 µs vs F32 27.84 µs.
- **Acceptance**: 64K clears ≥2 % both orders; 16K is +2.24 % mean over 5
  rounds but the weaker order pairing is below 2 %, accepted under the plan's
  pre-registered exception (exact quality, strictly fewer bytes/work, prefill
  no loss, smaller pooled activation; not a serving-capacity claim).
- **Gate**: `LLAMA_IDX_K_RAW=1` added to `bench/suite.json` `ours-hip` env
  for future suite refreshes; code default remains 0 (off path identical).

## How these were measured

Canonical entry point: `bench/run.py` (fixed flags, in-run clock sampling, one
row per run in `$BENCH_ROOT/results/runs/<TAG>/summary.tsv`).

```
bench/run.py suite  <tag> --plan bench/suite.json          # current suite (3 gates, decode 0..128K)
bench/run.py suite  cfg1215r5 --plan bench/suite.cfg1215r5.json # archived published plan
bench/run.py b abs  <tag> <bin> <depth>             # one number
bench/run.py b pair <tag> <binA> <binB> <depth>     # A B B A, order-reversed
bench/run.py p      <tag> <bin> <depth>             # trace + ubatch bins (<= 16K)
bench/run.py op     <tag> <bin> <OP> --case "..."   # single-kernel signal
bench/run.py k      <tag> <base> <test>             # KLD vs saved/other logits
```

Fixed: `-p 2048 -n 0 -d DEPTH -r 5 -fa on -ngl 999 -t 7 -lm mmap -lzm on
-ot per_layer_token_embd=CPU -ctk q8_0 -ctv q8_0`, `GGML_CUDA_ENABLE_UNIFIED_MEMORY=0`,
`systemd-run --user --scope MemoryMax=27G`. HIP runs use the bundle runtime (`run.py bundle`);
`--host` runs a host build with no ROCm; `p` uses the container for `rocprofv3`.

`-r 5` matters: with `-r 3` the median is the 2nd sample and lands in the clock
ramp. The same 16K row read 283.7 ±19.0 at `-r 3` and 298.7 ±0.7 at `-r 5`.

## Accepted patch 7 — iter35 sparse q8_0 KV tile (reduced re-gate, 2026-12-21; not yet release-tagged)

Series entry 7 (`hip-fa-sparse-quant-kv.patch`) reads q8_0 K/V directly in the
RDNA3.5 sparse decode tile via a separate appended TU and gate
`GGML_CUDA_FA_SPARSE_QUANT_KV=1` (default off). It supersedes the rejected
iter22 version that the prior `igpu-20261217` tag still contains. Final diff
sha256 `452f16bd...`, candidate `libggml-hip.so.1.3.0` sha256 `148c6cb...` on
base `d830ee1d3`; accepted locally under the owner Path-2 deterministic
work-removal amendment and reduced re-gate (dense gfx1152 device
ELFs/disassembly/metadata 28/28 identical; baseline `.hip_fatbin` exact prefix).
**Not pushed/tagged; the 6-patch baseline build13526 and `igpu-20261217` tables
above remain current until the next rebuild and refreshed suite.** Evidence:
`bench/results/FA-SPARSE-QUANT-KV-ITER35-2026-12-21.md`,
`bench/results/TUNING-EVIDENCE-iter35.md`; raw runs
`$BENCH_ROOT/results/runs/iter35f-*`.

| measured check | result |
|---|---|
| streaming decode PPL ctx8192 / ctx12288, gate0 vs gate1 | `7.3911 ± 0.29910` / `4.7690 ± 0.14651` identical at 4 dp both gates |
| null KLD `-c 512 --chunks 4` both gates | mean `−0.000009`, max `1e-6`, top-p `100 %` |
| Gemma E4B KLD both gates | mean `−0.000000`, max `5.1e-5`, top-p `100 %` |
| `FLASH_ATTN_EXT --test` both gates | **4721/4721**; targeted `n_kv_max=2051` **6/6** (incl. head128 GQA8/GQA12) |
| trace16 Qwen `tg128` 16K, gate0 → gate1 | 243,277 → 240,717 kernels; median 39.3 → 38.6 ms/bin; `dequantize_block_q8_0_f16<true,true>` 2,560 calls/140.6 ms → absent; q8 sparse tile 1,280 calls, **61.5 µs** mean, LDS 13,312, VGPR 144, grid `(32,48,2)` vs gate0 F16 tile 71.4 µs/LDS 21,504 |
| Qwen4 `tg128` 64K, gate0 21.18/21.33 vs gate1 21.68/21.82 t/s | paired **+2.30 %/+2.36 %**, mean **+2.33 %** |
| Qwen4 `tg128` 16K, gate0 23.26/22.63 vs gate1 23.12/22.11 t/s | paired −0.60 %/−2.30 %, mean **−1.45 %** = unresolved drift (noisy g0-r2 sd 0.60); **no speed claim** |
| Gemma E4B q8_0 16K same-binary | neutral **−0.11 %** mean |
| Gemma E4B q8_0 64K guard spot, candidate gate0 21.65/21.61 vs baseline 21.73/21.68 t/s | paired **+0.37 %/+0.32 %**, mean **+0.35 %** |

No OOM; no capacity/memory claim. Reduced-matrix waived cells (full dense Gemma
128K/same-binary 64K, F16 64K, prefill guards, 8K wall, GTT, reverse ctx12288)
rest on the dense device/fatbin proof above; see the result doc for the full
waiver list and the guard-spot TuneD-daemon note.

## Accepted patch 8 — iter36 DFlash2 full-block + adaptive verify (2026-12-22; not yet release-tagged)

Series entry 8 (`dflash2-fullblock-adaptive-verify.patch`, ours, host/common,
3 files +210/−11) keeps DFlash2's trained `block_size` draft geometry for the
forward/lattice and truncates only the returned draft prefix to the effective
verify width; default-off gates
`LLAMA_ARG_SPEC_DRAFT_FULL_BLOCK=1` + `LLAMA_ARG_SPEC_DRAFT_ADAPTIVE=1`
(adaptive reuses iter34 constants `alpha=0.25/init=1.0/floor=0.10/probe=0.25`
unchanged). Accepted locally on base `d830ee1d3` (upstream `075e6c75d9` + 6
patches, build13526) under **Path 2 (stackable micro-win)**: Path 1 (+5 % deep)
was not met. Candidate `llama-server` sha256
`e427d4ea2beb3211c2012da19596025a407dd32d9b329778bc357df0b43370aa`; diff
sha256 `d01cf56a...`. **Not pushed/tagged; the 6-patch baseline build13526 and
the tables above remain current until the next rebuild (which must include
patches 7 and 8) and a refreshed suite.** Evidence:
`bench/results/DFLASH2-FULLBLOCK-ITER36-2026-12-22.md`,
`bench/results/TUNING-EVIDENCE-iter36.md`; raw runs
`$BENCH_ROOT/results/runs/iter36-*`.

| measured check | result |
|---|---|
| deep d64K decode block 1 (`iter36-t2-deep-*`, off,on,on,off) | off 5.90678 → on 6.05475 t/s (**+2.505 %**); dirs **+0.600 %/+4.410 %**; prompt_ms −0.118 %; digests identical `2e2f13fc...` |
| deep d64K decode block 2 (`iter36-t2-deep2-*`) | off 5.93793 → on 6.16383 t/s (**+3.804 %**); dirs **+4.890 %/+2.733 %**; prompt_ms +0.023 %; digests identical |
| combined blocks 1+2 | off 5.92235 → on 6.10929 t/s **+3.157 %**; combined dirs **+2.745 %/+3.572 %**; prompt_ms −0.047 %; all digests identical `2e2f13fc45c4be4bee74d4842962da4c664086f3dd112c88bfb4c65f03cb722f` |
| work removal (deep lv4) | `draft_n` 306→194, drafted/round 13.909→8.08–8.44, ~34 % fewer target verify rows; accepted 40→38/39, mean len 2.82→2.58–2.70, rounds 22→23/24; `dur_draft_ms` similar (full geometry compute unchanged); no new kernels; graph reuse 16/17–18, reallocs **0/0** |
| memory | GTT p90 equal 22,044.5 MiB all deep arms; peaks off 22,814.6 vs on 22,110.4–22,814.6 MiB; no peak growth, no OOM; **no capacity claim** |
| d16K fixed full-block (`FB=1 ADAPTIVE=0`) | `n_max 5`: 7.779 t/s **+15.3 %**, accepted **41 vs 40**, drafted/round 5.000; `n_max 7`: 7.710 t/s **+14.3 %**, accepted **41**, drafted/round 6.905; digests identical |
| d16K adaptive full-block | off 6.7613 → on 7.0104 t/s **+3.68 %** (dirs +3.43/+3.94 %), drafted/round 13.909→8.522, accepted 40 both; Stage 2c prompt_ms +0.674 % owner-waived (option 2) as noise before deep |
| shallow guard | summary value 10.555→10.590 **+0.33 %**, JSONL pps **−0.30 %** (both within 0.5 %); lv4 identical (326 drafts/162 accept, width 15 inactive); digests/counters identical; INFO lines only on on |
| quality (Tier 0) | Gemma Q4_K_XL KLD baseline-vs-off/on and same-binary off-vs-on: mean **−0.000000**, max/99.9 % **0.000038**, top-p **100 %**, PPL **2409.272613**; E4B safe decode PPL **45.9449 ± 3.84970** both; Muse greedy digests equal baseline on shallow/d16K/d64K |

No d128K/384K fills; 384K remains projected/headroom caution. Patches 7+8 were
not measured together in a rebuilt binary yet; the next release suite must
confirm the cumulative 8-patch stack. Stage 2c off-arm tag collision overwrote
Stage 2b off sidecars (decision evidence in summary/JSONL) and the reviewer's
non-blocking low notes (LiliCorr adaptive warning, slot-state EMA
serialization, tail `dp.n_max`/`n_min` ordering) are recorded in the result doc.

## History

| date | tag | base | shape | HIP 64K | Vulkan 64K | config |
|---|---|---|---:|---:|---:|---|
| 2026-12-12 | `igpu-20261212` | `0528f5a21c` | pp512 | 146.7 | 175.0 dense / 232.9 sparse | balanced, `-r 3` |
| 2026-12-13 | `igpu-20261213` | `5fc99e8f5` | pp2048 | 221.5 | 241.8 | balanced, `-r 3` |
| 2026-12-17 | `ovn-20261216` | `98c03e148c` | pp2048 | 269.02 | 232.39 | gpu-first, `-r 5`, 9 patches |

The tagged rows above were measured under the `balanced` profile (30 W package)
with `-r 3`, so they are not comparable to the matrix above; they are kept as
release history, not as a reference point.

## Notes

- **The depth curve is the sparse patches.** Upstream loses 43.1 % from 16K to
  64K on HIP (269.2 → 153.1 t/s) and another 37.2 % from 64K to 128K
  (153.1 → 96.1); ours loses 10.5 % and 11.4 % (298.4 → 267.1 → 236.6). On
  Vulkan upstream loses 32.2 % / 18.1 % (278.5 → 188.7 → 154.6); ours 9.6 % /
  10.9 % (281.7 → 254.6 → 226.8).
- **HIP leads Vulkan on prefill at every depth** in this build: +9.7 % at 0K
  (391.1 vs 356.4), +5.9 % at 16K (298.4 vs 281.7), +4.9 % at 64K (267.1 vs
  254.6), +4.4 % at 128K (236.6 vs 226.8). At d0 ours HIP is +11.5 % over
  upstream HIP; ours Vulkan is −1.0 % against upstream Vulkan (entry 1 is the
  only Vulkan-visible patch in the published 9-patch `igpu-20261217` record;
  `sparse-prefill` was since superseded by merged upstream `#34421`, and
  `_fq`, A1 and the FA/GDN patches are HIP-only).
- **Decode is measured with the shipped gates on** (`_fq=2` +
  `GGML_CUDA_FA_SPARSE_QUANT_KV=1` for the `cfg1215r5`/`igpu-20261217` rows;
  that gate belonged to the old patch 8, rejected 2026-12-18 and dropped;
  patch 7 restores a corrected sparse-quant gate accepted locally 2026-12-21,
  and patch 8 adds default-off DFlash2 spec-decode flags accepted 2026-12-22,
  so the next refresh after rebuild enables `_fq=2`, A1b
  `LLAMA_IDX_K_RAW=1` and `GGML_CUDA_FA_SPARSE_QUANT_KV=1` on the 8-patch
  series): the prior-tag rows
  above show HIP leads Vulkan at every depth (+5.1 / +7.1 / +4.4 / +3.2 %).
- **128K decode** (new row, `-r 5`): shipped-gate HIP 17.96 t/s vs upstream HIP
  12.39 (+45.0 %), Vulkan 17.40 vs 16.96 (+2.6 %). The 64K→128K drop is 12.3 %
  on ours HIP (20.49→17.96) and 20.7 % on upstream HIP (15.62→12.39).
- **`#33585`** (HIP q8_0 signedness, upstream) costs ~3.4 % on this shape; it is
  a correctness fix, so the base is not pinned to recover the speed.
- **Prefill is not bandwidth-bound**: 16K prefill moves 38 GB/s of the ~89 GB/s
  achievable (`bench/results/MEMORY-BW-SOURCES-2026-12-13.md`), so instruction and
  launch count are the lever.
- Method history and rejected arms: `bench/results/TUNING-VERDICT-iter9.md`,
  `bench/results/DEPTH-VS-STOCK-2026-12-13.md`.
