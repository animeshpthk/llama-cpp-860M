# TUNING-EVIDENCE — iter14 A1/A2 matrix

Raw evidence only. No verdict. Every number below came from `bench/run.py` in this
session; nothing is estimated.

## Preconditions (recorded at session start, 2026-12-14)

- Process scan before the first arm and before every job: `/proc` scan (same rule as
  `run.py`) for `ninja, cc1plus, cc1, clang, clang++, hipcc, ld, llama-quantize, xz,
  zstd, pigz, rustc, cargo` and `llama-bench, llama-perplexity, llama-server,
  llama-mtmd-cli, test-backend-ops, rocprofv3` → **CLEAN** (no entry).
  One caveat, recorded because it happened: the very first `pgrep -af
  "[n]inja|[c]c1plus|[h]ipcc|[t]est-backend-ops|[l]lama-(bench|perplexity|mtmd)"` I ran
  self-matched its own `bash -c` argv, because that heredoc contained the literal string
  `llama-bench`. It was re-run from a file (`/tmp/opencode/iter14-matrix/precheck.py`)
  and returned CLEAN; no bench/compiler process was running.
- `tuned-adm active` → `Current active profile: gpu-first` (checked at session start and
  re-checked before every job by the driver).
- `/sys/firmware/acpi/platform_profile` → `performance` (same).
- `BENCH_ALLOW_BUSY` — **never set**, in no invocation.
- No build, quantizer, or compressor ran in this session; the implementer was frozen.
  The mtime of every binary is older than the session start.

## Binary (verified by hand against the three required lines, then recorded by run.py)

Dir: `/var/home/fine/llama-swap/bench/direct/src/llama-fork-dual/build/bin`

| binary | mtime (`stat`) | sha256 |
|---|---|---|
| `llama-bench` | `2026-12-14 18:58:51.673179915 +0530` | `6b6a075b246160447b02084d4f197e3043ff771c5221ea37c610079bfcf261ca` |
| `llama-perplexity` | `2026-12-14 18:58:51.923179125 +0530` | `3c19547bc509ca0b85f814f1541ab0b6c1ed44210afba7186d51f62162390b69` |
| `test-backend-ops` | `2026-12-14 18:59:09.791122632 +0530` | `c3c74f1cc69d89ac1b3089bb79625615e87fba9d0ac805b0d9f36f880b2090ce` |

All three match the required lines **exactly**. Verbatim:

- `llama-bench` mtime `2026-12-14 18:58:51`, sha256 `6b6a075b246160447b02084d4f197e3043ff771c5221ea37c610079bfcf261ca`
- `llama-perplexity` mtime `18:58:51`, sha256 `3c19547bc509ca0b85f814f1541ab0b6c1ed44210afba7186d51f62162390b69`
- `test-backend-ops` mtime `18:59:09`, sha256 `c3c74f1cc69d89ac1b3089bb79625615e87fba9d0ac805b0d9f36f880b2090ce`

(measured values: the `stat` timestamps in the table above, to the nanosecond; they
round to the required times.) Source tree: `HEAD fb7c8e979`, dirty
(`fattn-tile.cu`, `fattn-tile.cuh`, `fattn.cu`, `generate_cu_files.py`,
`test-backend-ops.cpp`), which is why `run.py` prints `sha=fb7c8e9798f4+dirty` — the
`+dirty` is the uncommitted A1 patch that this binary is the build of, not a stale tree.

## Arm-name → effective-configuration map (read this before any table)

`GGML_CUDA_FA_SPARSE_QUANT_KV` is boolean (`atoi != 0`).
`GGML_CUDA_MMVQ_FQ` is a stage table clamped to `v >= 1 && v <= 3 ? v : 0`
(`ggml/src/ggml-cuda/mmvq-fq.cu`, clean at `HEAD`), and **no `stage == 4` exists
anywhere in the tree** — `build3.log` (the 18:58 build) compiles no `mmvq-fq` TU.
So `MMVQ_FQ=4` → stage 0 → **off**, identical to `=0`. The approved table's
"off = 2 / on = 4" mapping therefore inverts on the `_fq` axis; the tags are kept
exactly as specified and mean this:

| tag | SPARSE_QUANT_KV | MMVQ_FQ | effective |
|---|---:|---:|---|
| `i14-off` | 0 | 2 | A1 off, `_fq` stage 2 **on** |
| `i14-looa1` | 0 | 4 | A1 off, `_fq` **off** |
| `i14-looa2` | 1 | 2 | A1 on, `_fq` stage 2 **on** |
| `i14-on` | 1 | 4 | A1 on, `_fq` **off** |

All four combinations are present, so both single-axis marginals are readable.
**A2 is not measured — not implemented in this binary.**

Tag legend: `i14-<arm>-<8k|16k|64k>-r<1|2|3>`.

## Commands (every row is one `bench/run.py` invocation; no ad-hoc commands)

```
BIN=/var/home/fine/llama-swap/bench/direct/src/llama-fork-dual/build/bin
LB=$BIN/llama-bench  PP=$BIN/llama-perplexity  TOP=$BIN/test-backend-ops

# matrix (36 rows), tag = i14-<arm>-<8k|16k|64k>-r<1|2|3>
python3 bench/run.py b abs <TAG> $LB <8192|16384|65536> --pp 0 --tg 128 --dev ROCm0 --reps 5 --kv q8_0 \
  --env GGML_CUDA_FA_SPARSE_QUANT_KV=<0|1> --env GGML_CUDA_MMVQ_FQ=<2|4> --note "<effective> r<n>"

# prefill guard
python3 bench/run.py b abs i14-pp{16,64}-{off,on} $LB <16384|65536> --pp 2048 --tg 0 --dev ROCm0 --reps 5 --kv q8_0 \
  --env GGML_CUDA_FA_SPARSE_QUANT_KV=<0|1> --env GGML_CUDA_MMVQ_FQ=<2|4>

# trace pair (16K decode)
python3 bench/run.py p i14-trace16-{off,on} $LB 16384 --pp 0 --tg 128 --dev ROCm0 --kv q8_0 \
  --env GGML_CUDA_FA_SPARSE_QUANT_KV=<0|1> --env GGML_CUDA_MMVQ_FQ=<2|4>

# numerics
python3 bench/run.py ppl i14-ub1-{off,on} $PP --ctx 12288 --ub 1 --dev ROCm0 --kv q8_0 \
  --env GGML_CUDA_FA_SPARSE_QUANT_KV=<0|1> --env GGML_CUDA_MMVQ_FQ=<2|4>

# null KLD
python3 bench/run.py k i14-kld-null $PP $PP --ctx 512 --chunks 4 --dev ROCm0 \
  --env-base GGML_CUDA_FA_SPARSE_QUANT_KV=0 --env-base GGML_CUDA_MMVQ_FQ=2 \
  --env-test GGML_CUDA_FA_SPARSE_QUANT_KV=1 --env-test GGML_CUDA_MMVQ_FQ=4

# 128K one-sample pair (_fq stage 2 in BOTH arms)
python3 bench/run.py b abs i14-{off,on}-128k-r1 $LB 131072 --pp 0 --tg 128 --dev ROCm0 --reps 1 --kv q8_0 \
  --env GGML_CUDA_FA_SPARSE_QUANT_KV=<0|1> --env GGML_CUDA_MMVQ_FQ=2
```

`bench/run.py` supplies the common flags: `-fa on -ngl 999 -t 7 -lm mmap -lzm on
-ot per_layer_token_embd=CPU -ctk q8_0 -ctv q8_0 --device ROCm0`, plus
`GGML_CUDA_ENABLE_UNIFIED_MEMORY=0` and the `systemd-run --user --scope -p
MemoryMax=27G -p MemorySwapMax=0` guard. Runtime: `distrobox enter steambox` for
the traces (rocprofv3), the self-contained bundle for the rest.
All arms were run from `/tmp/opencode/iter14-matrix/{driver,extra128k}.py`, which
only compose those argv lists; the driver re-checks the process scan,
`tuned-adm active`, `platform_profile` and `BENCH_ALLOW_BUSY` before every job.

---

## 1. Decode matrix — raw rows (`--pp 0 --tg 128 -r 5`)

Per-row `t/s ± sd` is the value printed by llama-bench (`--reps 5`); `sclk` is
`run.py`'s in-run sampler (mean/max MHz); `sha` is what `run.py` recorded for the
binary. Log dir = `$BENCH_ROOT/results/runs/<TAG>/` (`abs-pp0-tg128@d<depth>-1.log`,
`summary.tsv`).

| round | depth | arm | SPARSE_QUANT_KV | MMVQ_FQ | effective | t/s ± sd | sclk | sha | log |
|---:|---|---|---:|---:|---|---|---|---|---|
| r1 | 8k | `i14-off-8k-r1` | 0 | 2 | A1 off / FQ stage2 ON | 22.32 ± 0.28 | sclk 2484/3000MHz | fb7c8e9798f4+dirty | `results/runs/i14-off-8k-r1/` |
| r1 | 8k | `i14-looa1-8k-r1` | 0 | 4 | A1 off / FQ OFF | 20.41 ± 0.20 | sclk 2542/3000MHz | fb7c8e9798f4+dirty | `results/runs/i14-looa1-8k-r1/` |
| r1 | 8k | `i14-looa2-8k-r1` | 1 | 2 | A1 on / FQ stage2 ON | 22.64 ± 0.38 | sclk 2456/3000MHz | fb7c8e9798f4+dirty | `results/runs/i14-looa2-8k-r1/` |
| r1 | 8k | `i14-on-8k-r1` | 1 | 4 | A1 on / FQ OFF | 20.69 ± 0.20 | sclk 2495/3000MHz | fb7c8e9798f4+dirty | `results/runs/i14-on-8k-r1/` |
| r1 | 16k | `i14-off-16k-r1` | 0 | 2 | A1 off / FQ stage2 ON | 21.96 ± 0.25 | sclk 2564/3000MHz | fb7c8e9798f4+dirty | `results/runs/i14-off-16k-r1/` |
| r1 | 16k | `i14-looa1-16k-r1` | 0 | 4 | A1 off / FQ OFF | 20.16 ± 0.08 | sclk 2563/3000MHz | fb7c8e9798f4+dirty | `results/runs/i14-looa1-16k-r1/` |
| r1 | 16k | `i14-looa2-16k-r1` | 1 | 2 | A1 on / FQ stage2 ON | 22.29 ± 0.28 | sclk 2584/3000MHz | fb7c8e9798f4+dirty | `results/runs/i14-looa2-16k-r1/` |
| r1 | 16k | `i14-on-16k-r1` | 1 | 4 | A1 on / FQ OFF | 20.45 ± 0.18 | sclk 2565/3000MHz | fb7c8e9798f4+dirty | `results/runs/i14-on-16k-r1/` |
| r1 | 64k | `i14-off-64k-r1` | 0 | 2 | A1 off / FQ stage2 ON | 19.84 ± 0.10 | sclk 2833/3000MHz | fb7c8e9798f4+dirty | `results/runs/i14-off-64k-r1/` |
| r1 | 64k | `i14-looa1-64k-r1` | 0 | 4 | A1 off / FQ OFF | 18.27 ± 0.06 | sclk 2833/3000MHz | fb7c8e9798f4+dirty | `results/runs/i14-looa1-64k-r1/` |
| r1 | 64k | `i14-looa2-64k-r1` | 1 | 2 | A1 on / FQ stage2 ON | 20.20 ± 0.17 | sclk 2829/3000MHz | fb7c8e9798f4+dirty | `results/runs/i14-looa2-64k-r1/` |
| r1 | 64k | `i14-on-64k-r1` | 1 | 4 | A1 on / FQ OFF | 18.49 ± 0.13 | sclk 2840/3000MHz | fb7c8e9798f4+dirty | `results/runs/i14-on-64k-r1/` |
| r2 | 8k | `i14-off-8k-r2` | 0 | 2 | A1 off / FQ stage2 ON | 22.30 ± 0.28 | sclk 2459/3000MHz | fb7c8e9798f4+dirty | `results/runs/i14-off-8k-r2/` |
| r2 | 8k | `i14-looa1-8k-r2` | 0 | 4 | A1 off / FQ OFF | 20.36 ± 0.24 | sclk 2444/3000MHz | fb7c8e9798f4+dirty | `results/runs/i14-looa1-8k-r2/` |
| r2 | 8k | `i14-looa2-8k-r2` | 1 | 2 | A1 on / FQ stage2 ON | 22.73 ± 0.30 | sclk 2455/3000MHz | fb7c8e9798f4+dirty | `results/runs/i14-looa2-8k-r2/` |
| r2 | 8k | `i14-on-8k-r2` | 1 | 4 | A1 on / FQ OFF | 21.02 ± 0.39 | sclk 2350/3000MHz | fb7c8e9798f4+dirty | `results/runs/i14-on-8k-r2/` |
| r2 | 16k | `i14-off-16k-r2` | 0 | 2 | A1 off / FQ stage2 ON | 21.91 ± 0.58 | sclk 2595/3000MHz | fb7c8e9798f4+dirty | `results/runs/i14-off-16k-r2/` |
| r2 | 16k | `i14-looa1-16k-r2` | 0 | 4 | A1 off / FQ OFF | 20.20 ± 0.09 | sclk 2601/3000MHz | fb7c8e9798f4+dirty | `results/runs/i14-looa1-16k-r2/` |
| r2 | 16k | `i14-looa2-16k-r2` | 1 | 2 | A1 on / FQ stage2 ON | 22.16 ± 0.26 | sclk 2625/3000MHz | fb7c8e9798f4+dirty | `results/runs/i14-looa2-16k-r2/` |
| r2 | 16k | `i14-on-16k-r2` | 1 | 4 | A1 on / FQ OFF | 20.66 ± 0.12 | sclk 2577/3000MHz | fb7c8e9798f4+dirty | `results/runs/i14-on-16k-r2/` |
| r2 | 64k | `i14-off-64k-r2` | 0 | 2 | A1 off / FQ stage2 ON | 19.94 ± 0.22 | sclk 2850/3000MHz | fb7c8e9798f4+dirty | `results/runs/i14-off-64k-r2/` |
| r2 | 64k | `i14-looa1-64k-r2` | 0 | 4 | A1 off / FQ OFF | 18.22 ± 0.21 | sclk 2825/3000MHz | fb7c8e9798f4+dirty | `results/runs/i14-looa1-64k-r2/` |
| r2 | 64k | `i14-looa2-64k-r2` | 1 | 2 | A1 on / FQ stage2 ON | 20.22 ± 0.04 | sclk 2804/3000MHz | fb7c8e9798f4+dirty | `results/runs/i14-looa2-64k-r2/` |
| r2 | 64k | `i14-on-64k-r2` | 1 | 4 | A1 on / FQ OFF | 18.67 ± 0.10 | sclk 2840/3000MHz | fb7c8e9798f4+dirty | `results/runs/i14-on-64k-r2/` |
| r3 | 8k | `i14-off-8k-r3` | 0 | 2 | A1 off / FQ stage2 ON | 21.80 ± 0.60 | sclk 2449/3000MHz | fb7c8e9798f4+dirty | `results/runs/i14-off-8k-r3/` |
| r3 | 8k | `i14-looa1-8k-r3` | 0 | 4 | A1 off / FQ OFF | 20.43 ± 0.21 | sclk 2474/3000MHz | fb7c8e9798f4+dirty | `results/runs/i14-looa1-8k-r3/` |
| r3 | 8k | `i14-looa2-8k-r3` | 1 | 2 | A1 on / FQ stage2 ON | 22.25 ± 0.24 | sclk 2437/3000MHz | fb7c8e9798f4+dirty | `results/runs/i14-looa2-8k-r3/` |
| r3 | 8k | `i14-on-8k-r3` | 1 | 4 | A1 on / FQ OFF | 20.94 ± 0.32 | sclk 2432/3000MHz | fb7c8e9798f4+dirty | `results/runs/i14-on-8k-r3/` |
| r3 | 16k | `i14-off-16k-r3` | 0 | 2 | A1 off / FQ stage2 ON | 22.09 ± 0.08 | sclk 2588/3000MHz | fb7c8e9798f4+dirty | `results/runs/i14-off-16k-r3/` |
| r3 | 16k | `i14-looa1-16k-r3` | 0 | 4 | A1 off / FQ OFF | 20.15 ± 0.17 | sclk 2567/3000MHz | fb7c8e9798f4+dirty | `results/runs/i14-looa1-16k-r3/` |
| r3 | 16k | `i14-looa2-16k-r3` | 1 | 2 | A1 on / FQ stage2 ON | 22.34 ± 0.13 | sclk 2583/3000MHz | fb7c8e9798f4+dirty | `results/runs/i14-looa2-16k-r3/` |
| r3 | 16k | `i14-on-16k-r3` | 1 | 4 | A1 on / FQ OFF | 20.05 ± 0.47 | sclk 2545/3000MHz | fb7c8e9798f4+dirty | `results/runs/i14-on-16k-r3/` |
| r3 | 64k | `i14-off-64k-r3` | 0 | 2 | A1 off / FQ stage2 ON | 20.01 ± 0.11 | sclk 2818/3000MHz | fb7c8e9798f4+dirty | `results/runs/i14-off-64k-r3/` |
| r3 | 64k | `i14-looa1-64k-r3` | 0 | 4 | A1 off / FQ OFF | 18.40 ± 0.08 | sclk 2823/3000MHz | fb7c8e9798f4+dirty | `results/runs/i14-looa1-64k-r3/` |
| r3 | 64k | `i14-looa2-64k-r3` | 1 | 2 | A1 on / FQ stage2 ON | 20.05 ± 0.47 | sclk 2829/3000MHz | fb7c8e9798f4+dirty | `results/runs/i14-looa2-64k-r3/` |
| r3 | 64k | `i14-on-64k-r3` | 1 | 4 | A1 on / FQ OFF | 18.40 ± 0.31 | sclk 2814/3000MHz | fb7c8e9798f4+dirty | `results/runs/i14-on-64k-r3/` |


---

## 2. Paired deltas

### 2a. `off` vs `on` as the brief specified them

Under the observed gate mapping (`MMVQ_FQ=4` clamps to 0 = off) this pair changes
**both** axes at once (A1 off/FQ stage2 on vs A1 on/FQ off), so it is not a
single-axis delta. Reported because it was asked for; the single-axis deltas are 2b/2c.


| depth | round | off t/s | on t/s | delta on vs off |
|---|---:|---:|---:|---:|
| 8k | r1 | 22.32 | 20.69 | -7.30 % |
| 8k | r2 | 22.30 | 21.02 | -5.74 % |
| 8k | r3 | 21.80 | 20.94 | -3.94 % |
| 16k | r1 | 21.96 | 20.45 | -6.88 % |
| 16k | r2 | 21.91 | 20.66 | -5.71 % |
| 16k | r3 | 22.09 | 20.05 | -9.23 % |
| 64k | r1 | 19.84 | 18.49 | -6.80 % |
| 64k | r2 | 19.94 | 18.67 | -6.37 % |
| 64k | r3 | 20.01 | 18.40 | -8.05 % |



### 2b. A1 marginal (primary) — both pairings, t/s and %

A1 on vs off with `_fq` held fixed, at each depth. First pairing holds `_fq` at
stage 2 on, second holds `_fq` off.

### A1 marginal, FQ stage 2 held on: looa2 - off (A1 on vs off)

| depth | round | off t/s | looa2 t/s | Δ t/s | Δ % |
|---|---:|---:|---:|---:|---:|
| 8k | r1 | 22.32 | 22.64 | +0.32 | +1.43 % |
| 8k | r2 | 22.30 | 22.73 | +0.43 | +1.93 % |
| 8k | r3 | 21.80 | 22.25 | +0.45 | +2.06 % |
| 16k | r1 | 21.96 | 22.29 | +0.33 | +1.50 % |
| 16k | r2 | 21.91 | 22.16 | +0.25 | +1.14 % |
| 16k | r3 | 22.09 | 22.34 | +0.25 | +1.13 % |
| 64k | r1 | 19.84 | 20.20 | +0.36 | +1.81 % |
| 64k | r2 | 19.94 | 20.22 | +0.28 | +1.40 % |
| 64k | r3 | 20.01 | 20.05 | +0.04 | +0.20 % |

| depth | median off | median looa2 | median Δ t/s | median Δ % |
|---|---:|---:|---:|---:|
| 8k | 22.30 | 22.64 | +0.43 | +1.93 % (sd 0.33) |
| 16k | 21.96 | 22.29 | +0.25 | +1.14 % (sd 0.21) |
| 64k | 19.94 | 20.20 | +0.28 | +1.40 % (sd 0.84) |


### A1 marginal, FQ held off: on - looa1 (A1 on vs off)

| depth | round | looa1 t/s | on t/s | Δ t/s | Δ % |
|---|---:|---:|---:|---:|---:|
| 8k | r1 | 20.41 | 20.69 | +0.28 | +1.37 % |
| 8k | r2 | 20.36 | 21.02 | +0.66 | +3.24 % |
| 8k | r3 | 20.43 | 20.94 | +0.51 | +2.50 % |
| 16k | r1 | 20.16 | 20.45 | +0.29 | +1.44 % |
| 16k | r2 | 20.20 | 20.66 | +0.46 | +2.28 % |
| 16k | r3 | 20.15 | 20.05 | -0.10 | -0.50 % |
| 64k | r1 | 18.27 | 18.49 | +0.22 | +1.20 % |
| 64k | r2 | 18.22 | 18.67 | +0.45 | +2.47 % |
| 64k | r3 | 18.40 | 18.40 | +0.00 | +0.00 % |

| depth | median looa1 | median on | median Δ t/s | median Δ % |
|---|---:|---:|---:|---:|
| 8k | 20.41 | 20.94 | +0.51 | +2.50 % (sd 0.94) |
| 16k | 20.16 | 20.45 | +0.29 | +1.44 % (sd 1.42) |
| 64k | 18.27 | 18.49 | +0.22 | +1.20 % (sd 1.24) |


### 2c. `_fq` stage-2 control (secondary; A1 held fixed on each side)

### _fq stage-2 control, A1 held off: off - looa1 (FQ stage2 on vs off)

| depth | round | looa1 t/s | off t/s | Δ t/s | Δ % |
|---|---:|---:|---:|---:|---:|
| 8k | r1 | 20.41 | 22.32 | +1.91 | +9.36 % |
| 8k | r2 | 20.36 | 22.30 | +1.94 | +9.53 % |
| 8k | r3 | 20.43 | 21.80 | +1.37 | +6.71 % |
| 16k | r1 | 20.16 | 21.96 | +1.80 | +8.93 % |
| 16k | r2 | 20.20 | 21.91 | +1.71 | +8.47 % |
| 16k | r3 | 20.15 | 22.09 | +1.94 | +9.63 % |
| 64k | r1 | 18.27 | 19.84 | +1.57 | +8.59 % |
| 64k | r2 | 18.22 | 19.94 | +1.72 | +9.44 % |
| 64k | r3 | 18.40 | 20.01 | +1.61 | +8.75 % |

| depth | median looa1 | median off | median Δ t/s | median Δ % |
|---|---:|---:|---:|---:|
| 8k | 20.41 | 22.30 | +1.91 | +9.36 % (sd 1.58) |
| 16k | 20.16 | 21.96 | +1.80 | +8.93 % (sd 0.59) |
| 64k | 18.27 | 19.94 | +1.61 | +8.75 % (sd 0.45) |


### _fq stage-2 control, A1 held on: looa2 - on (FQ stage2 on vs off)

| depth | round | on t/s | looa2 t/s | Δ t/s | Δ % |
|---|---:|---:|---:|---:|---:|
| 8k | r1 | 20.69 | 22.64 | +1.95 | +9.42 % |
| 8k | r2 | 21.02 | 22.73 | +1.71 | +8.14 % |
| 8k | r3 | 20.94 | 22.25 | +1.31 | +6.26 % |
| 16k | r1 | 20.45 | 22.29 | +1.84 | +9.00 % |
| 16k | r2 | 20.66 | 22.16 | +1.50 | +7.26 % |
| 16k | r3 | 20.05 | 22.34 | +2.29 | +11.42 % |
| 64k | r1 | 18.49 | 20.20 | +1.71 | +9.25 % |
| 64k | r2 | 18.67 | 20.22 | +1.55 | +8.30 % |
| 64k | r3 | 18.40 | 20.05 | +1.65 | +8.97 % |

| depth | median on | median looa2 | median Δ t/s | median Δ % |
|---|---:|---:|---:|---:|
| 8k | 20.94 | 22.64 | +1.71 | +8.14 % (sd 1.59) |
| 16k | 20.45 | 22.29 | +1.84 | +9.00 % (sd 2.09) |
| 64k | 18.49 | 20.20 | +1.65 | +8.97 % (sd 0.49) |


### 2d. Per-depth medians over the 3 rounds (t/s) and median paired delta

| depth | off | looa1 | looa2 | on | A1 (looa2/off) | A1 (on/looa1) | FQ (off/looa1) | FQ (looa2/on) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 8k | 22.30 | 20.41 | 22.64 | 20.94 | +1.93 % (sd 0.33) | +2.50 % (sd 0.94) | +9.36 % (sd 1.58) | +8.14 % (sd 1.59) |
| 16k | 21.96 | 20.16 | 22.29 | 20.45 | +1.14 % (sd 0.21) | +1.44 % (sd 1.42) | +8.93 % (sd 0.59) | +9.00 % (sd 2.09) |
| 64k | 19.94 | 18.27 | 20.20 | 18.49 | +1.40 % (sd 0.84) | +1.20 % (sd 1.24) | +8.75 % (sd 0.45) | +8.97 % (sd 0.49) |

**Both pairings, sign and magnitude.** All three depths carry equal standing
(64K is co-primary with 8K/16K; the 128K pair in §7 is a separate one-sample
point and is not in these medians).

| depth | A1 `looa2 − off` (Δ t/s, Δ %) | A1 `on − looa1` (Δ t/s, Δ %) | sign agreement | magnitude gap | per-round signs (pairing 1 / pairing 2) |
|---|---:|---:|---|---:|---|
| 8K | +0.43 t/s, +1.93 % (sd 0.33) | +0.51 t/s, +2.50 % (sd 0.94) | both positive | 0.57 pp | 3+/0− / 3+/0− |
| 16K | +0.25 t/s, +1.14 % (sd 0.21) | +0.29 t/s, +1.44 % (sd 1.42) | both positive | 0.30 pp | 3+/0− / 2+/1− |
| 64K | +0.28 t/s, +1.40 % (sd 0.84) | +0.22 t/s, +1.20 % (sd 1.24) | both positive | 0.20 pp | 3+/0− / 2+/1 zero |

Pairing 1 (`looa2 − off`) is positive in 9/9 round pairs. Pairing 2
(`on − looa1`) is positive in 7/9, zero in 1 (64K r3), negative in 1 (16K r3,
−0.50 %). The depth ordering differs between the two pairings: pairing 1 reads
8K > 64K > 16K; pairing 2 reads 8K > 16K > 64K.

**`_fq` control check against a known effect.** The secondary `_fq` stage-2
marginals read +9.36 % / +8.93 % / +8.75 % (A1 off) and +8.14 % / +9.00 % /
+8.97 % (A1 on) at 8K / 16K / 64K (medians over 3 rounds). The plan's iter12
reference is +9.9 / +10.6 / +8.0 %.

---

## 3. Prefill guard (`--pp 2048 --tg 0 -r 5`)

| tag | env (SPARSE, FQ) | effective | t/s ± sd | sclk | sha | log |
|---|---|---|---:|---|---|---|
| `i14-pp16-off` | 0, 2 | A1 off / FQ stage2 on | 293.50 ± 1.72 | 2582/3000MHz | fb7c8e9798f4+dirty | `results/runs/i14-pp16-off/` |
| `i14-pp16-on` | 1, 4 | A1 on / FQ off | 294.95 ± 3.23 | 2582/3000MHz | fb7c8e9798f4+dirty | `results/runs/i14-pp16-on/` |
| `i14-pp64-off` | 0, 2 | A1 off / FQ stage2 on | 263.59 ± 1.19 | 2832/3000MHz | fb7c8e9798f4+dirty | `results/runs/i14-pp64-off/` |
| `i14-pp64-on` | 1, 4 | A1 on / FQ off | 265.05 ± 1.05 | 2848/3000MHz | fb7c8e9798f4+dirty | `results/runs/i14-pp64-on/` |

| depth | off | on | on − off | on vs off |
|---|---:|---:|---:|---:|
| 16K | 293.50 | 294.95 | +1.45 t/s | +0.49 % |
| 64K | 263.59 | 265.05 | +1.46 t/s | +0.55 % |

(The `on` arm here differs on both axes — A1 on, `_fq` off — as in the decode matrix.)

## 4. Decode trace pair, 16K (`run.py p … 16384 --pp 0 --tg 128`)

Tags `i14-trace16-off` (SPARSE=0, FQ=2) and `i14-trace16-on` (SPARSE=1, FQ=4→off).
Both: `sha=fb7c8e9798f4+dirty`, 128 decode bins kept, `--qsa 10 --decode --steps 128`.
Logs: `results/runs/i14-trace16-{off,on}/trace-tg128@d16384.{log,txt,csv}`.

| kernel | off: calls (µs/call) | off share % | on: calls (µs/call) | on share % |
|---|---:|---:|---:|---:|
| `dequantize_block_q8_0_f16<true, true>` | 2560 (54.2) | 2.6 | **absent (0)** | — |
| `flash_attn_tile<256, 256, 1, 8, ...>` | 1280 (71.7) | 1.7 | **1280 (111.5)** | 2.5 |
| `k_get_rows<32, 1, &dequantize_q8_0>` | 2558 (54.0) | 2.6 | 2558 (43.5) | 2.0 |
| `quantize_q8_1<float>` | 20595 (2.3) | 0.9 | 57946 (1.6) | 1.7 |
| `mul_mat_vec_q_fq<q8_0,false,16>` | 8954 (44.9) | 7.4 | absent (0) | — |
| `mul_mat_vec_q_fq<q8_0,true,16>` | 5117 (27.4) | 2.6 | absent (0) | — |
| `mul_mat_vec_q_fq<q8_0,false,8>` | 3837 (4.6) | 0.3 | absent (0) | — |
| **TOTAL** | 244557 | 5407.4 ms | 279348 | 5690.0 ms |
| decode bins | median 41.2 ms/bin, 1912 kernels/bin | | median 44.1 ms/bin, 2184 kernels/bin | |

Direct answers:
- `dequantize_block_q8_0_f16`: **absent** (no line at all; 2560 calls, 20/token, in `off`) in the `on` trace. Not reduced — 0.
- `flash_attn_tile<256, 256, 1, 8, ...>`: **still present** in the `on` trace, 1280 calls (10/token), 111.5 µs/call vs 71.7 µs/call in `off`.

Trace caveats, recorded because they limit what this pair can show:
- The two arms are not single-axis: `off` has `_fq` stage 2 on, `on` has `_fq` off. The `_fq` axis is visible in the table above (`mul_mat_vec_q_fq_*` 17908 calls vs 0; `quantize_q8_1` 20595 vs 57946 calls; total 244557 vs 279348 kernels), which is the reason the two traces' total ms differ.
- `flash_attn_tile<256,256,1,8>` per-call time rose 71.7 → 111.5 µs in `on` while `dequantize_block_q8_0_f16` (2560 × 54.2 µs = 138.7 ms) disappeared and `k_get_rows` fell 138.1 → 111.4 ms.

## 5. Numerics — `ppl --ub 1 --ctx 12288`

| tag | env | full printed lines (verbatim) | wall |
|---|---|---|---:|
| `i14-ub1-off` | SPARSE=0, FQ=2 | `[1]4.7672,[2]5.6887,[3]6.1942,[4]6.3359,` / `Final estimate: PPL = 6.3359 +/- 0.10017` | 2103 s |
| `i14-ub1-on` | SPARSE=1, FQ=4 | `[1]4.7672,[2]5.6887,[3]6.1942,[4]6.3359,` / `Final estimate: PPL = 6.3359 +/- 0.10017` | 2257 s |

`diff` of the two `[1]…[4]` lines: identical. `sha=fb7c8e9798f4+dirty` both.
Logs: `results/runs/i14-ub1-{off,on}/ppl-ctx12288-ub1-chunks4.log`.

**Precision note:** this `llama-perplexity` prints PPL with `%.4f` (`6.3359`) and the
error with `%.5f` (`0.10017`); a grep of both logs for any number written with more
than 4 decimals returns only `0.10017`. So 4 dp is the full printed precision — the
pair is equal at every digit the binary emits, and no higher-precision value exists
in the logs to quote.

## 6. Null KLD (`-c 512 --chunks 4`)

| tag | base env | test env | Mean KLD | max KLD | top-p |
|---|---|---|---:|---:|---:|
| `i14-kld-null` | SPARSE=0, FQ=2 | SPARSE=1, FQ=4 | **-0.000009** | 0.000001 | 100.000 % |

Verbatim lines from `results/runs/i14-kld-null/kld-test.log`:
```
Mean PPL(Q)                   :   5.950622 ±   0.473494
Mean PPL(base)                :   5.950698 ±   0.473502
Mean PPL(Q)/PPL(base)         :   0.999987 ±   0.000010
Mean PPL(Q)-PPL(base)         :  -0.000076 ±   0.000057
Mean    KLD:  -0.000009 ± 0.000000
Maximum KLD:   0.000001
99.9%   KLD:   0.000000
Median  KLD:  -0.000008
Same top p: 100.000 ± 0.000 %
```
`sha=fb7c8e9798f4+dirty`; log dir `results/runs/i14-kld-null/` (base logits
`$BENCH_ROOT/results/kld-base-i14-kld-null.kld`).

## 7. 128K decode pairs + GTT sampling (two one-sample points, r1 and r2)

`--pp 0 --tg 128 --reps 1 --kv q8_0`, depth 131072, `_fq=2` in **both** arms.
One sample per arm per round; **not** part of the 3-round medians above.
r1 order: `off`, `on`. r2 order: `on`, `off` (reversed, so a one-directional
drift trend cannot produce the delta).

| tag | env (SPARSE, FQ) | effective | t/s ± sd | sclk | sha | wall | log |
|---|---|---|---:|---|---|---:|---|
| `i14-off-128k-r1` | 0, 2 | A1 off / FQ stage2 on | 16.76 ± 0.00 | 2914/3000MHz | fb7c8e9798f4+dirty | 514 s | `results/runs/i14-off-128k-r1/` |
| `i14-on-128k-r1` | 1, 2 | A1 on / FQ stage2 on | 17.83 ± 0.00 | 2892/3000MHz | fb7c8e9798f4+dirty | 515 s | `results/runs/i14-on-128k-r1/` |
| `i14-on-128k-r2` | 1, 2 | A1 on / FQ stage2 on | 17.68 ± 0.00 | 2902/3000MHz | fb7c8e9798f4+dirty | 520 s | `results/runs/i14-on-128k-r2/` |
| `i14-off-128k-r2` | 0, 2 | A1 off / FQ stage2 on | 17.62 ± 0.00 | 2920/3000MHz | fb7c8e9798f4+dirty | 510 s | `results/runs/i14-off-128k-r2/` |

| pair | off | on | on − off | on vs off |
|---|---:|---:|---:|---:|
| r1 (`off` first) | 16.76 | 17.83 | +1.07 t/s | +6.38 % |
| r2 (`on` first) | 17.62 | 17.68 | +0.06 t/s | +0.34 % |

Same-arm drift between r1 and r2: `off` 16.76 → 17.62 (+5.13 %), `on` 17.83 → 17.68
(−0.84 %).

GTT sampling: `for f in /sys/class/drm/card*/device/mem_info_gtt_used; do cat "$f"; done`
at 1 Hz from before `run.py` launched until after it exited (only `card0` exists).
Raw 1 Hz series: `/tmp/opencode/iter14-matrix/gtt-i14-{off,on}-128k-r{1,2}.json`.

**Anchor caveat (all four rows):** the requested "after the model-report load-time
line" sample could not be taken as such. `bench/run.py` redirects the binary's stdout
to a file, so llama-bench's stdout is block-buffered: the `| model ...` table header
only reached the log file at process exit (511–512 s into each 510–520 s run), not at
load. The "post-load plateau" column is therefore the median of the 1 Hz samples at
t+30..120 s — the flat region after the load ramp (≈t+5 s) and before the depth fill
grows the footprint. The raw series is saved for any other window.

| tag | baseline (idle, before launch) | post-load plateau t+30..120 s (median [min, max]) | peak (1 Hz) | peak time | end (last sample at plateau level) | peak − plateau |
|---|---:|---:|---:|---|---:|---:|
| `i14-off-128k-r1` | 181.3 MB | 21.000 GiB [20.947, 21.000] | 21.326 GiB | 22:13:35 | 21.088 GiB (22:17:36) | +334.2 MB |
| `i14-on-128k-r1` | 259.7 MB | 21.029 GiB [20.969, 21.054] | 22.303 GiB | 22:20:56 | 21.468 GiB (22:26:15) | +1304.3 MB |
| `i14-on-128k-r2` | 558.3 MB | 21.368 GiB [21.196, 21.649] | 21.649 GiB | 22:38:35 | 21.537 GiB (22:38:37) | +288.3 MB |
| `i14-off-128k-r2` | 308.7 MB | 21.175 GiB [21.091, 21.381] | 21.381 GiB | 22:47:09 | 21.176 GiB (22:54:07) | +210.3 MB |

`mem_info_gtt_total` = 24000000000 bytes = 22.352 GiB.

| tag | 1 Hz samples | samples > total − 1 GiB | samples > total − 128 MiB |
|---|---:|---:|---:|
| `i14-off-128k-r1` | 513 | 0 | 0 |
| `i14-on-128k-r1` | 514 | 181 | 1 |
| `i14-on-128k-r2` | 519 | 54 | 0 |
| `i14-off-128k-r2` | 509 | 17 | 0 |

| quantity | off r1 | on r1 | on − off r1 | off r2 | on r2 | on − off r2 |
|---|---:|---:|---:|---:|---:|---:|
| baseline (MB) | 181.297 | 259.715 | +78.4 MB | 308.746 | 558.270 | +249.5 MB |
| post-load plateau (GiB) | 21.000 | 21.029 | +30.3 MB | 21.175 | 21.368 | +197.1 MB |
| peak (GiB) | 21.326 | 22.303 | +1000.3 MB | 21.381 | 21.649 | +275.1 MB |
| end (GiB) | 21.088 | 21.468 | +389.1 MB | 21.176 | 21.537 | +369.9 MB |

(In r2 the peak sample already lies inside the t+30..120 s plateau window — `on` at
22:38:35 is t+99 s, `off` at 22:47:09 is t+89 s after its own launch — which is why
r2's "peak − plateau" is small; in r1 the peaks lie outside it (off t+269 s, on
t+192 s). The definition is identical for all four rows; the 1 Hz series is the
authoritative record.)

---

## 8. Op correctness (freshly listed case strings)

The list invocation `python3 bench/run.py op i14-oplist $TOP FLASH_ATTN_EXT --dev ROCm0`
(perf mode, no `--case`) printed **225** `FLASH_ATTN_EXT(...)` case lines. It was
stopped at 22:34 after ~14 min because it had already printed both target cases
(lines 70 and 73) and had moved on to unrelated f16 cases; `run.py` then exited
`rc=2` with `error: op bench failed, see
results/runs/i14-oplist/op-FLASH_ATTN_EXT.log` (expected from the kill, recorded as
such). Log: `results/runs/i14-oplist/op-FLASH_ATTN_EXT.log`.

Printed case strings used, verbatim from that log:

- **(a)** `FLASH_ATTN_EXT(hsk=256,hsv=256,nh=2,nr23=[8,1],kv=16384,nb=1,mask=1,sinks=0,max_bias=0.000000,logit_softcap=0.000000,prec=f32,type_K=q8_0,type_V=q8_0,permute=[0,1,2,3],kv_view=0,v_is_view_of_k=0,n_kv_max=2051,q_head_padding=0,mask_heads=1,mask_padded=0)`
- **(b)** the same with `nb=4` (the dense twin): `FLASH_ATTN_EXT(hsk=256,hsv=256,nh=2,nr23=[8,1],kv=16384,nb=4,mask=1,sinks=0,max_bias=0.000000,logit_softcap=0.000000,prec=f32,type_K=q8_0,type_V=q8_0,permute=[0,1,2,3],kv_view=0,v_is_view_of_k=0,n_kv_max=2051,q_head_padding=0,mask_heads=1,mask_padded=0)`

**Filter wording, because the literal string cannot be passed:** `-p` in
`test-backend-ops` is a `std::regex` applied with `regex_search` to the case vars
(`tests/test-backend-ops.cpp:18036-18039`). In the printed string `nr23=[8,1]` is a
character class, so the literal printed string matches **0** cases (checked against
all 225 printed lines). The filters actually passed (via `run.py op --case`) were:

- (a) `nr23=\[8,1\],kv=16384,nb=1,.*n_kv_max=2051`
- (b) `nr23=\[8,1\],kv=16384,nb=4,.*n_kv_max=2051`

Each selects exactly one of the 225 printed cases, and the case line in each op log
reproduces the full printed string above.

| tag | env (SPARSE, FQ) | case | result | rc | log |
|---|---|---|---|---|---|
| `i14-opA-off` | 0, 2 | (a) nb=1 n_kv_max=2051 | 1/1 passed; 3/3 backends passed (ROCm0 OK) | 0 | `results/runs/i14-opA-off/` |
| `i14-opA-on` | 1, 4 | (a) nb=1 n_kv_max=2051 | 1/1 passed; 3/3 backends passed (ROCm0 OK) | 0 | `results/runs/i14-opA-on/` |
| `i14-opB-off` | 0, 2 | (b) nb=4 n_kv_max=2051 | 1/1 passed; 3/3 backends passed (ROCm0 OK) | 0 | `results/runs/i14-opB-off/` |
| `i14-opB-on` | 1, 4 | (b) nb=4 n_kv_max=2051 | 1/1 passed; 3/3 backends passed (ROCm0 OK) | 0 | `results/runs/i14-opB-on/` |

`sha=fb7c8e9798f4+dirty` for all four; wall 1–2 s each.

---

## 9. Session exit status

- 36/36 matrix rows `rc=0`; guard 4/4 `rc=0`; trace 2/2 `rc=0`; ppl 2/2 `rc=0`;
  kld 1/1 `rc=0`; 128K r1 2/2 `rc=0`; 128K r2 2/2 `rc=0`; op correctness 4/4 `rc=0`.
- `i14-oplist` `rc=2` (operator kill after both target cases were printed; see §8).
- No arm was refused by the guard; no OOM; no failure was retried or discarded.
- Process scan `CLEAN` before every job and after the last; `tuned-adm active` =
  `gpu-first`, `platform_profile` = `performance` at every check; `BENCH_ALLOW_BUSY`
  never set.
- Session console: `bench/results/tuning-evidence-iter14.log`.
  Scratch: `/tmp/opencode/iter14-matrix/` (`driver.py`, `extra128k.py`, `extra128k_r2.py`, `ops.py`,
  `precheck.py`, `rows.jsonl`, `tables.md`, `marginal_dt.md`, `gtt-table.md`,
  `gtt-i14-{off,on}-128k-r1.json`, `NOTE-a2-absent.md`).
- Raw per-run logs: `$BENCH_ROOT/results/runs/<TAG>/` for every tag in this file
  (`BENCH_ROOT=/var/home/fine/llama-swap/bench/direct`).
