# TUNING-EVIDENCE iter18 — BF16-native mmproj vision graph

Plan: `bench/results/TUNING-PLAN-iter18.md`. Review: `TUNING-VERDICT-iter18.md`
(accept for the approved matrix after revise). Measured worktree:
`/var/home/fine/llama-swap/bench/direct/src/llama-fork-dual`, branch
`iter18-bf16-mmproj` at `784d22660` (production `0e20ba4dd` + revise
`784d22660`; test-only `e1bf075c3` only adds `MTMD_DEBUG_TOKENS` logging in
`mtmd-cli.cpp`). Baseline-dbg `7d5bc543d` = `89504443d` + test-only commit.
Gate `MTMD_BF16_GRAPH` is off by default; off path was byte-identical to baseline
in the equality check (base vs off embeddings sha256 match).

Binaries/shas:
- test `llama-mtmd-cli` sha256 `a59e629e567252880c4252ab8e37bdbbac142239744f9ce5fbfc50c12cc100bc`
  (`--version` commit `784d22660`); `libmtmd.so` `960f4c8f...`; `libggml-hip.so`
  `6fbb7bdf...`; `test-backend-ops` `6076a9f9...`.
- baseline-dbg `llama-mtmd-cli` sha256 `b8d2e8ac...` (commit `7d5bc543d`).
- All runs: `gpu-first`, `performance`, `MemoryMax=27G`, no CPU-heavy job,
  `BENCH_ALLOW_BUSY` never set.

## 1. Quality gates (hard gate)

Exact greedy token equality (`-n 64 --temp 0 --seed 42`, four fixed images;
`MTMD_DEBUG_TOKENS=1`; raw logs `i18-eq-{base,off,on}-<shape>`):

| image | base==off | base==on | off==on |
|---|---|---|---|
| img1024 | true | **false** | **false** |
| img1024x256 | true | **false** | **false** |
| img512 | true | **false** | **false** |
| test-1.jpeg | true | **false** | **false** |

`img1024` diverges at token 5 (off/base token 5 = 728, on token 5 = 264); the
other images diverge too. All four images fail the plan's exact-token gate.

Embeddings (`MTMD_DEBUG_EMBEDDINGS`, img1024, shape 1024×2048 F32):
- base and off are byte-identical (`eb42c835...`, 8,388,616 B).
- on is finite (no NaN/Inf), all values BF16-representable, sha `ffb1115c...`;
  mean abs diff 0.001092, max abs 0.051086, per-token relative L2 median 2.78 %,
  overall relative L2 3.64 %, cosine 0.999337. A literal final BF16 round of the
  base embeddings gives only 0.17 % relative L2; the graph drifts ~21× more by
  rounding every elementwise op across 27 layers (not NaN/corruption).

Text KLD control (same binary, `-c 512 --chunks 4`, q8_0 KV):
`run.py k i18-kld-control` mean KLD −0.000009 ± 0.000000, max 0.000001,
top-p 100 %, PPL base 5.950698 vs test 5.950622. `llama-perplexity` does not
load mmproj, so this only proves the generic text path is unchanged; it does not
gate vision numerics.

Op tests (test binary `test-backend-ops`, ROCm0):
`MUL_MAT --case type_dst=bf16` 22/22, `NORM` 108/108, `NORM_MUL_ADD` 102/102,
`FLASH_ATTN_EXT` full 4546/4546; `test-mtmd-impl` 30 tests/895 assertions and
`test-mtmd-c-api` pass (implementer). Logs `i18-{mulmat,norm,norm-mul-add,fattn}`.

## 2. Clock-ramp finding and harness fix

Original single-image timing gave noisy results and a misleading whole-process
`sclk mean` (`~1.5–1.8 GHz` mean because the ~18–20 s model load is included).
A timestamped `--clock-trace` diagnostic (`i18-clk-off/on`) showed the first
encode starts near ~1.8–2.0 GHz and only averages ~2.28–2.37 GHz over the
~2.4 s encode (max ~2.7 GHz); the following image decode reaches ~2.9 GHz.
Loading the image **twice** in one process (first encode warms, second encode
measured) put the second encode at steady **~2.95–2.97 GHz** (clock traces
`i18-warm-*`, `i18-hot-*`).

Harness changes in this session:
- `bench/run.py` `ClockSampler` now keeps timestamped samples and accepts an
  interval.
- `bench/mmproj.py` adds `--warmup-images N` (prepend N untimed copies of the
  image in the same `llama-mtmd-cli` process and report the last image's
  encode/decode/token timings) and `--clock-trace` (0.1 s timestamped sclk JSON).

## 3. Timing: cold vs hot (primary img1024, n8, ctx8192, ub512)

`MTMD_BF16_GRAPH=0` vs `=1`. Cold = single image (original Stage A1, raw tags
`i18-r{1,2,3}-*`); hot = `--warmup-images 1` (raw tags `i18-hot-r{1,2,3}-*`).
Each round `--reps 5`, order-reversed R1 off→on, R2 on→off, R3 off→on.

### Cold (first image; ramp-limited, noisy)

| round | off encode ms | on encode ms | encode Δ | off total ms | on total ms | total Δ |
|---|---:|---:|---:|---:|---:|---:|
| R1 off→on | 2521.80 ±171.02 | 2417.60 ±63.78 | +4.13 % | 7532.49 | 7221.19 | +4.13 % |
| R2 on→off | 2439.40 ±57.92 | 2356.40 ±63.14 | +3.40 % | 7268.89 | 7086.59 | +2.51 % |
| R3 off→on | 2548.40 ±142.26 | 2410.80 ±124.99 | +5.40 % | 7360.13 | 7396.59 | −0.50 % |
| mean | 2503.20 | 2394.93 | **+4.33 %** | | | |
| mean encode sclk (whole process) | `1591/1623/1561 MHz` | `1601/1538/1553 MHz` | | | | |

Cold `total_ms` is not both-directions ≥2 % (R3 flips sign).

### Hot (second image, steady ~2.95–2.97 GHz encode)

| round | off encode ms | on encode ms | encode Δ | off 2-image total ms | on 2-image total ms | total Δ |
|---|---:|---:|---:|---:|---:|---:|
| R1 off→on | 1887.60 ±15.92 | 1835.80 ±18.38 | +2.74 % | 11846.12 | 11793.63 | +0.44 % |
| R2 on→off | 1877.00 ±8.83 | 1821.00 ±11.51 | +2.98 % | 11926.06 | 11854.99 | +0.60 % |
| R3 off→on | 1894.80 ±27.16 | 1845.20 ±40.02 | +2.62 % | 11946.84 | 11952.73 | −0.05 % |
| mean | 1886.47 | 1834.00 | **+2.78 %** | 11906.34 | 11867.12 | +0.33 % |

Hot encode is positive ≥2 % in all three order directions (2.62–2.98 %), at a
verified mean encode clock of ~2950–2970 MHz per rep. Hot two-image `total_ms`
is only ~0.3 % faster and flips sign in R3; this is not a single-image e2e
metric and also fails the plan's ≥2 % e2e bar. The warm steady-state encode win
is ~46–52 ms; expected savings from the plan (275–335 ms) did not materialize.

## 4. Decision

Under the approved plan's hard gates the BF16-native vision graph is **not
accepted**: exact greedy equality fails on 4/4 images and the e2e timing bar is
not met. Per owner decision (2026-12-16), the patch is **kept experimental,
default-off** on branch `iter18-bf16-mmproj` (`784d22660`), not added to
`patches/series`, `manifest.tsv`, `suite.json`, or upstream. Official Qwen4
weights are BF16 but cannot be run on this box as an external reference; the
F32 llama.cpp baseline is not proven gold standard (upstream #34457 reports
Qwen4 vision issues). Before either dropping or upstreaming it, run an
independent quality experiment with synthetic images of known ground truth
(PIL colors/shapes/counts/text, 20–50 images, temp=0, gate off/on), scoring task
correctness rather than only text difference, and reconsider only if equal or
better accuracy justifies the ~2.8 % encode gain.

Raw runs: `$BENCH_ROOT/results/runs/i18-{r1,r2,r3}-{off,on}` (cold),
`i18-hot-r{1,2,3}-{off,on}` (hot), `i18-eq-*` (equality), `i18-{mulmat,norm,
norm-mul-add,fattn}` (ops), `i18-kld-control` (KLD), `i18-clk-*`/`i18-warm-*`
(clock diagnostics), `i18-images/` (fixed image copies + embeddings).
