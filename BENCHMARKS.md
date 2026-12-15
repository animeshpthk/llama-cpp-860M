# Benchmarks

Numbers that this fork actually stands behind. Every row names the command that
produced it, the config it was measured under, and the binary's commit. If a
number here disagrees with the code, the number is the bug (`AGENTS.md` rule 9).

**Last updated: 2026-12-15** (full suite `cfg1215r5` on the rebased 8-patch
build `bb24a6211` and upstream `330962f16d`, incl. 128K decode; shipped-gate
decode arm `cfg1215r5-ship-tg128-*`, same day).

## Host and shape

| | |
|---|---|
| GPU | AMD Radeon 860M, gfx1152, 8 CU / 4 WGP, 22.35 GiB GTT |
| CPU / RAM | 8-core Zen 5, 30 GiB |
| Stack | kernel 7.3.6, RADV Mesa 26.2.8, ROCm 10.2 (HIP 7.17) |
| Model | Qwen4-35B-A3B UD-IQ4_XS, 19.11 GiB, 39.36 GiB with the Q8_0 engram |
| Shape | `pp2048` at depth, `tg128` for decode; `-fa on -ngl 999 -ctk q8_0 -ctv q8_0` |
| Runtime | `-lm mmap -lzm on -ot per_layer_token_embd=CPU`, `GGML_CUDA_ENABLE_UNIFIED_MEMORY=0` |
| Bounds | `systemd-run --scope -p MemoryMax=27G -p MemorySwapMax=0` |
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

## Upstream master vs ours, 2026-12-15

Both builds dual-backend (Vulkan + HIP), same upstream base `330962f16d`:

- **upstream** — `src/llama-upstream-dual`, no patches (detached at `330962f16d`),
  `libggml-hip.so` sha256 `c60d5840…a67808e`
- **ours** — `src/llama-fork-dual`, `patches/series` (8 patches) on the same base,
  head `bb24a6211`, `libggml-hip.so` sha256 `d0c5cc87…effc71`

Command: `bench/run.py suite cfg1215r5 --plan bench/suite.json` (full matrix:
all four builds, prefill 0/16K/64K/128K, decode 8K/16K/64K/128K, KLD pairs;
`-r 5`). Suite arms run with the code's default env (all gates off by default);
the shipped-gate `ours-hip` decode arm was measured after the suite on the same
binary. All values are means over 5 reps with 95 % CI (see above); the relative
sd is ≤ 1.7 % on every row.

### Prefill, `pp2048` (t/s)

| depth | ours HIP | upstream HIP | ours Vulkan | upstream Vulkan | ours vs upstream (HIP / VK) |
|---:|---:|---:|---:|---:|---:|
| 0 | **391.1** ± 3.2 | 350.9 ± 2.9 | 356.4 ± 1.0 | 360.2 ± 1.5 | +11.5 % / −1.0 % |
| 16K | **298.4** ± 0.6 | 269.2 ± 1.5 | 281.7 ± 0.6 | 278.5 ± 0.9 | +10.9 % / +1.1 % |
| 64K | **267.1** ± 1.1 | 153.1 ± 1.2 | 254.6 ± 0.6 | 188.7 ± 1.7 | **+74.5 % / +34.9 %** |
| 128K | **236.6** ± 1.7 | 96.1 ± 0.4 | 226.8 ± 0.8 | 154.6 ± 3.1 | **+146.3 % / +46.7 %** |

![prefill pp2048 by depth, cfg1215r5](bench/docs/plots/cfg1215r5-pp2048-by-depth.svg)

### Decode, `tg128` (t/s)

| depth | ours HIP (shipped gates) | ours HIP (suite default) | upstream HIP | ours Vulkan | upstream Vulkan |
|---:|---:|---:|---:|---:|---:|
| 8K | **23.12** ± 0.17 | 20.23 ± 0.21 | 20.72 ± 0.27 | 21.99 ± 0.05 | 22.05 ± 0.05 |
| 16K | **22.65** ± 0.06 | 20.02 ± 0.04 | 19.78 ± 0.05 | 21.14 ± 0.06 | 21.13 ± 0.05 |
| 64K | **20.49** ± 0.10 | 18.28 ± 0.06 | 15.62 ± 0.06 | 19.62 ± 0.07 | 19.58 ± 0.04 |
| 128K | **17.96** ± 0.06 | 16.39 ± 0.11 | 12.39 ± 0.06 | 17.40 ± 0.21 | 16.96 ± 0.12 |

![decode tg128 by depth, cfg1215r5](bench/docs/plots/cfg1215r5-tg128-by-depth.svg)

The shipped-gate column is `GGML_CUDA_MMVQ_FQ=2 GGML_CUDA_FA_SPARSE_QUANT_KV=1`
(the shipping stages of the two decode gates on this build). Supplemental
command per depth: `bench/run.py b abs cfg1215r5-ship-tg128-d<depth>
<ours-hip>/llama-bench <depth> --pp 0 --tg 128 --reps 5 --kv q8_0 --dev ROCm0
--env GGML_CUDA_MMVQ_FQ=2 --env GGML_CUDA_FA_SPARSE_QUANT_KV=1`. The suite-default
columns have both gates off, which is why ours-HIP trails Vulkan at 8K there;
with the shipped gates HIP leads Vulkan at every depth.

### Quality (upstream `llama-perplexity --kl-divergence`, `-c 512 --chunks 4`)

| comparison | mean KLD | max | top-p |
|---|---:|---:|---:|
| ours HIP vs upstream HIP | **−0.000009** | 0.000001 | 100.000 % |
| ours Vulkan vs upstream Vulkan | **−0.000000** | 0.000055 | 100.000 % |
| ours HIP vs itself (control) | −0.000009 | 0.000001 | 100.000 % |
| ours Vulkan vs itself (control) | −0.000000 | 0.000055 | 100.000 % |
| HIP vs Vulkan, ours | 0.023563 | 0.629821 | 93.039 % |
| HIP vs Vulkan, upstream | 0.023563 | 0.629821 | 93.039 % |
| KV q8_0 → q4_0, HIP *(context, not a gate)* | 0.030683 | 1.077027 | 93.137 % |
| KV q8_0 → q4_0, Vulkan *(context, not a gate)* | 0.029341 | 1.561789 | 94.020 % |

The series is numerically identical to upstream on both backends: the patched
build lands on the same-binary control floor. The two non-zero families are not
ours — the HIP-vs-Vulkan difference is identical in both builds (a backend
difference, see `bench/docs/METHOD.md` cross-backend note), and q8_0→q4_0 is
the KV type's own cost. PPL: HIP 5.9507, Vulkan 6.0018.

Commands: `run.py logits` once per (build, kv), then `run.py k --base-kld <file>`
per pair, which is what `suite --plan` does (`bench/suite.json`, `logits.pairs`).

## How these were measured

Canonical entry point: `bench/run.py` (fixed flags, in-run clock sampling, one
row per run in `results/runs/<TAG>/summary.tsv`).

```
bench/run.py suite  <tag> --plan bench/suite.json   # the full matrix + KLD
bench/run.py b abs  <tag> <bin> <depth>             # one number
bench/run.py b pair <tag> <binA> <binB> <depth>     # A B B A, order-reversed
bench/run.py p      <tag> <bin> <depth>             # trace + ubatch bins (<= 16K)
bench/run.py op     <tag> <bin> <OP> --case "..."   # single-kernel signal
bench/run.py k      <tag> <base> <test>             # KLD vs saved/other logits
```

Fixed: `-p 2048 -n 0 -d DEPTH -r 5 -fa on -ngl 999 -t 7 -lm mmap -lzm on
-ot per_layer_token_embd=CPU -ctk q8_0 -ctv q8_0`, `GGML_CUDA_ENABLE_UNIFIED_MEMORY=0`,
`systemd-run MemoryMax=27G`. HIP runs use the bundle runtime (`run.py bundle`);
`--host` runs a host build with no ROCm; `p` uses the container for `rocprofv3`.

`-r 5` matters: with `-r 3` the median is the 2nd sample and lands in the clock
ramp. The same 16K row read 283.7 ±19.0 at `-r 3` and 298.7 ±0.7 at `-r 5`.

## History

| date | tag | base | shape | HIP 64K | Vulkan 64K | config |
|---|---|---|---:|---:|---:|---|
| 2026-12-12 | `igpu-20261212` | `0528f5a21c` | pp512 | 146.7 | 175.0 dense / 232.9 sparse | balanced, `-r 3` |
| 2026-12-13 | `igpu-20261213` | `5fc99e8f5` | pp2048 | 221.5 | 241.8 | balanced, `-r 3` |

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
  upstream HIP; ours Vulkan is −1.0 % against upstream Vulkan (patch 2 is the
  only Vulkan-visible patch; `_fq`, A1 and the FA/GDN patches are HIP-only).
- **Decode with the shipped gates (`_fq=2` + A1=1) is 9.6–14.3 % above the
  suite-default gates** on `ours-hip` (23.12 / 22.65 / 20.49 / 17.96 vs 20.23 /
  20.02 / 18.28 / 16.39 at 8K/16K/64K/128K) and leads Vulkan at every depth
  (+5.1 / +7.1 / +4.4 / +3.2 %). Without the gates HIP trails at 8K (−8.0 %).
- **128K decode** (new row, `-r 5`): shipped HIP 17.96 t/s vs upstream HIP
  12.39 (+45.0 %), Vulkan 17.40 vs 16.96 (+2.6 %); default-gate HIP 16.39
  (+32.3 % vs upstream). The 64K→128K drop is 12.3 % on ours HIP (20.49→17.96)
  and 20.7 % on upstream HIP (15.62→12.39).
- **`#33585`** (HIP q8_0 signedness, upstream) costs ~3.4 % on this shape; it is
  a correctness fix, so the base is not pinned to recover the speed.
- **Prefill is not bandwidth-bound**: 16K prefill moves 38 GB/s of the ~89 GB/s
  achievable (`results/MEMORY-BW-SOURCES-2026-12-13.md`), so instruction and
  launch count are the lever.
- Method history and rejected arms: `bench/results/TUNING-VERDICT-iter9.md`,
  `bench/results/DEPTH-VS-STOCK-2026-12-13.md`.
