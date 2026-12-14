# Benchmarks

Numbers that this fork actually stands behind. Every row names the command that
produced it, the config it was measured under, and the binary's commit. If a
number here disagrees with the code, the number is the bug (`AGENTS.md` rule 9).

**Last updated: 2026-12-14** (prefill/VK from suite `cfg1214r5` on the 7-patch
build; HIP decode re-measured on the 8-patch build `fb7c8e979`, 2026-12-14).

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

## Upstream master vs ours, 2026-12-13

Both builds dual-backend (Vulkan + HIP), same upstream base `d6affb538`:

- **upstream** — `src/llama-upstream-dual`, no patches
- **ours** — `src/llama-fork-dual`, `patches/series` (7 patches) on the same base,
  head `14c8f565c`

Command: `bench/run.py suite cfg1214r5 --plan bench/suite.json --only prefill,tg`.

### Prefill, `pp2048` (t/s)

| depth | ours HIP | upstream HIP | ours Vulkan | upstream Vulkan | ours vs upstream (HIP / VK) |
|---:|---:|---:|---:|---:|---:|
| 0 | **401.1** | 356.0 | 360.9 | 357.3 | +12.6 % / +1.0 % |
| 16K | **295.7** | 271.9 | 281.0 | 275.8 | +8.8 % / +1.9 % |
| 64K | **265.7** | 154.9 | 248.8 | 187.6 | **+71.5 % / +32.6 %** |
| 128K | **234.3** | 98.8 | 226.1 | 153.9 | **+137.1 % / +46.9 %** |

All rows within ±1.6 % sd except `pp2048@d0` ours HIP (±4.2, 1.0 %).

### Decode, `tg128` (t/s)

| depth | ours HIP | upstream HIP | ours Vulkan | upstream Vulkan |
|---:|---:|---:|---:|---:|
| 8K | **22.49** | 18.05 | 21.28 | 21.12 |
| 16K | **22.28** | 15.85 | 20.92 | 20.43 |
| 64K | **20.20** | 8.55 | 19.18 | 19.59 |

The Vulkan and upstream columns are the `cfg1214r5` run on the 7-patch build.
The ours-HIP column is the 8-patch build (`fb7c8e979`, `_fq`, gate
`GGML_CUDA_MMVQ_FQ=2`): three order-reversed rounds per depth, `-r 5`, same
profile, sd <= 0.5. Before `_fq` the same binary read 20.38 / 20.12 / 18.68 on
the same day; the prefill rows above are unchanged by it (the path declines at
`ncols_dst != 1`, verified by two order-reversed 16K pairs and one 64K pair). Command: `run.py b abs <tag> <bin> <depth> --pp 0
--tg 128 --dev ROCm0 --reps 5`. Before it, ours HIP read 18.22 / 15.78 / 8.58
and collapsed with depth.

The collapse was the q8_0 decode falling back to the dense vector kernel: the
sparse tile is gated off for quantized K/V below a GQA ratio of 12, tuned on
gfx1100/gfx1201, and this model is GQA 8. On RDNA3.5 the gate now allows GQA 8
at `n_kv >= 8192`; same-binary A/B with `GGML_CUDA_FA_TILE_DECODE=12` as the
control gives +11.6 % / +26.9 % / +113.5 % at 8K/16K/64K. Evidence and the trace:
`bench/results/DECODE-FA-GATE-2026-12-13.md`.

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
ours — the HIP-vs-Vulkan difference is identical in both builds, and q8_0→q4_0
is the KV type's own cost. PPL: HIP 5.9507, Vulkan 6.0018.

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

- **The depth curve is the sparse patches.** Upstream loses 43 % from 16K to 64K
  on HIP (271.9 → 154.9) and 44 % on Vulkan (275.8 → 153.9); ours loses 10.1 %
  and 11.5 %. At 128K the split is larger still (upstream HIP 98.8).
- **HIP leads Vulkan on prefill at every depth** in this build: +4.5 % at 0K,
  +5.2 % at 16K, +6.8 % at 64K, +3.6 % at 128K. The earlier "Vulkan ahead at
  64K" reading came from `pp512` and from the tagged build; do not reuse it.
- **HIP decode is now flat with depth** (20.33 / 20.03 / 18.32 t/s at 8K/16K/64K
  against Vulkan's 21.28 / 20.92 / 19.18): a consistent 4-5 % gap instead of the
  old 15 % at 8K and 55 % at 64K. The fix is the 7th patch; the residual is the
  intrinsic vector-kernel gap and the non-attention kernels (`CHECKLIST.md` §3).
- `#33585` (HIP q8_0 signedness, upstream) costs ~3.4 % on this shape; it is a
  correctness fix, so the base is not pinned to recover the speed.
- Prefill is not bandwidth-bound: 16K prefill moves 38 GB/s of the ~89 GB/s
  achievable (`results/MEMORY-BW-SOURCES-2026-12-13.md`), so instruction and
  launch count are the lever.
- Method history and rejected arms: `bench/results/TUNING-VERDICT-iter9.md`,
  `bench/results/DEPTH-VS-STOCK-2026-12-13.md`.
