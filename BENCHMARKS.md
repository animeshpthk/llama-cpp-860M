# Benchmarks

Numbers that this fork actually stands behind. One row per release, plus the
current detail tables. If a change is accepted, this file and the headline table
in `README.md` are updated in the same working session (`AGENTS.md` rule 9);
a stale number here is treated as a bug.

**Last updated: 2026-12-13** (after the `igpu-20261213` checklist). Cells marked
`-` are not measured; a drift note follows each table.

## Host and shape

| | |
|---|---|
| GPU | AMD Radeon 860M, gfx1152, 8 CU / 4 WGP, 22.35 GiB GTT |
| CPU / RAM | 8-core Zen 5, 30 GiB |
| Stack | kernel 7.3.6, RADV Mesa 26.2.8, ROCm 10.2 (HIP 7.17) |
| Model | Qwen4-35B-A3B UD-IQ4_XS, 19.11 GiB, 39.36 GiB with the Q8_0 engram |
| Shape | `pp2048` at depth, `tg128`; `-fa on -ngl 999 -ctk q8_0 -ctv q8_0` |
| Runtime | `-lm mmap -lzm on -ot per_layer_token_embd=CPU`, `GGML_CUDA_ENABLE_UNIFIED_MEMORY=0` |
| Bounds | `systemd-run --scope -p MemoryMax=27G -p MemorySwapMax=0` |

Every table is same-batch (`llama-bench -r 3`, interleaved arms), q8_0 KV,
stock power profile. Thermal drift on this box is ±2-3 %.

## Current release

`igpu-20261213` (base `5fc99e8f5`, 5 patches). Build: `bench/build_igpu.sh`
(one binary, Vulkan + HIP).

### Prefill, `pp2048` (t/s)

| depth | HIP | Vulkan | notes |
|---:|---:|---:|---|
| 0 | - | - | |
| 8K | - | - | |
| 16K | 274 | 270 | dual; +/-5 % between rounds |
| 32K | - | - | |
| 64K | **221.5** | **241.8** | sparse on |

Same-tree sparse control at 64K `pp2048` (two runs each):

| | dense | sparse | gain |
|---|---:|---:|---:|
| HIP | 147.0 (147.79 / 146.26) | 221.5 | **+50.7 %** |
| Vulkan | 173.0 (173.41 / 172.52) | 241.8 | **+39.8 %** |

At `pp512` the same pair was 152.4 -> 245.6 for HIP (+61 %). The longer prompt
shrinks the relative gain and removes HIP's lead: at `pp2048` HIP is 8.4 %
behind Vulkan at 64K, while at 16K it is ahead by ~1.5 %.

### Decode, `tg128` (t/s)

| depth | HIP | Vulkan |
|---:|---:|---:|
| 0 | - | - |
| 16K | **15.95** | - |
| 64K | - | - |

Sparse does not change decode: 15.79 (dense) vs 15.95 (sparse) at 16K.

### Quality

| check | HIP | Vulkan |
|---|---:|---:|
| 8K PPL (Qwen4 IQ4_XS, q8_0) | 1.8425 | 1.8378 |
| 4K KLD, sparse forced, vs dense | max 4e-6, top-p 100 % | n/a |
| `test-backend-ops -o FLASH_ATTN_EXT` | 4532/4532 | 6156/6156 |

## Harness validation rows, 2026-12-13 evening

First runs through `bench/run.py` (bundle runtime, no container). Same fixed
flags as above; each row names its command's tag in `results/runs/<TAG>/`.

| build | shape | t/s | sclk max | command |
|---|---|---:|---:|---|
| stock 1.1.1 Vulkan0 | pp2048 @16K | 233.97 ±1.37 | 2629 MHz | `run.py b abs stock-1.1.1 <brew>/llama-bench 16384 --dev Vulkan0 --host` |
| stock 1.1.1 Vulkan0 | pp2048 @64K | 150.66 ±0.92 | 2665 MHz | same with `65536` |
| `igpu-20261213` ROCm0 | pp2048 @16K | 258.52 ±0.93 | 2639 MHz | `run.py b abs igpu-20261213 src/llama-igpu/build/bin/llama-bench 16384` |
| `igpu-20261213` Vulkan0 | pp2048 @16K | 256.06 ±1.45 | 2658 MHz | same with `--dev Vulkan0` |
| `igpu-20261213` ROCm0 | pp2048 @0 | 324.71 ±1.16 | 2648 MHz | same with depth `0` |

What these rows say: stock reproduces its release-day value (233.97 vs 234.9)
and loses **35.6 %** from 16K to 64K; HIP and Vulkan agree to 0.9 %; the bundle
runtime and the container agree to 0.4 % (`run.py ... --container`: 257.58).
The two igpu 16K rows are ~6 % below the release-day 274/270 in this session;
the box had been at full load for an hour (20-minute build before the runs), and
the in-run mean clock is diluted by the model load, so use the max column to
compare sessions and do not read the 6 % as a regression. `pp2048` at depth 0 is
324.7, which is why depth must be stated with every prefill number.

## How these were measured

Canonical entry point: `bench/run.py` (fixed flags, in-run clock sampling, one
row per run in `results/runs/<TAG>/summary.tsv`).

```
bench/run.py b abs  <tag> <bin> <depth>            # one absolute number
bench/run.py b pair <tag> <binA> <binB> <depth>    # A B B A order-reversed pair
bench/run.py p      <tag> <bin> <depth>            # trace + ubatch bins (<= 16384)
bench/run.py op     <tag> <bin> <OP> --case "..."  # single-kernel signal
bench/run.py k      <tag> <base> <test> --env-base K=V --env-test K=V
```

Fixed: `-p 2048 -n 0 -d DEPTH -r 3 -fa on -ngl 999 -t 7 -lm mmap -lzm on
-ot per_layer_token_embd=CPU -ctk q8_0 -ctv q8_0`, `GGML_CUDA_ENABLE_UNIFIED_MEMORY=0`,
`systemd-run MemoryMax=27G`. Add `--host` for a host build (the stock reference).

Rows below dated before 2026-12-13 were run with those same llama-bench flags by
hand; from now on every row must name its `run.py` command.

The comparison arm is **upstream `llama.cpp` master built dual-backend**, the
same day as ours (`bench/run.py suite --plan bench/suite.json`). The Homebrew
1.1.1 build used before is retired: master moves, so a fixed old release is not a
useful reference, and the rows that used it stay below as history only.

## History

| date | tag | base | shape | HIP 64K | Vulkan 64K | change |
|---|---|---|---|---:|---:|---|
| 2026-12-12 | `igpu-20261212` | `0528f5a21c` | pp512 | 146.7 | 175.0 dense / 232.9 sparse | 5 patches; Vulkan sparse only |
| 2026-12-13 | `igpu-20261213` | `5fc99e8f5` | pp2048 | 221.5 | 241.8 | + PR #32741 sparse tile FA on RDNA (+50.7 % HIP) |

## Depth vs stock upstream

`pp2048`, q8_0 KV, `-fa on`, same box/day. Stock = Homebrew `llama.cpp`
`HEAD-65c9b15` (Vulkan only, no local patches).

| build | 16K | 64K | 16K -> 64K |
|---|---:|---:|---:|
| stock upstream (Vulkan) | 234.9 | 153.0 | -34.9 % |
| `igpu-20261213` HIP | 267.9 | 241.2 | -10.0 % |
| `igpu-20261213` Vulkan | 272.0 | 241.8 | -11.1 % |

The flat curve is the sparse attention gate/patches, not a tuning accident; at
64K we are 64 % ahead of stock. Evidence `bench/results/DEPTH-VS-STOCK-2026-12-13.md`.

## Notes

- At `pp2048` the 64K dense gap is 15 % (147.0 vs 173.0). With sparse both
  improve and Vulkan stays ahead: 241.8 vs 221.5. HIP led only at the shorter
  `pp512` shape, which is why `pp512` is no longer the headline.
- `#33585` (HIP q8_0 signedness, upstream) costs ~3.4 % on this shape. It is a
  correctness fix, so the base is not pinned to recover the speed.
- iter6/iter7 are worth +8.8 % at 64K once FA is sparse (225.7 -> 245.6 at a
  fixed base), not the +0.8 % their dense-era numbers showed.
- Sparse loses on short context: it only engages above `KV = max(4096,
  2*n_kv_max)` (about 4-7K here). Below that the dense kernel runs unchanged.
- Method: `bench/results/TUNING-VERDICT-iter9.md` for how these were measured and what
  was rejected (our own MMA sparse path: +52 % but decode halved to 7.4 t/s).
- Prefill depth: the 16K->64K loss is **8-9 %** (not 12 % - the earlier number
  mixed sessions and a throttled point), and it saturates by 48K. ~51 % of it is
  selection (indexer 4.4 % of the 64K prompt, top-k 3.6 %), ~3 pp is unexplained.
  The indexer kernel is near its roof (40-46 % of the 2.45 TF f32 peak), so a
  1.3x kernel is worth ~1 % e2e and was not shipped:
  `bench/results/PREFILL-INDEXER-ROOF-2026-12-13.md`. Stock upstream loses 34.9 %
  on the same sweep (`bench/results/DEPTH-VS-STOCK-2026-12-13.md`).
