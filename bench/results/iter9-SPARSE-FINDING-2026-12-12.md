# iter9 finding — Qwen4 attention is sparse, and only Vulkan exploits it

2026-12-12. Two measurements and one code fact that re-rank the iteration.

## 1. The Vulkan sparse patch is worth +30 %, not +15 %

`patches/sparse-prefill.patch` (issue #33836) does not change any kernel. It
extends upstream's existing sparse-mask scheduling from decode to prefill:
upstream only takes the GQA compact-row layout when `N <= 8`; the patch also
takes it when the mask carries a sparse hint (`n_kv_max > 0`) and
`KV >= max(4096, 6*n_kv_max)`. Then each token gathers only its own
`<= n_kv_max` cells instead of the dense kernel scanning all KV per row tile.

Same dual binary (`igpu-20261212`), Qwen4 IQ4_XS, q8_0 KV, `-p 512 -d 65536 -r 3`,
Vulkan0, interleaved:

| arm | t/s | total ms | implied FA |
|---|---:|---:|---:|
| sparse on | 228.99 | 2236 | ~0.53 s |
| sparse off | 175.58 | 2916 | ~1.21 s |
| sparse on (repeat) | 236.78 | 2162 | ~0.46 s |

**+30 to +35 % e2e at 64K**, FA time down 2.3-2.6x.

Consequence: the recorded "Vulkan is +19.3 % over HIP at 64K (174.97 vs 146.65)"
is **dense vs dense**. `174.97` is the sparse-*off* arm to within noise. Against
the Vulkan users actually run (sparse on), HIP is **~59 % behind** at 64K, not
19 %.

## 2. HIP ignores the hint entirely, but the kernel already exists

`ggml/src/ggml-cuda/fattn.cu:233` gates the sparse MMA path on

```cpp
(GGML_CUDA_CC_IS_NVIDIA(cc) && turing_mma_available(cc)) || amd_mfma_available(cc)
```

`amd_mfma_available` is false on RDNA (no MFMA), so gfx1152 always takes the
dense kernel and attends every KV row, then masks the result.

What that hides:

- `ggml_cuda_flash_attn_ext_mma_f16_may_use_sparse` (`fattn-mma-f16.cuh:1836`)
  already lists `(DKQ=256, DV=256, ncols1=1, ncols2=8)` and
  `(DKQ=256, DV=256, ncols1=8, ncols2=8)`.
- The case function (`fattn-mma-f16.cuh:2131-2151`) instantiates **both** the
  sparse and dense kernel under that `if constexpr`, so the sparse WMMA kernel
  for 256/256 is **already compiled into the binary we ship**.
- The index builder `ggml_cuda_flash_attn_ext_compact_mask`
  (`fattn.cu:105`) and the `use_sparse` launch plumbing are backend-generic and
  already run on CDNA.

So this is not a port. It is the arch predicate plus the env gate. The iter8
experiment (`GGML_HIP_FA_SPARSE_RDNA`) patched the *tile* gate, whose sparse body
is `#ifndef GCN`, which is why it produced `NO_DEVICE_CODE` and not a result.

## 3. Why it matters for iter9's target

The pipeline was sized against a dense kernel: roofline says the serialized
staging is 24 % of cycles, so at most ~1.24x on FA (+9 % e2e), and the 32-row
shape is rejected on arithmetic. The sparse path removes 2.3-2.6x of the *work*
at 64K, which is not reachable by any amount of pipelining.

Ranking for iter9, revised:

1. **Enable sparse MMA on RDNA3_5** (env-gated, default off). Predicate change,
   kernel already compiled, numerics equal to dense-masked attention (only
   masked-out cells are skipped; summation order differs).
2. Pipeline (64-row double buffer at `nbatch_K2=120`) on the *residual* dense
   work, if 1 leaves enough.
3. Locality work: still no target; the sweep showed a flat marginal cost.

## Experiment in flight

Worktree `src/llama-hip-fa` (`hip/iter8`), `fattn.cu` predicate changed to allow
`amd_wmma_available` under `GGML_HIP_FA_SPARSE_MMA=1`, with a one-line stderr
diagnostic of `n_kv`, `n_kv_max`, `ncols1/2` and the decision. Test: 64K
`pp512`, HIP on vs off, same binary, `-r 3`.

## 4. Result: the predicate works, +58 % at 64K

Same binary (`src/llama-hip-fa/build-fa`), Qwen4 IQ4_XS, q8_0 KV, ROCm0,
`-p 512 -d 65536 -r 3`, `UM=0`.

| arm | t/s | total s | implied FA s |
|---|---:|---:|---:|
| `GGML_HIP_FA_SPARSE_MMA` off | 145.84 | 3.51 | 1.79 |
| on | **230.13** | 2.23 | **0.51** |

**+57.8 % e2e, FA 3.5x faster**, and the HIP number now matches sparse-Vulkan
(228.99 / 236.78). FA falls from 51 % of the 64K prefill to 23 %; the residual is
the 1.72 s of non-FA work.

Diagnostic from the run: `n_kv_max = 2051` at every depth (512, 7K, 53K, 64K) --
the model's selected-cell budget is constant, so the gather does not grow with
context. The gate first fires at `n_kv >= 4102` (7K on the fill).

| depth | n_kv | n_kv_max | sparse |
|---:|---:|---:|---|
| fill start | 512 | 771 | no |
| mid fill | 7168 | 2051 | yes |
| deep fill | 53248 | 2051 | yes |
| measured | 66048 | 2051 | yes |

Not yet gated: KLD/PPL equality, `test-backend-ops`, decode (the same predicate
also enables the single-query gather at `fattn.cu:824`).

## 5. Arm matrix: the open PRs are not equivalent, #32741 wins

All arms on the same base (`igpu-20261212`, `bf20001a4`), Qwen4 IQ4_XS,
q8_0 KV, ROCm0, `-p 512 -d 65536 -r 3`, `UM=0`.

| arm | t/s | vs dense | numerics |
|---|---:|---:|---|
| dense (tag base) | 152.38 | - | reference |
| ours: MMA sparse (`GGML_HIP_FA_SPARSE_MMA`) | 231.26 | +51.8 % | 8K PPL 1.8386 (shift, reproducible) |
| #33992 (kv_rows MMA, row-list route) | 228.76 | +50.1 % | not gated |
| **#32741 (tile sparse + masking kernel)** | **241.87 / 249.36** | **+61.2 %** | 4K KLD max 4e-6, 8K PPL 1.8425 (exact) |
| ours + #32741 | 227.49 | +49.3 % | - |

Readings:

- The three changes are **alternative routes to the same work removal**, not
  additive. #33992 (~ours) and #32741 are within 6 % of each other; #32741 is the
  fastest.
- **Combining ours with #32741 is worse than #32741 alone.** Our predicate makes
  the MMA path sparse-capable, and that path is selected first, preempting the
  faster tile-sparse path. So do not ship both without re-ordering the dispatch.
- **#32741 is numerically exact**: 4K KLD `max 4e-6`, top-p 100 %, and 8K PPL
  identical to dense (1.8425). Ours shifts 8K PPL to 1.8386 reproducibly; the
  forced-512 KLD is clean, so the deviation lives at depth in the MMA gather.
  Nothing in that justifies carrying ours when a faster exact route exists.
- No dense-path regression from #32741: 512-token prefill at d0 is 349.54 vs
  345.11 for the dense build (+1.3 %, within drift).

Decision: **carry #32741 in `patches/series`, drop the MMA enablement from the
series.** Keep `GGML_HIP_FA_SPARSE_MMA` in the experiment worktree only, as the
fallback route for shapes where the tile kernel is not selected (untested).

Caveat: #32741 is an unmerged PR authored by IMbackK (depends on #30370, already
merged). Carrying it in the fork series follows the same pattern as #34371:
`format-patch` of the PR head, manifest row with `pr:32741`, rebase-check covers
it. Do not open a competing upstream PR; the work is theirs.
