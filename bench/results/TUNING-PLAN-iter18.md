# TUNING-PLAN iter18 — BF16-native mmproj vision graph

Status: plan (2026-12-16). Target tree:
`/var/home/fine/llama-swap/bench/direct/src/llama-fork-dual` (`llama-fork-dual`,
branch `iter16-a1b` at `89504443d`, clean; production `4245fa2a5`; baseline
upstream `330962f16d`). Stock reference tree:
`/var/home/fine/llama-swap/bench/direct/src/llama-upstream-dual` (`330962f16d`).
Shape: Qwen4-35B-A3B UD-IQ4_XS + Qwen4-35B-A3B-mmproj-BF16, `ROCm0` /
`gfx1152`, `-fa on`, `-c 8192`, `-ub 512`, single-turn image
`Describe this image in detail.` as in `bench/results/MMPROJ-PROBE-2026-12-14.md`.
Env gate: `MTMD_BF16_GRAPH` (`0`/unset = today's graph exactly, `1` = BF16
activation graph in the vision encoder, subject to checkpoint weights being
BF16 and the mmproj backend being CUDA/HIP).

## Target

**Chosen candidate: checklist §2 item 2, BF16-native vision encoder graph.**
The target is the mmproj vision graph, `tools/mtmd/mtmd-graph.cpp:355`
(`mtmd_graph::build_inp_raw`) and the graph context created at
`tools/mtmd/mtmd-graph.cpp:18-44`: the Qwen4 mmproj checkpoint is BF16 (log:
`n_embd 1152`, 27 layers, `projection_dim 2048`; file 860.98 MiB matches
BF16 layer weights), but `ggml_init` creates a default `compute_type = F32`
(`ggml/src/ggml.c:1687`) and every activation tensor is F32.

**Current share / achieved / roofline** (existing evidence, not the inventory
estimate). `bench/results/MMPROJ-PROBE-2026-12-14.md` measured `img1024.png`
(1024 image tokens) on `fb7c8e979`; `mm-a-default` reported
`image_encode_ms = 2050`, `prompt_eval_ms = 4971.73`, `eval_ms = 342.84`,
`total_ms = 6403.11` (post-load context time; `load_ms = 15930.70` separate).
The rocprofv3 vision window was **1957.78 ms GPU busy** (729 dispatches,
18 kernels) and matches the production vision path: the A1/A1b changes only
touch sparse F16 FA and q8_0 KV, neither of which is in this window (vision
uses dense F16 FA). Kernel budget:

| group | calls | ms | share of 1957.78 ms | roofline / note |
|---|---:|---:|---:|---|
| `flash_attn_ext_f16<72,72,64,1,...>` (MMA/WMMA, dense) | 27 | 780.26 | 39.9% | 2.087 TFLOP (2.319 TFLOP padded 72→80) → 2.68 TF/s math, 2.97 TF/s padded; practical f16 roof 4.3 TF/s ⇒ floor ~485 ms; deficit ~240–295 ms |
| rocBLAS BF16 GEMM (`Cijk_*BBS_BH*`, 3 variants) | 112 | 492.82 | 25.2% | ~4.46 TFLOP / 493 ms ≈ 9.05 TF/s ≈ 74% of vendor 12.29 TF BF16 peak |
| `k_bin_bcast<op_add(float,float)>` | 167 | 204.59 | 10.5% | F32 elementwise |
| `rope_vision<true,false,float>` | 54 | 156.17 | 8.0% | F32 elementwise |
| `convert_unary_cont_vec4<bf16,float>` + `<float,bf16>` | 220 | **133.41** | **6.8%** | 110+110 kernels: F32↔BF16 at every GEMM input/result |
| `unary_op_kernel<op_gelu(float)>` | 28 | 77.16 | 3.9% | F32 elementwise |
| `cpy_scalar<float→half>` (K/V casts) | 54 | 66.48 | 3.4% | strided permute-then-cast in `build_attn` |
| other (norm, cpy, copyBuffer, im2col…) | — | ~45 | ~2% | — |

The dominant raw deficit is the mask-less vision attention kernel (780 ms at
2.97 TF/s padded), but **checklist item 1 as written does not match the
source** and its proposed selector change is likely a regression (below).
The next largest *feasible* target is the F32/ BF16 mismatch: 133.4 ms of pure
BF16↔F32 conversion kernels plus ~468 ms of F32 elementwise traffic over a
graph whose checkpoint weights are already BF16; changing the graph compute
type removes the conversions and halves elementwise traffic while keeping the
same BF16 rocBLAS GEMMs.

### Candidate ranking (why item 2, and why not items 1 and 3)

1. **Item 1 — D=72 → tile attention: rejected for iter18 (premise stale).**
   - The D=72 F16 tile instance **does exist**:
     `ggml/src/ggml-cuda/template-instances/fattn-tile-instance-f16-f16-dkq72-dv72.cu:5`,
     wired at `fattn-tile.cu:21-28`, with AMD RDNA configs at
     `fattn-tile.cuh:257-262` (`ncols 2..64, nthreads 256, nbatch_fa 32`).
   - The selector does **not** send 40/72 to vec. `fattn.cu:1049`:
     `can_use_vector_kernel = Q->ne[0] <= 256 && Q->ne[0] % 64 == 0 && ...`
     — 72 fails `%64`, so vec is not selectable for D=72. For Qwen3VL vision
     attention (`tools/mtmd/models/qwen3vl.cpp:114-115`, mask is `nullptr`),
     `Q->ne[1] = n_patches = 4096 >= 128`, K/V F16, and `amd_wmma_available`
     is true on gfx1152 (`common.cuh:385-387`), so `fattn.cu:1150-1154`
     returns `BEST_FATTN_KERNEL_MMA_F16` via the mask-less vision branch. The
     trace kernel `flash_attn_ext_f16<72,72,64,1,false,false,false,f16,f16>`
     is the MMA template (`fattn-mma-f16.cuh:1847`) with config
     `ggml_cuda_fattn_mma_get_config_rdna(72,72,64)` (`nthreads 128,
     occupancy 2, nbatch_fa 64, nbatch_K2/V2 40, nstages 1`, `RDNA` config
     at `fattn-mma-f16.cuh:157`); it pads `DKQp = 80`
     (`fattn-mma-f16.cuh:1219,1336`).
   - The source comment at `fattn.cu:1150-1152` explicitly says the WMMA/MMA
     kernel is faster than tile for mask-less attention with many queries;
     the legacy tile kernel is not tensor-core based. Switching D=72 vision
     from MMA to tile is therefore expected to be neutral-to-negative, not a
     gain. The remaining ~240–295 ms attention deficit requires MMA config
     or padding work (kernel/config, not a selector switch); leave it out of
     iter18.
   - (40/72 are excluded from WMMA only in the masked/GQA/Volta/MFMA branches
     at `fattn.cu:1089,1129,1145`; the mask-less vision branch at
     `fattn.cu:1152` deliberately does not exclude them.)

2. **Item 3 — image-token prefill mask-vs-batch gap: rejected for iter18
   (measurement artifact; premise false for Qwen4 mmproj).**
   - Qwen4 mmproj is `PROJECTOR_TYPE_QWEN3VL`; `mtmd_decode_use_non_causal`
     (`tools/mtmd/mtmd.cpp:4903-4923`) returns `false` for it (only
     GEMMA4V/GEMMA4UV/GEMMA3/SENSENOVA_U1/DEEPSEEK4V return true), and the
     main model log confirms `causal attn = 1`, `non_causal_type = 0`
     (`mm-a-default.log:129,147`). There is **no 2D non-causal mask**.
   - Both arms use `n_batch = 2048` and `n_ubatch = 512`; the image chunk
     passes 1024 embeddings in one logical batch and `llama_context::decode`
     splits it into 512-token ubatches exactly like `llama-bench pp2048`.
     There is no 1024-vs-2048 effective batch difference.
   - The apparent `prompt_eval_ms = 4971.73` / 1040 tok (209 t/s) is a timer
     span artifact: the first text chunk is decoded (async, no sync) at
     `~0.17.897 s`, before `mtmd_batch_encode` starts at `0.17.934 s`; the
     context's `t_p_eval` starts at that first `decode` and is added at the
     first synchronize after the image decode and post-image text chunk
     (`synchronize()` in `src/llama-context.cpp:1013-1045`). Thus the 4971.73
     ms includes the **2050 ms mmproj encode** in the middle; subtracting it
     leaves ~2.92 s for ~1040 prefill tokens ≈ 356 t/s, matching the
     measured `pp2048` 391 t/s at d0 (`BENCHMARKS.md`). The printed `image
     decoded ... 1441 ms` is the wall around `llama_process` enqueue/partial
     work, not the synchronized main-model prefill. No split-mask-vs-batch
     arm is warranted.

3. **Item 2 — BF16-native encoder: chosen.** Largest remaining implementable
   deficit in the measured vision window (133.4 ms conversion kernels +
   ~468 ms F32 elementwise traffic over BF16 weights; see arithmetic below).
   It is one generic graph/backend mechanism, gated and off-by-default.

## Prior art

Checked 2026-12-16 via GitHub API/commit pages and direct source reads. The
planner session's shell tool was unavailable (permission denied), so `gh` and
`git merge-base --is-ancestor` could not be run; source-level verification was
done by reading the worktree files at the listed commits and the upstream
commit/path histories. No `#<n>` is to be used in commit messages.

| # | source / link | mechanism | measured / status | verdict |
|---|---|---|---|---|
| 1 | **PR #34737**, liangliangchang: https://github.com/ggml-org/llama.cpp/pull/34737; diff: https://github.com/ggml-org/llama.cpp/pull/34737.diff. **Now merged upstream** as commit `08c00f2becc85024ef5cb4d705e402bf9a65b0a0` (2026-12-15 18:41 UTC, "mtmd : cast F32 K/V to F16 before attention permutation") | In `mtmd_graph::build_attn`, cast F32 K/V to F16 **before** `ggml_permute` (contiguous cast, zero-copy permute), and skip the cast if already F16; keeps old path for non-FA | Open PR measured on **gfx1151 ROCm HIP** (same ISA family): Qwen3-VL-4B-Instruct F16 mmproj TTFT 696.23→667.39 ms (**−4.14 %**), MiniCPM-o-2.6 −2.63 %, Gemma-3-4B −1.33 %, Qwen3.5-35B −0.40 %; first token matched on all 7 models. Our MMPROJ trace shows the corresponding strided cast as 54 `cpy_scalar<float→half>` calls / **66.48 ms** (3.4 % of vision window). **Not in our worktree or upstream baseline**: both `tools/mtmd/mtmd-graph.cpp:578-587` still show permute-before-cast; merge timestamp is after our baseline (`330962f16d`)/handoff cutoff | **Adopt (upstream-first), but not a competing plan.** It is a separate, smaller, near-bit-exact cast-order win; it is also the natural ordering to use inside our env-gated BF16 `build_attn` branch. Expect it on the next rebase; if not rebased, it is the fallback/next target. Do not hand-write a different version |
| 2 | **PR #34436**, Jamarlli (open): https://github.com/ggml-org/llama.cpp/pull/34436 | Adds `ggml_prec_set_acc(cur, GGML_PREC_BF16)` to the **pixtral** `build_mm` to keep F16 mmproj matmuls from overflowing F16 → NaN | CUDA/LightOnOCR: 36–236 NaN tokens/page → 0; similarity 0.115→0.986; only pixtral projector; no performance claim; Qwen3VL graph uses BF16 weights and F32 activations and already computes BF16 GEMMs via `ggml_cuda_mul_mat_cublas` | **Not applicable as the target** (pixtral precision bug, not graph dtype / bandwidth). No Qwen3VL benefit; no homegrown conflict |
| 3 | **PR #31851** (merged 2026-11-08): https://github.com/ggml-org/llama.cpp/pull/31851 | Moved several `ggml_prec_set_acc` call sites to `GGML_PREC_BF16` to follow reference precision (incl. MiMoVL vision matmuls) | Precision annotation only; does not change tensor/dst type or remove F32↔BF16 conversion kernels | **Already upstream pattern; not the missing mechanism.** Confirms `GGML_PREC_BF16`/BF16 is the intended reference precision family, but our 90–133 ms conversion cost is from F32 activation/dst graph tensors |
| 4 | **PR #34423** (open): https://github.com/ggml-org/llama.cpp/pull/34423 | Vulkan Xe mask-less flash-attention prefill support (vision encoders) | A380 model-shaped attention −67 %, Qwen3-VL pp2048 +49 % | **Not our backend/ISA**; no HIP implementation; no adoption |
| 5 | **PR #21443** (open): https://github.com/ggml-org/llama.cpp/pull/21443 | Metal Qwen3-VL FA: 16 queries/threadgroup, 8 simdgroups, D=72/F16 gate | Metal large image encode −11 % (40.1→35.7 s), small −0.1 % | **Not HIP/RDNA**; no portable code to adopt; only confirms vision attention is a known bottleneck |
| 6 | `halo-box/strix-llama.cpp` (gfx1151, RDNA3.5) README/commits (checked 2026-12-16): https://github.com/halo-box/strix-llama.cpp | Current README carry-list covers HIP MMQ/MMVQ, GDN, FA "WMMA path for D=256 prefill at depth, Q8_0 KV tile kernel for decode", MoE fusion, etc.; no mtmd/mmproj/D=72 item in README or recent commit log checked | No multimodal graph/precision change found | **No adoptable implementation** |
| 7 | Merged upstream `tools/mtmd/mtmd-graph.cpp` history (GitHub path commits, top 15): latest entries are `08c00f2` (#34737), `#34738`, `#34638`, `#34034`, `#33178`, `#32960`, `#32995`, `#32491`, `#33377`; `#33377` is no_realloc (merged 2026-12-05, already in our base) | No merged commit sets a BF16 compute/dst type for the mtmd vision graph; only cast ordering and per-model precision annotations exist | **No existing full-graph BF16 implementation to port**; our gated change must be built, while adopting #34737's cast order |

Prior-art conclusion: test/adopt upstream `08c00f2becc8` (PR #34737) when the
tree is rebased (or use its exact cast-before-permute ordering in the gated
branch); it is not a substitute for the BF16 graph (it saves at most the
66.5 ms cast path and does not remove the 133.4 ms BF16↔F32 conversion
kernels or halve elementwise traffic). No open PR solves the BF16-native
vision graph; `#34436` is a different (pixtral precision) change.

## Change

**Gate.** `MTMD_BF16_GRAPH` (`0`/unset default = today's F32 graph exactly;
`1` = BF16 activation graph). Enable only when the mmproj vision checkpoint's
linear weights are `GGML_TYPE_BF16` (generic probe of the loaded weight
tensors, not a model name/shape) and the mmproj backend is CUDA/HIP; on any
other backend or non-BF16 checkpoint, log and leave F32 (no graph change).
No model/layer/expert/shape constants.

**Mechanism.** Call `ggml_set_compute_type(ctx0, GGML_TYPE_BF16)` in
`mtmd_graph::mtmd_graph` (`tools/mtmd/mtmd-graph.cpp:18-44`) after
`ggml_init`, before building the graph. `ggml_mul_mat`/`ggml_mul_mat_id` then
create BF16 results (`ggml/src/ggml.c:3469,3554`); with BF16 weights and BF16
activations `ggml_cuda_mul_mat_cublas` already computes BF16 on gfx1152
(`fast_bf16_hardware_available`, `ggml_cuda_cublas_preferred_type` returns
BF16 for RDNA3 at `ggml/src/ggml-cuda/mm.cu:81-92`) and writes the BF16
destination directly — the two 110-call BF16↔F32 conversion kernels
(`ggml_cuda_mul_mat_via_type`, `mm.cu:309-334` + `mm.cu:159` src1 convert)
disappear, and all downstream elementwise ops (residual adds, 2D RoPE, GELU,
norm) read/write 2-byte BF16 instead of 4-byte F32. The image input stays F32
(`build_inp_raw`, line 354-359; image pixels are F32); patch-embedding
im2col/mul_mat converts its F32 source to BF16 once at the stem.

**Files / exact locations (stage 1, ROCm/HIP target).**

| file | change |
|---|---|
| `tools/mtmd/mtmd-graph.cpp` | (a) ctor lines 18-44: read the env gate once (or via `mtmd_subcontext`/model capability) and call `ggml_set_compute_type(ctx0, GGML_TYPE_BF16)` only when enabled + BF16 weights + CUDA/HIP. Keep `build_inp_raw` (354-359) F32. (b) `build_attn` lines 558-628: when BF16 graph is active, cast K/V to F16 **before** `ggml_permute` (adopt #34737 ordering; skip cast when already F16), cast `q` (`q_cur` after permute, or before) from BF16 to F32 (`ggml_cast(..., GGML_TYPE_F32)`) because CUDA `FLASH_ATTN_EXT` supports only F32 Q (`ggml/src/ggml-cuda/ggml-cuda.cu:4011-4013`); flash-attn result is F32 (`ggml/src/ggml.c:5623`) so cast the reshaped `cur` back to BF16 before `wo`/residual add. Keep `ggml_prec_set_acc(cur, GGML_PREC_F32)` at line 592. When gate is off, keep the existing permute-then-cast code byte-for-byte (off path identical; upstream #34737 will supersede it on rebase) |
| `tools/mtmd/mtmd-subcontext.cpp` | Output readback `encode_batch` lines 3128-3152 and debug dump lines 3519-3542 assume `embeddings` is F32 (`ggml_backend_tensor_get` copies `ggml_nbytes` into `std::vector<float>` and size-checks `ggml_nelements`). For a BF16 graph output, cast final vision embeddings to F32 before return (generic: either add a final cast in the graph helper or read BF16 into a temporary and convert via `ggml_bf16_to_fp32`; keep the public out_embd F32 contract identical). Do not change decode/token paths |
| `ggml/src/ggml-cuda/ggml-cuda.cu` | `supports_op`: MUL_MAT/MUL_MAT_ID lines 3530-3535 currently reject any non-F32 dst under `GGML_USE_HIP`; allow `op->type == GGML_TYPE_BF16` for `GGML_OP_MUL_MAT` (and MUL_MAT_ID only if verified; vision uses MUL_MAT) so the BF16 graph runs on GPU rather than falling back to CPU. `GGML_OP_NORM` lines 3842-3844 currently requires F32 src0: allow BF16 src0 with `op->type == src0->type` and contiguous rows (the vision graph's LayerNorm). Verify/add support for BF16 `MUL`, `ADD`, `ROPE`, `UNARY` (GELU), `CPY`/casts, `IM2COL`+`MUL_MAT` stem path already present at lines 3715-3878, 3921-3925. `FLASH_ATTN_EXT` Q F32 requirement (line 4011-4013) stays; the graph casts Q F32 |
| `ggml/src/ggml-cuda/norm.cu` | `ggml_cuda_op_norm` lines 838-872 and `norm_f32`/`norm_f32_cuda` lines 5-63, 516-544: add BF16 load/store (and BF16 norm weight/bias if checkpoint stores them BF16; support both BF16 and F32 weight/bias or cast at graph builder if needed), accumulating mean/var in F32 and writing BF16, mirroring the existing BF16 `RMS_NORM` path (`rms_norm_load4/store4`, lines 100-120). This is required because `NORM_TYPE_NORMAL` LayerNorm (Qwen3VL) lowers to `GGML_OP_NORM` |
| `ggml/src/ggml-cuda/fusion.cu` | NORM+MUL(+ADD) fusion check lines 1174-1190 requires F32 today; extend the predicate to allow BF16 NORM/MUL/ADD when `norm->src[0]->type == norm->type == mul->type` and weight/bias types are supported, calling the BF16-capable `ggml_cuda_op_norm`; otherwise BF16 falls back to three unfused kernels and loses most of the norm gain. Keep the F32 branch untouched |
| `tests/test-backend-ops.cpp` | Add/ensure a BF16 `NORM` case (mirroring `test_rms_norm` BF16 cases at ~14433-14497) and BF16-dst `MUL_MAT` cases covering the vision GEMM shape (src0 BF16, src1 BF16/F32, dst BF16) if not already present; run `MUL_MAT`, `NORM`, `FLASH_ATTN_EXT` suites on `ROCm0`. Also `test-mtmd-impl`/`test-mtmd-c-api` build/pass |
| `tools/mtmd/mtmd-cli.cpp` | **Test-only** instrumentation commit (not part of the production diff/series): at `generate_response` lines 231-241, when `MTMD_DEBUG_TOKENS` is set, log each generated token id (`gen_token=<id>`) so greedy token equality is checked on token IDs, not only detokenized text. Apply the same test-only commit to the baseline-dbg binary for the once-only baseline capture |

**Off-path identity.** With `MTMD_BF16_GRAPH` unset/`0` (or non-BF16 weights/
non-CUDA backend), no `ggml_set_compute_type` call, old `build_attn` cast
order, old norm kernel path, and old output F32 path are used: graph node
list/types, numerics, and timings must match today's binary. The
`ggml-cuda.cu` `supports_op` / norm kernel additions are capability-only and
must not change any F32/DEFAULT graph selection; reviewer verifies the F32
branches and `bench/run.py k` control floor.

**Manifest/stack:** after acceptance, add the patch row (author ours; `no-pr`
until upstreamable), `patches/series`, `STACK.md`, and `HISTORY.md`; do not
open upstream PRs/comments or push in this iteration; never put `#<n>` in
future commit messages.

## Expected gain

Arithmetic from the existing MMPROJ trace (1957.78 ms GPU busy; 2050 ms
encode wall; post-load `total_ms` 6403.11 ms). Savings from removing F32
conversion kernels and halving elementwise traffic, minus new
attention-boundary casts:

| component | baseline ms | projected BF16 ms | saving |
|---|---:|---:|---:|
| BF16↔F32 conversions (220 kernels) | 133.41 | ~2 (stem only) | **~131** |
| K/V cast block (54 kernels; BF16→F16 contiguous via #34737 ordering, half read bytes) | 66.48 | ~15–25 | **~40–55** |
| `add` elementwise (167 calls, F32→BF16 bytes) | 204.59 | ~100–130 | **~75–105** |
| `rope_vision` (54 calls, F32→BF16) | 156.17 | ~110–130 | **~25–45** |
| `gelu` (28 calls, F32→BF16) | 77.16 | ~45–55 | **~22–32** |
| `norm` (55 calls, BF16 kernel + fused mul/add) | 29.86 | ~20–25 | **~5–10** |
| new attention Q F32 cast + output BF16 cast (54 casts) | 0 | ~15–25 | **−15 to −25** |
| **net encode** | **2050** | **~1715–1775** | **~275–335 ms = 13–16 % encode** |
| **post-load request (`total_ms`)** | **6403** | **~6068–6128** | **~4.3–5.2 % e2e** |

Even if only the conversion-removal + cast-order part materializes
(~170 ms), that is ~8 % encode and ~2.7 % post-load request; the bars below
are on the full request and the vision encode path, so the mechanism has
margin. **Confidence: medium** — the conversion kernel count and bytes are
certain from the trace; the elementwise bandwidth gain assumes BF16 kernels
are memory-bound (they may fall short of 2× traffic reduction), and the norm
fusion/backend support is real implementation risk. The gain is not claimed
from the inventory estimate.

## Test matrix

All GPU runs: **tester subagent only**, through `bench/run.py`/`bench/mmproj.py`
(which imports run.py's `package_busy()`/`gpu_busy()`, `execute`,
`systemd-run --user --scope -p MemoryMax=27G -p MemorySwapMax=0` guard and
`GGML_CUDA_ENABLE_UNIFIED_MEMORY=0`). Host standard must be verified first:
`tuned-adm active` = `gpu-first` (`/sys/firmware/acpi/platform_profile` =
`performance`, 65 W ceiling, CPU boost capped at 3.5 GHz). Never set
`BENCH_ALLOW_BUSY`; no build/quantize/`xz`/`zstd` during measurement. Pin the
existing harness `-t 7` on both arms (mmproj.py hardcodes `-t 7`; GPU encode
is not CPU-thread-bound, but the flag must be identical on both sides; do not
change the harness). `mmproj.py` passes the MMPROJ-PROBE base flags
(`-lv 4 -fa on -ngl 999 -t 7 -lm mmap -lzm on -ot per_layer_token_embd=CPU
--device ROCm0 -m Qwen4... -mm Qwen4...mmproj-BF16 -p "Describe this image in
detail." -n 8 -c 8192 -ub 512 --image ...`).

**Binaries / worktrees.**
- Baseline: `llama-fork-dual` at `89504443d` (record `llama-mtmd-cli`/`libmtmd`
  sha256 and `--version`; current build 2026-12-15 10:12). Capture the
  baseline greedy output once with a baseline-dbg build = `89504443d` +
  test-only `MTMD_DEBUG_TOKENS` commit (do not alter production baseline).
- Test: new branch `iter18-bf16-mmproj` in `llama-fork-dual` based on
  `89504443d`; production diff + same test-only token-log commit; dual-backend
  build (`bench/build_igpu.sh` canonical, report rc). Off arm is the same test
  binary with `MTMD_BF16_GRAPH=0`; on arm `=1`.
- Stock reference `llama-upstream-dual` at `330962f16d` is optional context
  only; the same-binary off/on control is the gate.

**Fixed image set (not committed).** Existing assets verified at
`/tmp/opencode/vision/`:
`img1024.png` (1024×1024), `img1024x256.png` (1024×256), `img512.png`
(512×512); also repo-tracked `tools/mtmd/test-1.jpeg` (fixed test asset).
Tester copies them once to `$BENCH_ROOT/results/runs/i18-images/` (or
`/tmp/opencode/i18-images/` if results dir is not writable), records
`sha256sum`, and reuses the same paths for every arm; never commit binaries.
Primary timing image: `img1024.png` (1024 image tokens, matches the probe).

**A. Timing A/B (same binary, env arm; interleaved/order-reversed).**
Primary shape `img1024.png`, `-n 8`, `-c 8192`, `-ub 512`, `--dev ROCm0`,
`--reps 5`. Three order-reversed rounds:
R1 `off→on`, R2 `on→off`, R3 `off→on` (each tag reps=5: 15 samples/arm).
Exact commands (tester fills `$BIN`, `$IMG`):
```bash
uv run bench/mmproj.py i18-r1-off "$BIN/llama-mtmd-cli" --image "$IMG1024" \
  --dev ROCm0 --ctx 8192 --n 8 --ub 512 --reps 5 \
  --env MTMD_BF16_GRAPH=0 -- --temp 0 --seed 42
uv run bench/mmproj.py i18-r1-on  "$BIN/llama-mtmd-cli" --image "$IMG1024" \
  --dev ROCm0 --ctx 8192 --n 8 --ub 512 --reps 5 \
  --env MTMD_BF16_GRAPH=1 -- --temp 0 --seed 42
# R2 reversed (on then off); R3 off then on, with matching tags
```
For secondary shapes (`img1024x256.png`, `img512.png`, `tools/mtmd/test-1.jpeg`)
run one order-reversed off/on pair each (`--reps 3`, same flags; interleave
off/on/on/off) as no-regression guards. Parse `summary.tsv`/note fields from
`bench/mmproj.py`; record `image_encode_ms`, `image_decode_ms`,
`prompt_eval_ms`, `eval_ms`, `total_ms`, `load_ms`, `image_tokens`, sclk/sd.
Use the post-load `total_ms` (from `llama_perf_context_print: total time`,
which starts after `llama_perf_context_reset` at warmup end and includes the
mmproj encode + image-token prefill + 7-token decode) as the end-to-end
vision-request metric, and `image_encode_ms` as the vision-path metric.
(Note: `prompt_eval_ms` also spans the encode because the pre-image text
chunk starts the context timer before `mtmd_batch_encode`; do not add
`image_encode_ms + prompt_eval_ms` — report both fields separately.)

**B. Greedy token equality (quality gate for mmproj).**
For each fixed image (`img1024.png`, `img1024x256.png`, `img512.png`,
`test-1.jpeg`), run deterministic greedy `-n 64 --temp 0 --seed 42` with
`MTMD_DEBUG_TOKENS=1` (test-only instrumentation):
- baseline-dbg binary, env off, **captured once** and stored under
  `$BENCH_ROOT/results/runs/i18-eq-base-<image>/`;
- test binary env `MTMD_BF16_GRAPH=0` and env `MTMD_BF16_GRAPH=1`;
extract `gen_token=` lists from logs and require exact token-ID equality for
all 64 tokens on every image between baseline-dbg and test-on, and between
test-off and test-on. Also capture `MTMD_DEBUG_EMBEDDINGS=<path>` on the
primary image for both arms and check no NaN/Inf (report cosine/mean diff for
information; equality is on greedy tokens, not embeddings).
```bash
uv run bench/mmproj.py i18-eq-base-img1024 "$BASE_DBG/llama-mtmd-cli" \
  --image "$IMG1024" --dev ROCm0 --ctx 8192 --n 64 --ub 512 --reps 1 \
  --env MTMD_DEBUG_TOKENS=1 -- --temp 0 --seed 42
uv run bench/mmproj.py i18-eq-off-img1024 "$BIN/llama-mtmd-cli" \
  --image "$IMG1024" --dev ROCm0 --ctx 8192 --n 64 --ub 512 --reps 1 \
  --env MTMD_DEBUG_TOKENS=1 --env MTMD_BF16_GRAPH=0 -- --temp 0 --seed 42
uv run bench/mmproj.py i18-eq-on-img1024 "$BIN/llama-mtmd-cli" \
  --image "$IMG1024" --dev ROCm0 --ctx 8192 --n 64 --ub 512 --reps 1 \
  --env MTMD_DEBUG_TOKENS=1 --env MTMD_BF16_GRAPH=1 -- --temp 0 --seed 42
```

**C. Op/backend tests (implementer + tester).**
```bash
bench/run.py op i18-mulmat-bf16 "$BIN/test-backend-ops" MUL_MAT --test --dev ROCm0
bench/run.py op i18-norm-bf16   "$BIN/test-backend-ops" NORM   --test --dev ROCm0
bench/run.py op i18-fattn       "$BIN/test-backend-ops" FLASH_ATTN_EXT --test --dev ROCm0
```
(Use the allowed test filter/case if the full suites are too slow; the
MUL_MAT/NORM BF16 cases and the full `FLASH_ATTN_EXT` test suite are
required — kernel selection is unchanged, but attention inputs now cross the
BF16→F16 cast path.)

**D. Text-path guard (generic backend code touched).** Same-binary KLD
control (`-c 512 --chunks 4`, KV fixed, same flags):
```bash
bench/run.py k i18-kld-control "$BIN/llama-perplexity" "$BIN/llama-perplexity" \
  --env-base MTMD_BF16_GRAPH=0 --env-test MTMD_BF16_GRAPH=1
```
Expected same-binary control floor (mean 0.000000 / max ~4.3e-5 / top-p
100 %), proving the F32 text path is unchanged. Also record `test-mtmd-impl`
and `test-mtmd-c-api` results from the implementer's build.

**Trace limitation.** There is no approved `bench/run.py p` vision trace path
(`p` drives `llama-bench`; `bench/mmproj.py` only parses printed timings). A
targeted `rocprofv3 --kernel-trace` run under the same container/guard
convention as `MMPROJ-PROBE-2026-12-14.md:280-285` may be run once on the
primary image if the tester needs kernel attribution, saved under
`/tmp/opencode/`/run results (never committed), but it is not required for
accept; do not invent a throwaway benchmark script. If a harness vision-trace
mode is later wanted, it is separate plan work.

## Accept criteria

1. **Speed bar (no exception pre-registered — see below).**
   - Primary vision-path metric `image_encode_ms` (`bench/mmproj.py` value):
     **≥2 % faster** on `img1024.png` for `MTMD_BF16_GRAPH=1` vs `=0`, both
     order directions positive across the 3 order-reversed rounds (15
     samples/arm; report mean ± 95 % CI and per-round paired deltas).
   - End-to-end metric `total_ms` (post-load `llama_perf_context_print` total
     time, mmproj encode + image-token prefill + 7-token decode):
     **≥2 % faster** in both order directions (expected ~4–5 %).
   - Guards: `prompt_eval_ms` no regression (expected to fall with encode),
     `eval_ms` and `load_ms` no regression; secondary image shapes no encode
     regression outside noise (one reversed pair, `--reps 3`); `image_tokens`
     identical.
   - **No TUNING-ROLES exception is pre-registered**: the BF16 graph is not
     bit-exact, so the bit-exact/strictly-removes-work/capacity exception
     cannot be used; if speed fails the ≥2 % bars, the plan is rejected (not
     accepted on faith).
2. **Quality (hard gate).** Exact greedy token equality (all 64 generated
   token IDs, `--temp 0 --seed 42`) on **all** fixed images between
   baseline-dbg (captured once at `89504443d`) and test binary
   `MTMD_BF16_GRAPH=1`, and between test binary off/on. Any token mismatch =
   reject (do not accept a "closer to reference" argument; if BF16 changes
   greedy output, stop and return to planner). Embeddings from
   `MTMD_DEBUG_EMBEDDINGS` must be finite (no NaN/Inf). Text-path same-binary
   KLD control at the control floor (mean ~0, max ~4.3e-5, top-p 100 %).
3. **Tests/backend.** Build rc=0, dual-backend build succeeds; `MUL_MAT`
   (`--test --dev ROCm0`), `NORM` (`--test --dev ROCm0`, including the new
   BF16 case), and full `FLASH_ATTN_EXT` (`--test --dev ROCm0`) pass;
   `test-mtmd-impl`/`test-mtmd-c-api` pass; off path (`MTMD_BF16_GRAPH=0`)
   produces today's graph/numerics/timings (reviewer checks branch and
   baseline/off KLD + eq-off match).
4. **Generic / process.** No model/layer/expert/shape hardcoding; condition is
   checkpoint weight dtype BF16 + CUDA/HIP backend + env gate; env gate
   default off; no upstream PRs/comments/pushes; no `#<n>` in commit
   messages; manifest/STACK/HISTORY updated only after acceptance; fixed
   images live outside git (record sha256).

## Risks and what would prove the plan wrong

- **Numerics:** BF16 activations/norm accumulation change vision embedding
  values; any greedy-token mismatch on the fixed images proves the quality
  hypothesis wrong → reject; do not retune tolerances or add a shape/model
  exception. (Qwen4 BF16 mmproj is itself implicated in an open upstream
  vision-accuracy report #34457, so treat token equality as strict.)
- **Backend support:** `ggml_cuda` currently rejects BF16 MUL_MAT dst on HIP
  (`ggml-cuda.cu:3530-3534`) and has no BF16 LayerNorm; if enabling the
  cublas/rocBLAS BF16-output path is wrong or slower than the current
  BF16-temp+F32-convert path, the 133 ms conversion saving evaporates.
  Falsifier: kernel trace / timing shows conversions not removed or GEMM
  slower; then reject/return to plan.
- **Elementwise kernels:** BF16 `add`/`rope`/`gelu` may be conversion-bound or
  slower per element (and norm fusion disabled); if net encode gain is
  <8 % (conversion removal alone) or `total_ms` <2 %, the Amdahl hypothesis
  is wrong → reject and re-rank.
- **Graph-boundary casts:** Q F32 cast, output BF16 cast, and unfused norm
  mul/add can eat the gain; if the measured encode does not improve ≥2 % on
  both order directions, stop (implement→plan) rather than adding
  micro-branches.
- **Off-path leak:** a global `supports_op`/kernel change must not alter F32
  graphs; if KLD or `eq-off` differs from baseline, reject/fix before any
  speed claim.

## Next if it fails

Return to planner with the raw evidence; re-rank rather than improvise.
- **If greedy token equality fails (quality):** reject BF16 graph; next
  target is **upstream merged PR #34737 cast-order backport** (commit
  `08c00f2becc8`, bit-exact/ first-token-match, gfx1151 measured −4.14 %
  TTFT, our trace 66.5 ms cast path) as its own small iteration, then
  elementwise/attention kernel work; do not weaken the quality gate.
- **If speed is below 2 % / backend BF16 record path is unsupported:** reject
  this mechanism; next target is the upstream cast-order change first, then
  re-profile the vision window (attention D=72 MMA config/padding study as a
  kernel/config plan — not the stale selector-to-tile item; consider
  `text`/prefill sparse threshold from CHECKLIST §9 separately, as it is the
  larger text-prefill deficit). If norm fusion is the only blocker, revise
  the plan for BF16 norm/fusion without changing numerics, not a new target.
