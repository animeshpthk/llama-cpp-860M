# Vulkan tuning handover

## Goal

Make the Vulkan matmul kernels faster for all models. Start with Qwen4-35B-A3B
IQ4_XS on gfx1152 because that is what we can profile, but the change must be a
generic tiling / occupancy / dispatch improvement, not a shape hack for one
GGUF. If the ops get faster, every model using them gets faster.

Quality is not negotiable. Every numeric change goes through
`kld_upstream.sh`; the patched build must match the same-binary control
(mean KLD 0, max 4.3e-5, top-p 100%) or stay at the 0.0114 re-batching floor.

## Model

Qwen4-35B-A3B IQ4_XS. `qwen4exp.block_count = 41`, but
`nextn_predict_layers = 1`: block 40 is the MTP layer and is **not executed**
(the loader warns about its unused `nextn`/`hc_*` tensors). The used model is
**40 layers**: 10 full-attention (indices 3, 7, 11, 15, 19, 23, 27, 31, 35, 39)
and 30 recurrent GDN, a 1:3 attention:GDN ratio. `full_attention_interval = 4`, `compress_ratios = 4` at
the full-attention layers, `indexer_top_k = 2048`. The full attention has 16 q
heads, 2 KV heads and head_dim 256; the GDN layers carry the recurrent state.

Ignore block 40 in layer counts and kernel work. The MTP layer is out of scope
for now.

## Branch and tree

- Base branch: `igpu` (`d3178706c4` + KV fast-path PR `c10119e4e` + sparse
  prefill `63dea6ee9`). Tuning branch: `vk/tune4` off `igpu`.
- Worktrees: `src/llama-igpu` is the A/B base; `src/llama-tune4` is the tuning
  tree. Do not touch the other branches.
- Build (both trees):
  ```
  cmake -S src/llama-tune4 -B src/llama-tune4/build -G Ninja \
    -DCMAKE_BUILD_TYPE=Release -DGGML_VULKAN=ON -DGGML_NATIVE=ON \
    -DLLAMA_BUILD_SERVER=ON -DLLAMA_CURL=OFF
  cmake --build src/llama-tune4/build --target \
    llama-bench llama-server llama-perplexity test-backend-ops -j16
  ```
- Stock config only: balanced profile, `power_dpm_force_performance_level=auto`.
  Do not touch the power profile; that is personal tuning and out of scope.
- Never let a build run during a benchmark arm; wait for the previous run.

## Where the time goes now

64K prefill, keeper, stock, `GGML_VK_PERF_LOGGER=1`, median block over 36
blocks. The last block is the final 4-token step, not the prefill; the parser
now groups by op type and uses the median block.

| op | time | achieved | roofline | fraction |
|---|---:|---:|---:|---:|
| `FLASH_ATTN_EXT` | 20.3% | 13.3 TFLOPS* | 12.3 TFLOPS FP16 | 66% sparse / 53% dense, time-weighted |
| `LIGHTNING_INDEXER` | 11.8% | | | |
| `MUL_MAT_ID iq4_xs` (MoE gate_up) | 11.1% | 3.04 TFLOPS | 128 GB/s stream | ~45% of achievable |
| `MUL_MAT q5_K` (dense FFN) | 9.8% | 3.5 TFLOPS | 24.6 TOPS int8 | 14% |
| `MUL_MAT_ID q4_K` (MoE down) | 6.6% | 2.57 TFLOPS | stream | |
| `GATED_DELTA_NET` | 4.8% | | | |
| `MUL_MAT q8_0` variants | ~8% | 3.3-5.0 TFLOPS | | |
| `MUL_MAT q6_K` | 3.1% | 2.7 TFLOPS | | |
| `MUL` / `TOP_K` / `RMS_NORM_MUL` / `HC_POST` | ~9% | | | |

The MoE is **17.7%** of prefill and streams 142.6/151.0 MB per op at
56.8/46.3 GB/s (128 peak). It is **bandwidth-bound**, not 1.5% of int8.

*The FA reported GFLOPS is dense-equivalent: sparse skips blocks but the
logger still counts them, so 13.3 TFLOPS is an overcount (it exceeds the 12.3
peak). Time-weighted over the 137 prefill blocks: sparse 8.14 TFLOPS (66%),
dense 6.49 (53%); median block 7.26/5.75 (59%/47%); deepest dense block 8.21
(67%). The old 87% was the 4-token last block (10.7/12.3). **FA is back in
scope.**

Decode 64K is the matvec class: `MUL_MAT_VEC q8_0` 19.9%, `q6_K` 16.5%, `q5_K`
10.7%, indexer 8.5%, get_rows 8.1%, MoE 13.7%, FA 2.9%. Sparse vs dense
prefill: FA 19.1% at 7.26 TFLOPS vs 22.5% at 5.75; sparse reduces the FA cost,
the matvec/MoE class stays the bottleneck.

Iteration 1 (committed on `vk-tune`): MMQ ID dead-row skip; MoE gate_up
-11.2% (single-op -14%), q4_K down -2.4% (single-op -11%), end-to-end +0.5%
(noise), GPU time -1.2%, KLD control-identical, 1518/1518 tests.

Iteration 2 (rejected, no code): `amdgpu_top` during the single iq4_xs MoE op
reads 24.1 GB/s at 66% duty, ~36 GB/s duty-corrected, against the 29.8 GB/s the
op needs if every weight byte is read once. The 64-byte-burst hypothesis is
falsified; a cross-type sweep shows time tracks unpack cost, not bytes. The
narrow-BN ID tile (BM=128, BN=32/64, own `BK_STEP`, `constant_id 13`) builds and
is numerically inert, but the server says BN=32 is 12-14% slower and BN=64 is
-4.1% gate_up / +6.6% down: a wash. MoE **tile** tuning is plateaued; the gap
to the matvec rate (57/46 vs ~105 GB/s) is a barrier/latency limit.

## Roofline rules

- Compute-bound (GEMM, MMQ, FA): FP32 6.144 TFLOPS, FP16 12.3 TFLOPS,
  int8 dot 24.6 TOPS. The FA is at 87% and is the reference.
- Matvec (n small): bandwidth-bound. Achieved fraction must be computed against
  `128 GB/s * intensity`, not against the int8 TOPS. A 4-column matvec has an
  intensity of ~10 FLOP/byte, so its ceiling is ~1.25 TFLOPS.
- Rank by deficit = `time * (roofline - achieved)`, using the correct roofline
  for the shape. The MoE is the largest absolute deficit; the tall-skinny q6_K
  matvec is the worst relative.

## Current ranking (igpu, 2026-12-11)

- 64K prefill (KV fast-path build, before sparse): FA 24.5%, q8_0 12.5%, MoE
  iq4_xs 12.2%, q5_K 11.4%, MoE q4_K 7.3%.
- 8K prefill on `igpu` (sparse on): MoE iq4_xs 19.2%, q8_0 13.6%, FA 12.6%,
  q5_K 12.4%, q4_K 11.0%.
- FA grows with depth (3.4 TFLOPS at 8K, ~5.9 at 64K), so it is the
  long-context target even when MoE leads a shallow prompt. Rank by the target
  context, not by one depth.

## Target order

1. **FA at long context** (24.5% at 64K, 12.6% at 8K; 53-66% of FP16 peak).
   The fork already has the UMA/FA2-style knobs: `double_block_rows` on UMA
   RDNA3, `flip` for f16 KV, 16-col blocks at hsk>=256, split-K/interleave,
   f16acc. Sweep those on 512x67k q8_0 (env: `GGML_VK_DISABLE_COOPMAT`,
   `GGML_VK_FORCE_FA_FLIP`, `GGML_VK_DISABLE_FA_FLIP`), then a generic
   selection change; a structural rewrite only if it stalls.
2. **Dense `MUL_MAT q8_0` / `q5_K`** (13.6/12.4% at 8K, ~3.5 TFLOPS).
3. **MoE structural change** (19.2% at 8K; 57/46 GB/s vs ~105). Tile knobs are
   exhausted; needs K-parallel/persistent workgroups or a row streamer.
4. `LIGHTNING_INDEXER` is no longer a target: #33937 merged the 1D `k_tile`
   and the BT=32 gain collapsed to +1.1% at 64K.

Decode's worst op is `MUL_MAT_VEC q6_K`/`q8_0` at 142-166 GFLOPS and
`MUL_MAT_VEC f32` at 34.8; same bandwidth/latency story with n=1.

## Files

- `ggml/src/ggml-vulkan/ggml-vulkan.cpp`: `get_mmq_*`, `get_mmvq_*`,
  `get_fa_tuning_params*`, the dispatch and the per-arch tables.
- `ggml/src/ggml-vulkan/vulkan-shaders/`: `mul_mm*.comp`,
  `mul_mat_vec*.comp`, `mul_mat_id*`, the dequant shaders.
- `ggml/src/ggml-vulkan/ggml-vulkan-types.h`: pipeline state and context fields.
- `tests/test-backend-ops.cpp`: the op test matrix; add a shape that covers
  whatever you change.

The two existing patches that touch the same area are `p32585` (FA split-K) and
`p34011` (command buffer reuse); the keeper has them. Keep changes generic;
`device->uma`, `num_cu`, `subgroup_size` and `coopmat` are better keys than a
device name. A `RDNA3_5` enum is possible but only if the data shows values
RDNA3 cannot share.

## Docs and references

- **Khronos:** `VK_KHR_cooperative_matrix`, `VK_KHR_shader_integer_dot_product`,
  `VK_EXT_subgroup_size_control`, the memory model and synchronization
  chapters, the Vulkan Guide, and the validation best-practices layer.
  - https://registry.khronos.org/vulkan/specs/latest/html/vkspec.html
  - https://docs.vulkan.org/guide/latest/
  - https://github.com/KhronosGroup/Vulkan-ValidationLayers/blob/main/docs/best_practices.md
- **AMD, ISA:** RDNA3.5 (gfx1152) reference guide,
  https://gpuopen.com/download/rdna35_instruction_set_architecture.pdf ;
  RDNA3, https://gpuopen.com/download/rdna3-shader-instruction-set-architecture-feb-2023.pdf .
- **AMD, performance:** RDNA performance guide,
  https://gpuopen.com/learn/rdna-performance-guide/ ; occupancy explained,
  https://gpuopen.com/learn/occupancy-explained/ ; large thread groups,
  https://gpuopen.com/learn/optimizing-gpu-occupancy-resource-usage-large-thread-groups/ .
- **AMD, platform:** RDNA3.5 system optimization (gfx1150/1151/1152, GTT/TTM),
  https://rocm.docs.amd.com/en/latest/reference/system-optimization/rdna3-5.html ;
  `amdgpu` kernel docs, https://docs.kernel.org/gpu/amdgpu/ ; the `gpu_metrics`
  table `amdgpu_top` reads,
  https://gitlab.freedesktop.org/drm/amd/-/blob/master/drivers/gpu/drm/amd/include/kgd_pp_interface.h .
- **AMD, profilers:** RGP, https://gpuopen.com/rgp/ ; `umr`,
  https://gitlab.freedesktop.org/tomstdenis/umr ; `perf`. These need host root
  (debugfs / `perf_event_paranoid`), which we do not have yet.
- **llama.cpp:** `docs/build.md` (Vulkan), `docs/ops/Vulkan.csv`, the
  `ggml/src/ggml-vulkan/` source, the MMQ / `MUL_MAT_ID` PRs (#25494, #31045,
  #31764, #28415, #33172), the rejected epilogue PR #33412, PR #30738 and
  issue #33836.
  - https://github.com/ggml-org/llama.cpp/blob/master/docs/build.md
  - https://github.com/ggml-org/llama.cpp/blob/master/docs/ops/Vulkan.csv
  - https://github.com/ggml-org/llama.cpp/tree/master/ggml/src/ggml-vulkan
- **Local:** the shaders and dispatch code in `src/llama-vk-tune/ggml/src/ggml-vulkan/`,
  the local `docs/ops/Vulkan.csv`, and `results/vulkan-attribution*.txt`.
- **Tools:** `spirv-dis` / `spirv-val`, `shaderc` / `glslc`, `amdgpu_top`.

**gfx1152 hardware (Radeon 860M):** 8 CUs, wave32/64, 128 KiB LDS per WGP,
128 KiB register file per SIMD (512 KiB VGPR per CU), 1 MiB L2, **no Infinity
Cache**, GTT-backed memory. The 1 MiB L2 is the key fact for the indexer: a
multi-MB K stream cannot be cached across the 10 calls per ubatch, so its
roofline is the DRAM stream, not L2.

The highest-value missing instrument is RGP or `umr`: `amdgpu_top` gives DRAM
and queue occupancy, not per-CU wave stalls.

## Harness

Upstream tools only. `llama-server` is a startup/load test, never a benchmark.

Prefill + decode A/B (rapid 8K/16K; add 64K/128K with `DEEP=1`):

```
systemd-run --user --scope -q -p MemoryMax=26G -p MemorySwapMax=0 -- \
  build/bin/llama-bench -m models/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  -p 512 -n 128 -d 8192,16384 -r 2 -ngl 999 -fa on -lm mmap -lzm on \
  -ot per_layer_token_embd=CPU -ctk q8_0 -ctv q8_0
```

Quality: `kld_upstream.sh --base <base>/llama-perplexity --test <test>/llama-perplexity
--tag <tag> --ctx 512 --chunks 4`. Same-binary control: same command with
`--test <base>/llama-perplexity --force`; the test-vs-base KLD must match the
control when the change is arithmetic-inert.

KLD context cap: the upstream tool holds `n_ctx * n_vocab * 4` bytes of f32
logits. On this Qwen4/Qwen4-19-GiB/30-GiB host the practical full-vocab cap is
~4K (512 = 0.47 GiB, 4096 = 4.1 GiB, 8192 = 8.1 GiB borderline, 16384 = 15.2 GiB
OOM). The cap is `(RAM - model - KV) / (n_vocab * 4)` tokens, not a fixed
context. `--chunks` are separate `n_ctx` windows, not a continuous KV.

Sparse numeric check: the sparse gate is `KV >= max(4096, ratio*n_kv_max)`;
Qwen4's default needs 12,306, so 512/4K/8K never fire it. Force the gate at 4K
on both arms for a full-vocab KLD:
`GGML_VK_FA_SPARSE_PREFILL_RATIO=1 kld_upstream.sh ... --ctx 4096 --chunks 1`.
It is a forced numerics gate, not the production 16K shape; 16K stays PPL
equality plus the sparse FA cases. q8_0 should be control-level; q4_1/q5_1 may
differ by 1 ulp.

Attribution (separate, instrumented): `GGML_VK_PERF_LOGGER=1 llama-bench -p 512
-n 0 -d 16384 -r 1 ...`, then `parse_vk_perf.py --glob <log> --last`.

The tester runbook is `run_tuning_evidence.sh` (v2). Its first stage is a
`llama-server` `/health` smoke; all throughput comes from `llama-bench`.

## Plan / implement / review / test loop

Four fresh contexts, file-based handoff, one GPU owner (the tester).

| role | effort | reads | writes | does |
|---|---|---|---|---|
| **Planner** | high | handover, attribution, source/docs | `TUNING-PLAN.md` | target op, shapes, change, expected gain, test matrix, accept criteria |
| **Implementer** | high | plan, handover | the diff, a build, `test-backend-ops` correctness | code only, no benchmarks |
| **Reviewer** | high | plan, diff | `TUNING-VERDICT.md` | six-point checklist, accept / revise / reject |
| **Tester** | **off/low** | plan, diff | `TUNING-EVIDENCE.md` | run the scripted A/B, KLD and tests; capture raw numbers; no analysis |

Loop: **plan -> implement -> review -> test -> plan**. The reviewer checks the
diff before GPU time; the tester only runs the runbook and records; the planner
reads the evidence and picks the next target. Only the tester touches the GPU.

Tester runbook (no interpretation, no code changes):

- llama-server `/health` startup smoke for base and test;
- `llama-bench` pp512/tg128 at 8K/16K (rapid) and 64K/128K (`DEEP=1`),
  two interleaved rounds when rapid, stock balanced;
- `kld_upstream.sh` same-binary control and base-vs-test;
- `test-backend-ops` for `OP`;
- `parse_vk_perf.py --last` on the instrumented `llama-bench` logs;
- record the exact commands, exit codes and raw logs in `TUNING-EVIDENCE.md`.

The analysis stays with the planner. The reviewer checks the code and the plan;
the planner checks the evidence and the verdict.

## Iteration

1. Profile the current build.
2. Rank by deficit with the correct roofline.
3. Read the dispatch and the shader for the top op.
4. Make the smallest generic change that could move it.
5. Build, bench the same arm (same batch, stock), confirm the op improved.
6. KLD gate; reject anything above the control floor.
7. Re-profile; the next op is the new top. Repeat until the top ops are at
   70%+ of their rooflines, or the remaining gain is below noise.

## Do not

- Hardcode this model's shapes or expert counts.
- Trade quality for speed; the KLD gate is the gate.
- Touch the power profile or add tuning notes to the repo.
- Commit PR/issue drafts (rule 7 in `AGENTS.md`).
- Run a build while a benchmark arm is running.
- Start from the `#33412` codegen branch: it was rejected (KLD 0.0125 above the
  floor).

## First tasks (iteration 4)

1. Base is `igpu` (`d3178706c4` + KV fast path + sparse prefill); tuning branch
   `vk/tune4` in `src/llama-tune4`.
2. Planner: fresh 16K attribution on `igpu`; confirm FA is the long-context
   target and write `results/TUNING-PLAN-iter4.md`.
3. Implementer: the FA selection/tile change the plan names; build and
   correctness only.
4. Reviewer gates; tester only after accept. Rapid 8K/16K first; 64K/128K only
   after rapid is clean.
4. Reviewer gates; tester only after accept.
