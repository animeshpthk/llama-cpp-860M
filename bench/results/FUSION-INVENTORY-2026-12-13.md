# Fusion inventory: where the launch-bound time actually is (2026-12-13)

Decision (user, 2026-12-13): after the GDN chunk port, treat **fusion as an
optimization technique everywhere** (prefill and decode, every opportunity),
KLD-gated, before decode tuning. Then extract the upstreamable pieces as their
own branches, so a future PR only needs a rebase and one test run.

This is the map for that iteration. Source: `ixt-tag_kernel_trace.csv` (16K
prefill, Qwen4 IQ4_XS, q8_0 KV), whole run, 36 ubatches.

## The surface

All kernels except matmul / attention / selection: **17.4 s of 75.3 s kernel
time (23 %)**. Per-ubatch call counts are the fusion signal — everything here is
launch- or traffic-bound, not compute-bound.

| ms | calls/ub | ms/call | kernel | what it is |
|---:|---:|---:|---|---|
| 1804 | 34 | 1.455 | `concat_non_cont<uint>` | conv-state concat, GDN x 30 layers |
| 1760 | 87 | 0.564 | `dsv4_hc_post_fused` | hyper-connection post (iter6 already tuned this) |
| 1668 | 88 | 0.526 | `dsv4_hc_pre` | hyper-connection pre |
| 1504 | 92 | 0.456 | `rms_norm_f32<512>` | norms: GDN q/k, attention q/k, out |
| 1447 | 329 | 0.122 | `quantize_mmq_q8_1` | activation -> q8_1 before every MMQ |
| 1206 | 44 | 0.768 | `moe_weighted_reduction_f32` | expert aggregate |
| 962 | 33 | 0.802 | `ssm_conv_long_token` | GDN conv |
| 906 | 88 | 0.287 | `convert_unary_cont_vec4<half,float>` | f16 -> f32 conversion |
| 768 | 87 | 0.246 | `unary_gated_op_kernel<silu>` | SiLU in conv / MoE |
| 702 | 67 | 0.292 | `unary_op_kernel_strided<sigmoid>` | GDN beta |
| 648 | 114 | 0.158 | `k_bin_bcast<op_mul>` | scalar scales |
| 557 | 87 | 0.179 | `quantize_mmq_q8_1` (other layout) | ditto |
| 491 | 130 | 0.105 | `mm_ids_helper<8>` | MoE id bookkeeping |
| 341 | 113 | 0.084 | `k_bin_bcast<op_add>` | biases |
| 309 | 46 | 0.189 | `cpy_scalar` | small copies |

## Where we stand structurally

- Our fusion vehicle is `ggml/src/ggml-cuda/fusion.cu`: a `graph_optimize` hook
  with 11 rules (`try_fuse_depth_mix`, `gdn_prologue`, `hc_weights`,
  `inkling2`, `l2_clip`, `loop_ctrl`, `rel_bias`, `short_conv`, `situ`,
  `ssm_conv_hist`, `ssm_conv_state`).
- strix-llama.cpp has **no** `fusion.cu`: their GDN fold-ins are inline
  `ggml_cuda_gdn_set_{conv,qk_norm,out_norm}` calls in `ggml-cuda.cu`. So we are
  not behind on the framework, only on *rules* for the GDN chain.
- Rules are additive, independently env-gated and independently KLD-gated, which
  is exactly the shape the loop contract wants for a multi-arm iteration.

## Candidate rules, ranked

1. **GDN prefill chain** (`~3-4 %`): conv-state concat + conv + SiLU + q/k norm
   + gate softplus + beta into the chunk prep. Removes 4-6 kernels x 30 layers
   per ubatch (~1.8 s of the table above). The only one with a reference
   implementation (strix `prep2`/`scan2` input side, their pp2048 1683 -> 1702
   was measured on a graph that already had the conv-state fusion, so our
   headroom is larger).
2. **Norm + scalar folding** (`~2 %`): `rms_norm_f32` (1.5 s) and
   `k_bin_bcast` mul/add (1.0 s) into their consumers.
3. **Producer-side quantization** (`~2-3 %`): `quantize_mmq_q8_1`
   (2.0 s, **329 launches/ubatch** - the largest single launch count in the
   graph) folded into the op that writes the activation. Generic; helps decode
   identically.
4. **f16/f32 conversion pairs** (`~1.2 %`): `convert_unary_cont_vec4` both ways,
   88 launches/ubatch; usually a sign that a consumer wants a dtype the producer
   could have written.
5. `cpy_scalar` / `mm_ids_helper` (0.8 s): MoE bookkeeping, lower value.

## Method per arm

Same-binary A/B: every rule behind `GGML_CUDA_FUSE_<name>=0/1`, `llama-bench`
pp2048 at 16K and 64K with order-reversed pairs, decode `-p 0 -n 128 -d 16384`,
then KLD at `-c 512` against the rule-off arm. Accept at >= 2 % e2e or a decode
win with no prefill loss, and KLD at the same-binary floor. Watch `sclk`: this
box throttles to 2.36 GHz after long sessions and that is a 5 % absolute shift
(see `GDN-CHUNK-PORT-2026-12-13.md`), so pairs must be logged with their clock.

## Afterwards: upstreamable branches

The repo already has the pattern (`#34371` dequant+transpose: one branch, one
patch, tests and numbers in the commit). After the fusion and decode iterations,
each candidate gets its own `pr/<name>` branch holding only that change, with the
KLD/test evidence in the commit message, so opening a PR is a rebase plus one
test run:

| candidate | shape |
|---|---|
| GDN chunked prefill (`hip-gdn-chunk-rdna35`) | generic RDNA3.5 kernel; upstream already has the chunked MMA path, this covers the `n_head == 4` shape at >= 256 tokens |
| fusion rules 1-3 | one PR per rule if the pattern is model-agnostic |
| `sparse-prefill` (Vulkan gate) | one-line host gate for an existing kernel path |
| `hip-iter7-gdn-nofuse` | HIP-only regression: no prologue fusion for multi-token non-replay launches |
| `hip-iter6-dsv4-hc-post` | model-family specific, likely keep local |
