# TUNING-PLAN iter16 (A1b) — type-preserving gather for the QSA indexer K rows

Status: plan (2026-12-15). **OUTCOME: accepted/shipped as `patches/series` entry 9
(`get-rows-raw-idx-k.patch`); evidence `TUNING-EVIDENCE-iter16.md`, verdict
`TUNING-VERDICT-iter16.md`.** Target tree:
`/var/home/fine/llama-swap/bench/direct/src/llama-fork-dual` (`fork-dual` at
`bb24a6211`, upstream `330962f16d`, 8 patches + A1); stock reference
`src/llama-upstream-dual` (`330962f16d`). Shape: Qwen4-35B-A3B UD-IQ4_XS,
`-fa on -ctk q8_0 -ctv q8_0`, `ROCm0` / `Vulkan0`, `gfx1152`.

Env gate: `LLAMA_IDX_K_RAW` (`0`/unset = today's graph, `1` = raw gather +
quantized lightning indexer, subject to the capability probe). Off path is
byte-for-byte the current graph.

## Target

**Op/shape.** On each of the 10 full-attention (QSA) layers per token,
`build_qsa_sel()` calls two `ggml_get_rows` on the q8_0 indexer K cache
(`src/models/qwen4exp.cpp:983-1036`, calls at `1011` and `1031`; cache view
plumbing at `src/llama-memory-hybrid-idx.cpp:587-610`, header at
`src/llama-memory-hybrid-idx.h:137-151`):

- `gather_key_gate(new_pool_flat)` — `n_new` padded to ≥1, `kpool = 4`, so
  ~4 rows/layer in decode (small; **not changed by this plan**).
- `gather_pooled(pool_cells)` — `n_pool = ceil(n_kv/kpool)` rows/layer:
  2048 rows at 8K, 4096 at 16K, 16384 at 64K; `idx_dim = 128`, q8_0 indexer K
  cache (the indexer cache is built with the attention `type_k`,
  `src/llama-memory-hybrid-idx.cpp:19-72`, `src/llama-kv-cache.cpp:233`).

`ggml_get_rows` always returns F32 for a quantized source
(`ggml/src/ggml.c:4110-4131`, "TODO: implement non F32 return" at 4119-4120),
so the pooled gather reads 136 B/row of q8_0 and writes 512 B/row of F32. The
only consumer of `pooled` is `ggml_lightning_indexer(ctx, q, pooled, weights,
pool_mask)` (`src/models/qwen4exp.cpp:1096`); `gather_key_gate` feeds
sum/scale/norm/rope/scatter and is not the indexer's K.

**Current share / achieved / roofline (iter14 trace, decode, 16K).**

| item | calls/token | ms/token 16K | ms/token 64K (linear) |
|---|---:|---:|---:|
| `k_get_rows<32,…,dequantize_q8_0>` (10 pooled + 10 tiny gate) | 20 | **1.067** | ~4.27 |
| `lightning_indexer_kernel_vec` (reads F32 gathered K) | 10 | **0.351** | ~1.40 |
| **chain total** | | **1.418 (3.2 % of 44.15 ms)** | **~5.67 (11.6 % of 48.8 ms)** |

8K values are 0.557 + 0.195 = 0.752 ms/token (1.7 % of 43.25 ms); the
8K→16K depth delta (+0.522 ms) is 98 % this chain (`TUNING-PLAN-iter14.md`
Step 0). Wall values are the current shipped-gate `tg128` rates
(`BENCHMARKS.md`: 23.12 / 22.65 / 20.49 t/s at 8K/16K/64K).

**Bytes / roofline.** Per layer at 16K (`n_pool = 4096`): q8_0 cache read
4096×136 B = 0.557 MB; F32 write 4096×512 B = 2.097 MB; indexer reads the same
2.097 MB. 10 layers = 47.5 MB/token moved vs a 102 GB/s practical DRAM ceiling
(0.47 ms/token floor); the chain runs at ~3× the floor (gather effective
~25 GB/s, indexer ~60 GB/s). The F32 intermediate makes the indexer read
3.76× more bytes than the q8_0 rows it was computed from, and the pooled
activation itself is 512 B/row instead of 136 B/row.

This is the largest remaining decode deficit at depth (CHECKLIST §1): the
matvecs are flat with depth and at ~88-100 GB/s; this chain is the only
remaining 8K→16K→64K growth. `glm5-next` uses the same `kpool_access`
(`src/models/glm5-next.cpp:903-940`) and is left unchanged; the new gather is
generic and can adopt it later.

## Prior art

Checked 2026-12-15 (web/GitHub; `gh` shell was unavailable in this planner
session, so PR pages were read directly):

| # | source / link | mechanism | measured / status | verdict |
|---|---|---|---|---|
| 1 | **#28699**, Rhonstin, draft/open: https://github.com/ggml-org/llama.cpp/pull/28699 | incremental pooled-key cache written via `set_rows`, separate persistent F32 pooled rows per layer, score reads the cached rows directly | +9.3 % / +9.4 % decode at 63K/114K on an 8-GPU RTX 3090 box (Qwen3.8-Flash-Next UD-Q3_K_XL, q8_0 KV, MTP); single-stream only; downstream reports of multi-seq/vision bugs; 3-month-old base and conflicts in `llama-memory-hybrid-idx.*`; adds F32 pooled cache memory | **Reject as base; cite as corroboration.** Our tree already implements in-cache incremental pooling (`qwen4exp.cpp:1007-1033`: only `n_new` pools are gathered/scattered; old pools come from cache rows). The remaining cost is the gather + F32 read. A generic type-preserving gather removes the same bytes without a second cache, works for all quantized KV types, and avoids the single-stream/rollback/memory additions |
| 2 | **#34481**, HamsterPark, open: https://github.com/ggml-org/llama.cpp/pull/34481 (fixes #34479) | pin the two idx-cache gathers to CPU under `--no-kv-offload` | 1.52→11.41 t/s at 262K with `-nkvo`, CUDA | **Reject as arm; orthogonal** scheduler/placement fix only, no byte/type change |
| 3 | **#34419**, jeffbolznv, open: https://github.com/ggml-org/llama.cpp/pull/34419 | Vulkan get_rows short-row workgroup shape + vec4 F32/F16 load | 8256 rows×128 f16 9.01→2.68 µs on RTX 5090; Qwen4 tg128 +1.0/+3.6/+5.7 % at 32K/131K | **Not adopted now; companion/fallback.** Keeps the F32 512 B write + read; backend-specific. The fallback below is this candidate (C) if the raw-gather hypothesis fails |
| 4 | **#33993**, pepijndevos, open: https://github.com/ggml-org/llama.cpp/pull/33993 | CUDA small-batch tile kernel for 4-head indexer (`TOKENS_PER_BLOCK` 4 for nb 2..7) | multi-token decode only; single-token decode `nb=1` unchanged | **Reject as arm; orthogonal** |
| 5 | **#33873**, abdelkareemkobo, open: https://github.com/ggml-org/llama.cpp/pull/33873 | bypass QSA indexer when all pools fit in `top_k` | `n_pool - 1 <= indexer_top_k/kpool` = 512 ⇒ contexts ≲2K cells; verified lossless there | **Reject** never fires at 8K+ (`n_pool` 2048+) |
| 6 | merged base history: **#25929** (CUDA same-type get_rows int4 copy, merged 2026-07-21), **#25962** (CUDA quant GET_ROWS, merged), **#28253** (Vulkan type-aligned GET_ROWS offsets, merged) | existing CUDA/Vulkan `get_rows` type coverage and vector copy | #25929 is in our base (`getrows.cu:257-280` `k_get_rows_float_vec`); note the reported HIP/ROCm regression on b10079 (39→11 t/s) from its `int4` path being enabled where alignment/occupancy did not hold | **Already in base; caution**: no raw/type-preserving op exists in base or upstream search; keep alignment + occupancy gates and do not vectorize small rows blindly |
| 7 | `halo-box/strix-llama.cpp` (RDNA3.5) | FA/MMQ/GDN/Vulkan work; no QSA/lightning-indexer gather change found in its README/PR scope | — | **No adoptable implementation** |
| 8 | merged upstream `lightning_indexer` quantized-K support (CUDA `lightning-indexer.cu:667-706`, Vulkan `lightning_indexer` pipelines, CPU `ggml-cpu/ops.cpp:12976-13004`) | already accepts q8_0/q4_0/… K natively | no new code needed on the indexer side | **Adopt existing**: the missing piece is only a way to keep the gathered rows in the cache's type |
| 9 | no upstream PR/issue found for a type-preserving `get_rows` output or a row-index list in `lightning_indexer` (GitHub/search 2026-12-15) | — | — | Generic change has to be built in core `ggml`; no PR to test as an arm |

**Candidate comparison (why A).**

- **(A) raw-row gather + existing quantized lightning indexer — CHOSEN.** Generic
  core op, small model edit, reuses the already-present quantized-K paths in
  CUDA/Vulkan/CPU lightning_indexer. Removes 3.76× of the bytes; ceiling is the
  full 1.42 ms/16K chain, target ~0.3–0.5 ms/token new → **2–2.5 % @16K,
  7–9 % @64K**. New op can default to unsupported on every backend, so the
  capability probe safely falls back to today's F32 graph elsewhere.
- **(B) row-index list in `lightning_indexer`.** Removes the ~0.15–0.3 ms raw
  copy on top of A, but touches the op signature and ~5 backends' indexer
  implementations/BUILD/ABI and needs new CPU reference + Metal/SYCL/OpenCL
  gating. Higher risk for <0.5 % additional e2e; not needed for the 2 % bar.
  Defer; only reconsider if op-level raw gather proves it is the residual.
- **(C) CUDA/HIP short-row `get_rows` kernel shape only (+ #34419 on Vulkan).**
  Tiny, bit-exact, no new op, but leaves the 512 B/row F32 write and read:
  floor is ~0.28 + 0.35 = 0.63 ms/token at 16K vs 1.42 (≈1.8 % e2e, borderline
  under the 2 % bar), ~6 % at 64K. Keep as fallback if raw gather hits a wall.
- **(D) port #28699.** Large conflict port, model-specific, single-stream,
  adds F32 cache memory; and the base already has incremental pooling. Reject.

## Change

**Mechanism.** Add a generic `GGML_OP_GET_ROWS_RAW` op/API that gathers rows
of `src0` preserving `src0->type` (a row-byte copy, not a dequantisation), and
in `qwen4exp::build_qsa_sel()` use it for `gather_pooled()` when the indexer K
cache is quantized and the backend capability probe passes. The tensor handed
to `ggml_lightning_indexer` is then q8_0 `[idx_dim, 1, n_pool]`; the existing
indexer dequantises K in-kernel. `gather_key_gate()` and the F32 fallback are
unchanged. No model/layer/shape constants: condition is
`ggml_is_quantized(pooled_type)` + probe + env gate.

**API/enum decision: new `GGML_OP_GET_ROWS_RAW`, not reusing `GGML_OP_GET_ROWS`.**
Reusing GET_ROWS with `dst->type == src0->type` would let every backend whose
GET_ROWS `supports_op` does not check `op->type` (Metal
`ggml-metal-device.m:2077-2079`, WebGPU/SYCL/CANN similar) claim support and
abort/wrong-produce at compute time. A new op makes every non-participating
backend fall back through the default `supports_op: false` and keeps existing
GET_ROWS semantics/probes intact. The enum insertion updates `GGML_OP_NAME`/
`GGML_OP_SYMBOL` and their static asserts in `ggml.c` (101→102).

### Files (stage 1 — required first cut)

| file | change |
|---|---|
| `ggml/include/ggml.h` | add `GGML_OP_GET_ROWS_RAW` next to `GGML_OP_GET_ROWS` (~line 369); declare `ggml_get_rows_raw(ctx, a, b)` with the same shape contract as `ggml_get_rows` (line ~1600) and result type `a->type` |
| `ggml/src/ggml.c` | implement `ggml_get_rows_raw` next to `ggml_get_rows` (4110-4131): same asserts (`b->type == I32`, dims), assert `a->nb[0] == ggml_type_size(a->type)`, `result = ggml_new_tensor_4d(ctx, a->type, a->ne[0], b->ne[0], b->ne[1], b->ne[2])`, op = `GGML_OP_GET_ROWS_RAW`; add name/symbol entries (1018-1131, 1135-1248; asserts 1133/1250); add the GET_ROWS-like cases in `ggml_compute_backward` (7340-7347) and `ignore_src` (7695-7696) |
| `ggml/src/ggml-cpu/ops.cpp`, `ops.h` | `ggml_compute_forward_get_rows_raw`: per selected row `memcpy` `ggml_row_size(src0->type, ne00)` bytes from `src0` row at `i01*nb01 + i11*nb02 + i12*nb03` to `dst` row at `i10*nb1 + i11*nb2 + i12*nb3`; same row-index decode/thread split as `ggml_compute_forward_get_rows_q` (5416-5458); dispatch from `ggml-cpu.c:2088-2095`, `n_tasks` case at `2564-2568` |
| `ggml/src/ggml-cpu/ggml-cpu.cpp` | explicit `supports_op` case (~425-586): `op->type == src0->type && src1->type == I32 && src0->nb[0] == ggml_type_size(src0->type)`; CPU reference supports all row sizes |
| `ggml/src/ggml-backend-meta.cpp` | add `GGML_OP_GET_ROWS_RAW` alongside `GGML_OP_GET_ROWS` (1101-1103) using `handle_get_rows(src_ss)` (meta aborts on unknown ops at 1217-1220) |
| `ggml/src/ggml-cuda/getrows.cu`, `.cuh` | `k_get_rows_raw`: copy `row_bytes = ggml_row_size(src0->type, ne00)` bytes per selected row, honoring `nb01..03`/`nb1..3` and the existing `ne11/ne12_fdv` index decode; vector path (uint4/uint2) only when base+row pointers are 16/8-byte aligned and row size matches, with an occupancy gate (keep small-row tests on the scalar/uint32 path — #25929's HIP regression); byte/word tail. Host `ggml_cuda_op_get_rows_raw` mirrors `ggml_cuda_op_get_rows` asserts (452-458) |
| `ggml/src/ggml-cuda/ggml-cuda.cu` | compute switch case next to GET_ROWS (1873-1875); `supports_op` case next to 3603-3640: `op->type == src0->type && src1->type == GGML_TYPE_I32 && src0->nb[0] == ggml_type_size(src0->type)` and src0 type in the existing GET_ROWS type list (quantized included, q8_0 first); `get_op_batch_size` case (4007-4019) returns 0 |
| `src/llama-cparams.h` | add `bool fused_idx_k_raw; bool auto_fikr;` near 43-52 |
| `src/llama-graph.h` | add `LLM_FUSED_OP_IDX_K_RAW` to `llm_fused_op` (50-58) |
| `src/llama-context.cpp` | ctor (~400-413 pattern): read `LLAMA_IDX_K_RAW`; default off; when `1` set `fused_idx_k_raw = true`, `auto_fikr = hparams.indexer_top_k > 0 && hparams.indexer_head_size > 0`; add `llm_fused_op_idx_k_raw_probe` near 157 and resolve it in `resolve_fused_ops` (692-772): it checks every tensor registered under `LLM_FUSED_OP_IDX_K_RAW` is scheduled on `model.dev_layer(il)`, disabling the flag and logging on mismatch |
| `src/llama-memory-hybrid-idx.h/.cpp` | add `ggml_tensor * gather_pooled_raw(ggml_tensor * idxs) const { return ggml_get_rows_raw(ctx, pooled, idxs); }` and `ggml_type pooled_type() const { return pooled->type; }` to `kpool_access` (137-151); keep `gather_pooled` unchanged for `glm5-next`/fallback |
| `src/models/qwen4exp.cpp` | `build_qsa_sel` (~1007-1035): `const bool raw = cparams.fused_idx_k_raw && ggml_is_quantized(kpool_cache.pooled_type());` use `gather_pooled_raw` if raw else `gather_pooled`; when raw add `res->add_fused_node({LLM_FUSED_OP_IDX_K_RAW, pooled, il})`; `build_qsa_mask` (~1075-1097): when `cparams.fused_idx_k_raw && ggml_is_quantized(pooled->type)` also register the `score` tensor under `LLM_FUSED_OP_IDX_K_RAW` so the probe covers the quantized `lightning_indexer` too. Reshape/cb unchanged (`reshape_3d` keeps block-aligned `ne0 = 128`; contiguous result at 3913) |
| `tests/test-backend-ops.cpp` | new `test_get_rows_raw` struct + eval/perf cases + lightning indexer q8_0 cases (below) |

### Files (stage 2 — Vulkan, only after stage 1 is green)

| file | change |
|---|---|
| `ggml/src/ggml-vulkan/vulkan-shaders/vulkan-shaders-gen.cpp` | add `string_to_spv("get_rows_raw", "get_rows.comp", {{"TEMP_TYPE","uint"}, {"A_TYPE","uint"}, {"B_TYPE","int"}, {"D_TYPE","uint"}})` next to `get_rows_i32` (line 513); **compile with local size 512** (do not reuse the `get_rows_i32` pipeline whose dispatch is 1024 — that is the #34419 bug) |
| `ggml/src/ggml-vulkan/ggml-vulkan-types.h` | add `vk_pipeline pipeline_get_rows_raw;` next to `pipeline_get_rows` (908-910) |
| `ggml/src/ggml-vulkan/ggml-vulkan.cpp` | create pipeline at 3821-3851 with `{512,1,1}`; add compute case next to 14631-14638; add `supports_op` case next to 18052: src/dst same type, `row_bytes = ggml_row_size(src0->type, ne00)`, `row_bytes % 4 == 0`, `nb[0] == type_size`, all strides and `view_offs` % 4 == 0, `src1` I32, device `minStorageBufferOffsetAlignment % 4 == 0`, and src type in the supported raw type set (q8_0, q4_0, q4_1, q5_0, q5_1, f16, f32, bf16, f8_e4m3); implement `ggml_vk_get_rows_raw` modeled on `ggml_vk_get_rows` (11902-11915) but filling `vk_op_binary_push_constants` with all shapes/strides/offsets in 4-byte words (`misalign_bytes/4`; `ne00 = row_bytes/4`) and calling `ggml_vk_dispatch_pipeline` directly (the generic `init_pushconst_tensor_offsets` divides by `ggml_type_size`, so do not route the quantized raw copy through it with the uint pipeline); add the `GGML_OP_GET_ROWS_RAW` exemption to the quantized-source assert at 11381; add an elements case duplicating 11498-11502 with `ne00` replaced by row words |

**Wrong-backend behaviour.** Metal/SYCL/OpenCL/CANN/WebGPU/RPC/etc. do not add
`GGML_OP_GET_ROWS_RAW`, so their `supports_op` hits default false; the probe in
`resolve_fused_ops` sees the raw gather/score scheduled off the layer device and
sets `fused_idx_k_raw = false`, and the next `graph_reserve` rebuilds with the
existing F32 `gather_pooled` path. CPU implements the reference so graph reserve
always succeeds. CUDA/Vulkan probe failure similarly falls back; with
`LLAMA_IDX_K_RAW=0` no probe nodes and no raw op are ever built.

**Gate semantics.** Env gate off path = today's graph exactly. Committed
default: off, matching the `_fq`/A1 pattern (test arms pass `=1`; if accepted,
the follow-up flips the default or the dispatch stage in `STACK.md`).

### Test additions (`tests/test-backend-ops.cpp`)

- `test_get_rows_raw`: fields `type, n, m, r, be1, be2, view_parent` (build
  `ggml_get_rows_raw`; output quantized/same-type). `max_err() = 0.0`; rows are
  I32 random in `[0,m)` like `test_get_rows` (2579-2595); uniform source.
  View case must model the real Qwen4 cache layout exactly: parent
  `ggml_new_tensor_2d(type, 2*n, m)` with `nb1 = ggml_row_size(type, 2*n)`,
  view `ggml_view_2d(parent, n, m, parent->nb[1], ggml_row_size(type, n))`
  (q8_0 with n=128: offset 136 B, row stride 272 B). Do not use
  `test_get_rows`'s `offset_cols * nb[0]` view math for quantized types — it is
  not a row size.
- Eval cases (add near `GET_ROWS` cases, 13424-13473):
  - q8_0, n=128, m=8192, r=4096, be1=be2=1 (target shape, both plain and
    `view_parent=1`);
  - q8_0, n=128, m=64, r=33 (tail), r=1 (small);
  - q4_0, n=128, m=64, r=17; f16 and f32, n=128, m=64, r=5;
  - q8_0, n=128, m=8, r=4, be1=2, be2=2 (multi-dim index shape).
- Perf case in `make_test_cases_perf` (17279-17318):
  `test_get_rows_raw(Q8_0, 128, 8192, 4096)` — one perf case so `run.py op
  GET_ROWS_RAW` is unambiguous.
- `LIGHTNING_INDEXER` q8_0 shapes exercising the exact post-reshape tensor
  `[128,1,n_pool]`: add
  `test_lightning_indexer(128, 4, 4096, 1, 1, 1, GGML_TYPE_Q8_0)` (decode vec)
  and `test_lightning_indexer(128, 4, 4096, 33, 1, 1, GGML_TYPE_Q8_0)` (tile)
  near 17230-17255; the existing loop at 17218-17227 already has q8_0 n_head 4
  with kv=256, bs=1 and 512. Add perf cases for (128,4,4096,1,1,1) with
  `type_K=q8_0` and `type_K=f32` near 17308-17311 so the q8_0 vs F32 indexer
  cost can be read op-level.

## Expected gain

Arithmetic from the iter14 trace; use shipped-gate walls (43.25 / 44.15 /
48.80 ms at 8K/16K/64K). New costs: raw copy moves 0.557 MB/layer read +
0.557 MB write (8B-vectorizable 136-byte rows) = 11.1 MB/token at 16K,
44.6 MB/token at 64K; indexer reads 5.57 MB/token at 16K (vs 20.97) and
q8_0 dequantises in-register (`lightning-indexer.cu:235-245`,
`dequantize_V_q8_0<float,4>` at `fattn-common.cuh:391-419`).

| depth | current chain | raw gather est. | indexer q8_0 est. | new chain | saving | % of wall |
|---:|---:|---:|---:|---:|---:|---:|
| 8K | 0.752 ms | 0.10–0.20 | 0.07–0.11 | 0.17–0.31 | 0.44–0.58 | 1.0–1.3 % |
| 16K | 1.418 ms | 0.19–0.32 | 0.13–0.17 | 0.32–0.49 | **0.93–1.10** | **2.1–2.5 %** |
| 64K | 5.67 ms | 0.7–1.25 | 0.55–0.70 | 1.25–1.95 | **3.7–4.4** | **7.6–9.0 %** |

Assumes raw gather reaches 35–60 GB/s effective (measured current gather ~25
GB/s including dequant; raw copy has no dequant ALU) and the q8_0 vec indexer
scales with the 0.266× bytes plus a small dequant cost. Confidence:
**medium-high** on 16K/64K (mechanism is certain; new-kernel efficiency is the
only unknown), **lower** at 8K (below the 2 % bar there; do not reject on 8K
alone; owner decision in iter14 made 64K co-primary).

Vulkan (stage 2) direction check from the older decode timing table
(`results/vulkan-timings-dec.txt`, ~65K ctx, 52.5 ms graph): `GET_ROWS` 23
calls 4.26 ms (10 pooled calls ~1.9 ms, 13 tiny), `LIGHTNING_INDEXER` 10 calls
4.44 ms (8.5 % of the token, reading F32 K); at 16K those scale to ~0.48 +
1.11 ms. If the same byte reduction applies it is worth ~2–3 % @16K and more
at 64K, but Vulkan `GET_ROWS` and `LIGHTNING_INDEXER` are not bandwidth-bound
at the same fraction, so **stage 2 must clear an op-level gate first**:
`LIGHTNING_INDEXER` q8_0 perf ≤ F32 perf at kv=4096/bs=1.

Transient memory: pooled activation drops from 512 to 136 B/row per layer
(8.4→2.2 MB for one live layer at 64K); below 100 MB, report only, not a
capacity claim. Prefill (ub512: `n_pool = 512`) uses the raw gather + CUDA
`lightning_indexer_kernel_tile` q8_0 path (half staging, same dequant values);
expected neutral to slightly positive — must not regress.

**What would prove the hypothesis wrong (falsifiers, pre-registered):**
1. Whole-token trace / op-perf shows the raw gather is not faster per pooled
   call than the current `k_get_rows` (~106 µs/layer at 16K, 4096 rows) —
   i.e., raw copy <15 GB/s or block-shape/latency bound;
2. `LIGHTNING_INDEXER` q8_0 is slower than F32 at kv=4096, bs=1 (dequant
   instruction/register spill outweighs 3.76× fewer bytes; 0.351 ms → >0.45
   ms/token at 16K);
3. e2e 16K gain <2 % without bit-exactness + removed-work evidence, or any
   prefill (pp2048@16K/64K) regression beyond noise, or KLD/PPL moves;
4. the probe cannot be made to fall back cleanly on a backend without the op
   (any scheduler copy of the indexer cache in a trace).

## Test matrix

One build, `BIN=/var/home/fine/llama-swap/bench/direct/src/llama-fork-dual/build/bin`
(`-fa on -ctk q8_0 -ctv q8_0`; `run.py` adds mmap/lzm/PLE-CPU/MemoryMax).
`SHIP` = shipped HIP gates `GGML_CUDA_MMVQ_FQ=2` and
`GGML_CUDA_FA_SPARSE_QUANT_KV=1`, passed on **both** arms so the published
baseline is preserved. Control is the **same binary** with `LLAMA_IDX_K_RAW=0`
(off path is byte-identical to today); tags are interleaved order-reversed
(3 rounds: off/on, on/off, off/on) like iter14/15. `run.py` is the only runner.

### Stage 0/1 correctness (implementer, before GPU timing)

```bash
TOP=$BIN/test-backend-ops
# CPU reference exists in-tree; run the op against CPU + each backend
bench/run.py op i16-grraw-hip-test  "$TOP" GET_ROWS_RAW --test --dev ROCm0
bench/run.py op i16-li-hip-test    "$TOP" LIGHTNING_INDEXER --test --dev ROCm0 \
  --case "hsk=128,nh=4,kv=4096,nb=1,ns=1,nm=1,type_K=q8_0"
bench/run.py op i16-li-hip-tile    "$TOP" LIGHTNING_INDEXER --test --dev ROCm0 \
  --case "hsk=128,nh=4,kv=4096,nb=33,ns=1,nm=1,type_K=q8_0"
# existing ops must still pass (no change to old semantics)
bench/run.py op i16-getrows-hip    "$TOP" GET_ROWS --test --dev ROCm0
# stage 2 only (before Vulkan support lands, GET_ROWS_RAW is expected NOT_SUPPORTED)
bench/run.py op i16-grraw-vk-test  "$TOP" GET_ROWS_RAW --test --dev Vulkan0
bench/run.py op i16-li-vk-test      "$TOP" LIGHTNING_INDEXER --test --dev Vulkan0 \
  --case "hsk=128,nh=4,kv=4096,nb=1,ns=1,nm=1,type_K=q8_0"
# op-level perf checks (the pre-registered gates)
bench/run.py op i16-li-f32-perf "$TOP" LIGHTNING_INDEXER --dev ROCm0 --case "hsk=128,nh=4,kv=4096,nb=1,ns=1,nm=1,type_K=f32"
bench/run.py op i16-li-q8-perf  "$TOP" LIGHTNING_INDEXER --dev ROCm0 --case "hsk=128,nh=4,kv=4096,nb=1,ns=1,nm=1,type_K=q8_0"
bench/run.py op i16-grraw-perf  "$TOP" GET_ROWS_RAW --dev ROCm0 --case "type=q8_0,n=128,m=8192,r=4096"
```

(Exact vars strings are printed by the implementer's test struct; `run.py op`
refuses ambiguous matches — list rows first if the string differs. If Vulkan
support is not in stage 1, Vulkan has no raw path; the probe must report
disabled and the F32 path must be used.)

### Stage 1 e2e decode (HIP, shipped gates fixed)

```bash
LB=$BIN/llama-bench
OFF="LLAMA_IDX_K_RAW=0"; ON="LLAMA_IDX_K_RAW=1"
# depth 8192, 16384, 65536; rounds r1/r2/r3 reverse order between depths
bench/run.py b abs i16-off-8192-r1  "$LB" 8192  --pp 0 --tg 128 --kv q8_0 --dev ROCm0 --reps 5 \
  --env GGML_CUDA_MMVQ_FQ=2 --env GGML_CUDA_FA_SPARSE_QUANT_KV=1 --env $OFF
bench/run.py b abs i16-on-8192-r1   "$LB" 8192  --pp 0 --tg 128 --kv q8_0 --dev ROCm0 --reps 5 \
  --env GGML_CUDA_MMVQ_FQ=2 --env GGML_CUDA_FA_SPARSE_QUANT_KV=1 --env $ON
# ... same pair at 16384 and 65536, then rounds 2/3 in reversed order
```

Prefill guard (must not lose; raw gather applies at ub512 too):

```bash
bench/run.py b abs i16-pp16-off "$LB" 16384 --pp 2048 --tg 0 --kv q8_0 --dev ROCm0 --reps 5 \
  --env GGML_CUDA_MMVQ_FQ=2 --env GGML_CUDA_FA_SPARSE_QUANT_KV=1 --env $OFF
bench/run.py b abs i16-pp16-on  "$LB" 16384 --pp 2048 --tg 0 --kv q8_0 --dev ROCm0 --reps 5 \
  --env GGML_CUDA_MMVQ_FQ=2 --env GGML_CUDA_FA_SPARSE_QUANT_KV=1 --env $ON
bench/run.py b abs i16-pp64-off "$LB" 65536 --pp 2048 --tg 0 --kv q8_0 --dev ROCm0 --reps 5 \
  --env GGML_CUDA_MMVQ_FQ=2 --env GGML_CUDA_FA_SPARSE_QUANT_KV=1 --env $OFF
bench/run.py b abs i16-pp64-on  "$LB" 65536 --pp 2048 --tg 0 --kv q8_0 --dev ROCm0 --reps 5 \
  --env GGML_CUDA_MMVQ_FQ=2 --env GGML_CUDA_FA_SPARSE_QUANT_KV=1 --env $ON
```

F16 KV guard (raw path must be inert: `ggml_is_quantized(f16) == false`):

```bash
bench/run.py b abs i16-f16-off "$LB" 16384 --pp 0 --tg 128 --kv f16 --dev ROCm0 --reps 3 \
  --env GGML_CUDA_MMVQ_FQ=2 --env GGML_CUDA_FA_SPARSE_QUANT_KV=1 --env $OFF
bench/run.py b abs i16-f16-on  "$LB" 16384 --pp 0 --tg 128 --kv f16 --dev ROCm0 --reps 3 \
  --env GGML_CUDA_MMVQ_FQ=2 --env GGML_CUDA_FA_SPARSE_QUANT_KV=1 --env $ON
```

Numerics HIP (same-binary control, **q8_0 on both sides**; KLD shape and
decode-shaped PPL, plus KV f16 is not a gate):

```bash
PP=$BIN/llama-perplexity
# prefill/tile-shaped full-vocab KLD (q8_0 KV, c512 chunks4)
bench/run.py k i16-kld-hip "$PP" "$PP" --dev ROCm0 --ctx 512 --chunks 4 --kv q8_0 \
  --env-base LLAMA_IDX_K_RAW=0 --env-base GGML_CUDA_MMVQ_FQ=2 --env-base GGML_CUDA_FA_SPARSE_QUANT_KV=1 \
  --env-test LLAMA_IDX_K_RAW=1 --env-test GGML_CUDA_MMVQ_FQ=2 --env-test GGML_CUDA_FA_SPARSE_QUANT_KV=1
# decode-shaped PPL: ub 1, ctx 12288 (12K practical ceiling; exercises the vec
# indexer at every depth 0..12K). Use chunks 1 for the window; both arms identical.
bench/run.py ppl i16-ppl-hip-off "$PP" --ctx 12288 --ub 1 --chunks 1 --kv q8_0 --dev ROCm0 \
  --env GGML_CUDA_MMVQ_FQ=2 --env GGML_CUDA_FA_SPARSE_QUANT_KV=1 --env LLAMA_IDX_K_RAW=0
bench/run.py ppl i16-ppl-hip-on  "$PP" --ctx 12288 --ub 1 --chunks 1 --kv q8_0 --dev ROCm0 \
  --env GGML_CUDA_MMVQ_FQ=2 --env GGML_CUDA_FA_SPARSE_QUANT_KV=1 --env LLAMA_IDX_K_RAW=1
```

Mechanism proof (only if time; 16K trace max):

```bash
# decode trace off/on at 16384: expect q8_0 k_get_rows 20→10 calls, a raw
# gather kernel, and lightning_indexer_kernel_vec Q8_0 instead of F32
bench/run.py p i16-dec16k-off "$LB" 16384 --pp 0 --tg 128 --dev ROCm0 --kv q8_0 \
  --env GGML_CUDA_MMVQ_FQ=2 --env GGML_CUDA_FA_SPARSE_QUANT_KV=1 --env LLAMA_IDX_K_RAW=0
bench/run.py p i16-dec16k-on  "$LB" 16384 --pp 0 --tg 128 --dev ROCm0 --kv q8_0 \
  --env GGML_CUDA_MMVQ_FQ=2 --env GGML_CUDA_FA_SPARSE_QUANT_KV=1 --env LLAMA_IDX_K_RAW=1
```

### Stage 2 (Vulkan) — only if stage 1 is green and time allows

```bash
# correctness + perf gates on Vulkan
bench/run.py op i16-grraw-vk-test  "$TOP" GET_ROWS_RAW --test --dev Vulkan0
bench/run.py op i16-grraw-vk-perf  "$TOP" GET_ROWS_RAW --dev Vulkan0 --case "type=q8_0,n=128,m=8192,r=4096"
bench/run.py op i16-li-vk-f32 "$TOP" LIGHTNING_INDEXER --dev Vulkan0 --case "hsk=128,nh=4,kv=4096,nb=1,ns=1,nm=1,type_K=f32"
bench/run.py op i16-li-vk-q8  "$TOP" LIGHTNING_INDEXER --dev Vulkan0 --case "hsk=128,nh=4,kv=4096,nb=1,ns=1,nm=1,type_K=q8_0"
# decode 16K/64K off/on, prefill 16K off/on, KLD c512 chunks4 q8_0, PPL ub1 12K
bench/run.py b abs i16-vk-16k-off "$LB" 16384 --pp 0 --tg 128 --kv q8_0 --dev Vulkan0 --reps 5 --env LLAMA_IDX_K_RAW=0
bench/run.py b abs i16-vk-16k-on  "$LB" 16384 --pp 0 --tg 128 --kv q8_0 --dev Vulkan0 --reps 5 --env LLAMA_IDX_K_RAW=1
bench/run.py b abs i16-vk-64k-off "$LB" 65536 --pp 0 --tg 128 --kv q8_0 --dev Vulkan0 --reps 5 --env LLAMA_IDX_K_RAW=0
bench/run.py b abs i16-vk-64k-on  "$LB" 65536 --pp 0 --tg 128 --kv q8_0 --dev Vulkan0 --reps 5 --env LLAMA_IDX_K_RAW=1
bench/run.py k i16-kld-vk "$PP" "$PP" --dev Vulkan0 --ctx 512 --chunks 4 --kv q8_0 \
  --env-base LLAMA_IDX_K_RAW=0 --env-test LLAMA_IDX_K_RAW=1
bench/run.py ppl i16-ppl-vk-off "$PP" --ctx 12288 --ub 1 --chunks 1 --kv q8_0 --dev Vulkan0 --env LLAMA_IDX_K_RAW=0
bench/run.py ppl i16-ppl-vk-on  "$PP" --ctx 12288 --ub 1 --chunks 1 --kv q8_0 --dev Vulkan0 --env LLAMA_IDX_K_RAW=1
```

If stage 2 is not implemented: run one Vulkan decode 16K off/on pair and
confirm the `on` arm is identical (probe rejects the op, no raw kernel, no
extra copies); Vulkan KLD stays at its current control-floor behaviour.

### Timing budget and stop points

- Stage 1 build + `test-backend-ops` correctness: first, before any model load.
- Op perf (two `run.py op` rows) is the cheapest decisive gate: run right after
  the build. If `GET_ROWS_RAW` perf or `LIGHTNING_INDEXER` q8_0 perf fails the
  pre-registered op gate, **stop and report to the planner** (implement->plan),
  do not run e2e.
- Then 3-round e2e 16K/64K (and 8K), prefill guard, KLD, PPL. 128K decode pair
  and traces are optional, only after the core matrix. Vulkan stage 2 last.

## Accept criteria

1. **Correctness:** `GET_ROWS_RAW` and `LIGHTNING_INDEXER` (q8_0 target shapes)
   pass `test-backend-ops` against the CPU reference on HIP (and Vulkan if
   stage 2); existing `GET_ROWS`/`LIGHTNING_INDEXER` suites unchanged. CPU
   reference is in `ggml-cpu/ops.cpp`.
2. **Quality:** HIP `k` at q8_0 KV, `-c 512 --chunks 4`: `LLAMA_IDX_K_RAW=1`
   against `=0` same-binary control lands at the control floor (mean KLD
   ~0.000000, max ≤4.3e-5, top-p 100 %; same baseline as `BENCHMARKS.md`
   control). Decode-shaped `ppl --ub 1 --ctx 12288` prints identical values
   (full printed precision/per-chunk) on both arms. If q4_0 is exercised as a
   second KV type, compare q4_0 vs q4_0 only. Vulkan stage 2: same-binary KLD
   at control floor; if any type (notably q4_1/q5_1) drifts beyond the floor,
   narrow the Vulkan raw type set or reject that arm (q8_0 expected bit-exact:
   single half rounding `d*q` on both paths; state this in the evidence).
3. **Speed:** HIP decode at **16K and 64K**, shipped gates fixed, on-vs-off over
   3 order-reversed rounds: **≥2 % e2e win** in both pairings (paired medians;
   use the weaker pairing). No regression at 8K (allow ≤1 % noise, must not be
   negative in both orders); prefill `pp2048@16K/64K` no loss (within ±1 % and
   not negative in both orders); F16 KV on/off identical within noise. If 16K
   falls below 2 %, accept only under the TUNING-ROLES exception if **all** of:
   bit-exact PPL/KLD, trace/op-level shows work and bytes strictly removed,
   prefill no loss, transient activation memory reduced. Otherwise reject.
4. **Generic / safe:** no model/layer/shape/expert constants; type + shape +
   probe + env gating only; off path (`LLAMA_IDX_K_RAW=0`) byte-identical graph;
   unsupported backends fall back with no scheduler copy of the indexer cache;
   stage-2 Vulkan support reports unsupported when not implemented.
5. **Mechanism evidence:** trace (if run) shows q8_0 `k_get_rows` pooled calls
   removed/reduced and raw gather + quantized lightning kernel present; op
   perf rows recorded. Both are `run.py` artifacts.

## Risks and what would prove the plan wrong

1. **Raw-copy kernel efficiency on 8 CUs / 136-byte rows.** Current gather is
   only ~25 GB/s effective; a naive one-row-per-block kernel can leave lanes
   idle and miss the 35–60 GB/s assumption. Falsifier: op perf / trace raw
   gather per pooled call > current ~106 µs at 16K (or <15 GB/s); e2e <1 %.
   Mitigation: 8-byte vector path, rows-per-block/WG shape, occupancy gate;
   keep small rows on scalar (the #25929 HIP regression warning).
2. **q8_0 lightning indexer vec kernel slower than F32.** The vec kernel's
   q8_0 instantiation is already compiled (`lightning-indexer.cu:697-705`,
   vec K dequant at 233-245) but has not been timed on gfx1152; dequant adds
   instructions/registers and could spill. Falsifier: `LIGHTNING_INDEXER`
   q8_0 perf > f32 perf at kv=4096/bs=1, or >0.45 ms/token at 16K in trace.
3. **Vulkan dequant arithmetic.** `lightning_indexer.comp` stages K with
   `FLOAT_TYPE` (fp16 on this device) and its q8_0 dequant multiply is in
   fp16; F32-get-rows stores the float product then casts to fp16. For q8_0
   and q4_0/q5_0 the operands are exact so single rounding should agree;
   q4_1/q5_1 add a bias and could double-round by 1 ulp. Falsifier: Vulkan KLD
   above control floor for the tested KV type; action: narrow allowed types or
   reject Vulkan stage (keep HIP).
4. **Probe/fallback gap.** A backend claiming support incorrectly or the probe
   missing the score node would leave the quantized indexer on another device,
   causing scheduler copies of the whole cache (the #34479 failure mode).
   Mitigation: new op means default `supports_op=false` everywhere else;
   register both the raw gather and the lightning score; assert trace shows no
   added split/copy. Falsifier: any `on` trace with an extra copy/split or
   layer-mismatch warning not disabling the gate.
5. **Core enum/plumbing omissions.** Removing/forgetting a switch (CPU, meta,
   CUDA, Vulkan, backward) could abort on an unrelated model/test. Mitigation:
   the added test suite plus existing `GET_ROWS`/`test-backend-ops` run;
   compile all built targets (HIP + Vulkan) after the change. Falsifier:
   abort in `ggml_backend_meta` or another backend switch.
6. **Numerics at prefill.** CUDA tile path stages K in half2: F32 path loads
   float→half2; q8_0 path dequantises float (`dequantize_V_q8_0<float,4>`,
   `d * qs`) then half2; identical operands/rounding expected. Falsifier: KLD
   at c512 (prefill shape) moves above control floor; action: investigate tile
   path before proceeding.
7. **Gate/probe overhead or graph reuse.** `auto_fikr` resolution adds a
   reserve graph; if it leaves stale graphs or reallocates, shape may re-plan.
   Falsifier: extra graph reallocs in logs or off-arm trace difference.

## Next if it fails

Re-rank, do not improvise (implement->plan transition on a blocker, reviewer
reject -> plan):

- Raw gather wall (op >106 µs/16K or <2 % e2e): first tune the raw-copy kernel
  shape/vector width (and occupancy), and/or adopt the **C** fallback: fix the
  short-row CUDA `get_rows` shape (bit-exact, no new op) + optionally port
  #34419 for Vulkan; if C clears 2 % at 16K with less risk, prefer it; else
  record C as sub-bar and close A1b.
- Quantized indexer wall (q8_0 vec > F32): inspect its register/scratch in the
  trace (`GGML_TRACE`/rocprof kernel metadata) and decide between a dedicated
  q8_0 vec dot path (new plan, kernel-level) or the F32 path + #34419/C;
  do not start candidate **B** or a new kernel in this iteration without a new
  plan.
- If 16K is sub-2 % but bit-exact and work-removal is proven, apply the
  TUNING-ROLES exception only if prefill/no-regression/removed-work all hold;
  otherwise reject and move to the next re-ranked item in CHECKLIST (§6
  multi-stream serving or §3 library knobs), not to another variant of this
  mechanism.

## Wind-down / resume note (2026-12-15)

Today's work window ends **11:25 (wind down)**; if not complete, resume
**15:30**. Structure the work so a partial result is still a clean fallback:

1. **Minimal first cut (must land by wind-down):** core `GGML_OP_GET_ROWS_RAW`
   API + CPU reference + meta case + CUDA/HIP kernel + CUDA supports/dispatch/
   batch-size + qwen4exp/`kpool_access`/context probe + `LLAMA_IDX_K_RAW` gate
   + tests; build dual HIP+Vulkan and pass `test-backend-ops` for `GET_ROWS_RAW`
   and `LIGHTNING_INDEXER`; run the two op-perf gates; record build/test rc and
   diff in the implementer report. With Vulkan unimplemented, Vulkan reports
   unsupported and the probe falls back to the old F32 graph — the off path and
   Vulkan path remain exactly today's.
2. **Optional stage 2:** Vulkan `get_rows_raw` shader/pipeline/supports/dispatch
   only after stage 1 is reviewed/accepted and only if its op gate passes. If
   time runs out, ship stage 1 with Vulkan fallback; do not leave a half-wired
   Vulkan path or change the default gate.
3. If a blocker invalidates the mechanism (op gate fails, build cannot be made
   backend-safe, or a shape/arith change outside this plan is needed), the
   implementer stops and reports to the planner; do not improvise a new
   direction or run the e2e matrix on an unaccepted diff.
