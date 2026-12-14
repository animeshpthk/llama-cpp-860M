# TUNING-PLAN iter10 — producer-side quantization (`quantize_mmq_q8_1` folded into its producer)

Status: plan only. No code, no build, no GPU. Target fixed by the parent
(`CHECKLIST.md` §2c); not re-ranked. Base `14c8f565c` = upstream `d6affb538` +
the 7-patch series (`src/llama-fork-dual`, clean).

**Outcome (2026-12-14): stage A measured and reverted — Qwen4 has no eligible
edge, so the port is a no-op here; it does engage on `gemma4`/`qwen35moe` with
1–3 % decode. See `bench/results/Q8-PROD-QUANT-2026-12-14.md`.**

## Scope decision (parent review, 2026-12-14)

Prior art verified as real and accurately described: #34122 (am17an, +333/−19,
7 files, open), #33426 (jthakur-nv, draft, +1315), #30489 (SongXiaoXi,
+531/−31). #34122's diff **applies cleanly** on `14c8f565c` and already carries
its own gate, `GGML_CUDA_CONVERT_SCRATCH` (default on, `=0` = current behaviour),
so the port needs no fork-local env knob.

The iteration is split into two independently measured stages:

- **Stage A (this round): port #34122 verbatim.** Norm·w → q8_1 scratch for
  MMVQ/matvec consumers, i.e. decode. Small, upstream-reviewed, already measured
  on gfx1100 (+2…+8 % decode, identical PPL), and it lands on the accept rule's
  decode branch (a decode win with no prefill loss) where our residual gap to
  Vulkan is 4–5 %. Gate kept verbatim.
- **Stage B (only after A is measured): our MMQ extension** — the norm emitter
  for MMQ plus the `dsv4_hc_pre` emitter and the shared-copy grouping, behind
  the same or a second gate. Its trace ceiling is 2.1 % and its main emitter is
  the head of each layer's dependency chain, which is the 2a failure shape; it
  gets its own matrix and its own verdict.

Removed from this plan: "arm B0 tests #33426 first". The matrix never defined
that arm, and #33426 is a 1315-line draft with no prefill number. It is replaced
by a no-GPU check before Stage B: does its `mmq.cu`/`quantize.cu` hunk apply to
our tip, and does it do anything #30489 / strix's `quantize_mmq_q8_1_swiglu` do
not. Reading its diff is allowed; porting it is not, until its own plan exists.

## Target

**`quantize_mmq_q8_1` — 2 004 ms of 75.3 s kernel time (2.66 %) at 16K prefill,
416 launches/ubatch, the largest launch count in the graph.**

`bench/results/FUSION-INVENTORY-2026-12-13.md` (16K prefill, Qwen4 IQ4_XS,
q8_0 KV, whole run, 36 ubatches of 512 tokens):

| row | total | calls/ub | ms/call | per ub (36) |
|---|---:|---:|---:|---:|
| `quantize_mmq_q8_1` | 1447 ms | 329 | 0.122 | 40.2 ms |
| `quantize_mmq_q8_1` (other layout) | 557 ms | 87 | 0.179 | 15.5 ms |
| **sum** | **2004 ms** | **416** | | **55.7 ms** |

Why this is the largest remaining *addressable* deficit and not just a big
number in a list:

- The kernel is **near the DRAM ceiling on its own traffic**: 0.122 ms/call at
  512 rows implies ≈10.5 MB moved per call ≈ 86 GB/s against the calibrated
  89 GB/s mixed-stream ceiling (`MEMORY-BW-SOURCES-2026-12-13.md`). It is not
  instruction-starved, it is *read*-starved: 4 B of f32 read per value plus
  1.125 B of q8_1 written. Producer folding is the only change that removes the
  4 B read.
- The whole 16K prefill is at 38 of 89 GB/s (43 %), so this one kernel is the
  place where bandwidth is actually being spent, and it can only be recovered by
  not re-reading the activation (`PREFILL-SCALING-2026-12-13.md` established
  that the *other* 57 % of the gap is instruction/launch, not memory).
- Baseline the accept criterion is measured against (`BENCHMARKS.md`,
  `cfg1214r5`, `-r 5`, gpu-first): ours HIP **401.1 / 295.7 / 265.7 / 234.3**
  t/s at 0/16K/64K/128K, tg128 **20.33 / 20.03 / 18.32** at 8K/16K/64K. A 2 %
  delta is above the published row sd (±1.6 % at 16K/64K) only for a paired,
  order-reversed delta — hence the matrix below.

## Prior art

Checked at planning time (dates are query day, 2026-12-14). **An implementation
exists and is measured on our backend and our model class; it does not cover the
target op.** The plan ports it and extends it.

| # | source | mechanism | measured | verdict |
|---|---|---|---|---|
| 1 | **PR #34122** `CUDA: write the q8_1 rows of RMS_NORM*w for the matmuls that read it` (open, `aman/cuda-norm-q8-scratch`) — https://github.com/ggml-org/llama.cpp/pull/34122 | `graph_optimize` reserves a scratch per `RMS_NORM → MUL` whose output is a quantized `MUL_MAT`/`MUL_MAT_ID` src1 via `add_scratch`; `rms_norm_f32` gets a `do_q8` template flag and writes q8_1 rows itself; validity via `op_params` cleared per `graph_compute`; **MMVQ only**, rows capped at `MMVQ_MAX_BATCH_SIZE` | Blackwell: +7.0/+3.0/+2.5/+0.6 % decode on 4 models, 311→120 launches/token on a 35B-A3B. **Independent HIP test by the reviewer (sbmthakur, gfx1100, ROCm 7.16): +2…+8 % decode** (30B-A3B 145.36→155.09, **+6.7 %**), PPL identical every chunk, 4522/4522 ops. Explicitly **"prompt processing with large ubatches goes through MMQ and does not use this path: pp2048 -ub 2048 20997 vs 21019"** | **ADOPT the scaffolding + the MMVQ half verbatim** (59 % of the work, already reviewed by two AMD-side contributors) |
| 2 | **PR #33426** (DRAFT) `prequantize RMSNorm and SwiGLU activations into scheduler scratch` — https://github.com/ggml-org/llama.cpp/pull/33426 | same `add_scratch` idea, larger: a planner, SwiGLU, native NVFP4, and **claims MMQ coverage** (`mmq.cu` +151) | decode only: tg32 +2.10/+1.10/+1.24/+2.12 % at d=0/100/512/4096 on Qwen3.6-35B-A3B. **No prefill number anywhere in the PR.** 1315 additions, 13 files, draft | **TEST AS AN ARM, do not port blindly.** Its MMQ half is exactly our remaining work; if its `mmq.cu`/`quantize.cu` hunks apply to `14c8f565c` and move pp2048, we adopt them and write nothing |
| 3 | **PR #30489** `fuse GLU into the MMQ Q8_1 activation quantization` — https://github.com/ggml-org/llama.cpp/pull/30489 | the *consumer-side* mirror: the GLU is computed in the q8_1 kernel, so the down projection's src1 never exists as f32 | pp2048 +1.8/+1.0/+1.7 % on a 4090, **bit-identical** down-projection outputs | **Deferred follow-up**, not this iteration: it covers a *different* edge (the 80 GLU-produced src1s), and it is already carried by strix for RDNA3.5 (row 4) |
| 4 | **strix-llama.cpp**, `src/llama-strix` branch `gfx1152-retune` @ `02958fb` | `quantize_mmq_q8_1_swiglu` in `ggml/src/ggml-cuda/quantize.cu:555` — the GLU is fused *into* the MMQ q8_1 kernel, **D4 layout only**, asserted; called from `mmq.cu:540,625` for the down projection | not quantified in their tree, but it is the RDNA3.5 validation of #30489's mechanism and our IQ4_XS weights are D4 (`mmq_get_q8_1_ds_layout` → IQ4_XS/IQ4_NL = `MMQ_Q8_1_DS_LAYOUT_D4`) | Their **decode** work is the pull version (`mul_mat_vec_q_fq_prologue`, `mmvq_kq_group_rms_norm_ok`: "y is RMS_NORM(x)*w computed inside the kernel"). Their **prefill** contribution is exactly the GLU edge we defer. No producer-side MMQ emitter anywhere in their tree |
| 5 | merged history | `#31898` `add_scratch` backend API — **already in our base** (`ggml-backend-impl.h:135`, `ggml-backend.cpp:1992`); `#25441` gate/up dedup for `MUL_MAT_ID`; `#32224`/`#31533` few-row MMQ; `#34089` fusion overlap checks; `#22522` PDL (the `ggml_cuda_pdl_lc()/pdl_sync()` in `quantize_mmq_q8_1`) | — | The scaffolding needs no new API; the PDL interaction is the main risk (R2) |

**Verdict: PORT (#34122) + EXTEND (MMQ emitters, ours).** The extension is not
"not-invented-here": #34122's author states the MMQ path is out of scope and
shows pp2048 unchanged, and #33426 claims MMQ but publishes no prefill number.
Arm B0 of the matrix therefore tests #33426 first; the homegrown emitter exists
only for what B0 cannot deliver.

Nothing in our base does producer-side quantization today: `grep
convert_lookup|CONVERT_SCRATCH|scratch.*q8_1` under `ggml/src/ggml-cuda` finds
nothing, and `block_q8_1_mmq` is written only by `quantize_mmq_q8_1` in
`quantize.cu`, never by a producer.

### The call sites (derived from `src/models/qwen4exp.cpp`, to be confirmed by arm 0)

Every `quantize_mmq_q8_1` launch is emitted from `mmq.cu:296` (plain) or
`mmq.cu:377` (`MUL_MAT_ID`), and `src1` is the tensor written by the node
immediately before. Reading the qwen4exp graph builder:

| producer op (kernel) | dst | MMQ consumers | launches/ub |
|---|---|---|---:|
| `dsv4_hc_pre` (`dsv4_hc_pre_fused`) `qwen4exp.cpp:405` | `mixed` (`hc_mixed`) | `wqkv_z` (GDN qkv+z, `:698`), `ssm_beta_alpha_cat` (`:1243`), routed `ffn_gate_up_exps` (`:1371`, id), `ffn_up_shexp` (`:1377`), attn `wqkv`/`index_q_proj`/`index_k_proj` (`:917`,`:952`) | **~170 plain + ~80 id** |
| `rms_norm_f32` × `k_bin_bcast<mul>` (`norm.cu`) `:377-380` | `xn` (norm·w, ne10 = hc·n_embd = 4× wide) | `hc_down`/`hc_down_inject` (`:389`,`:396`) | **40** |
| `k_bin_bcast<mul>` over `norm × sigmoid(z)` (`:729-732`) | `final_output` | `ssm_out` (`:1342`) | **30** |
| `k_bin_bcast<mul>` (`:1207`) | `attn_gated` | `wo` (`:1210`) | **10** |
| gate/up MMQ epilogue (fused GLU, `fusion.cu` `:271`) | GLU out | `ffn_down_exps` (id), `ffn_down_shexp` | **~80** |

The first four rows sum to 330 against the measured 329; the last row is the 87
"other layout" row. Two things the census must confirm rather than assume:
(a) which of the two trace rows is the `MUL_MAT_ID` instantiation, (b) the second
row's `ds_layout`. Neither changes the mechanism, only the emitter ordering.

**The structural multiplier:** `mixed` is quantized **4–5 times per layer** (one
copy per consumer; upstream's dedup `#25441` only exists for `MUL_MAT_ID`
broadcast at `ne11 == 1`). All of those consumers have the same `ds_layout` (D4
for IQ4_XS), the same `ne10_padded` and the same column count, so **one** folded
q8_1 copy can serve 3–4 of them. Producer folding here is not "move one launch",
it is "3.3 GB of duplicated f32 reads per ubatch become one".

## Change

**Scope statement: the mechanism is narrowed; do not fan out.** One
`graph_optimize` rule, one scratch convention, two emitters (rows 1 and 2 of the
table). Rows 3–5 are the same rule with a different producer node and are
explicitly *not* in this iteration; the GLU edge is deferred to
`#30489`/strix's D4 kernel because it needs a tile transpose that this plan does
not cover.

### Files (all under `ggml/src/ggml-cuda/`)

| file | change | origin |
|---|---|---|
| `common.cuh` | `ggml_cuda_convert_param` (`NROWS`, `TYPE`), `ggml_cuda_convert_scratch(producer)` (producer `->extra` ⇄ scratch), `ctx.convert_written` + `convert_scratch_set/clear` | **port of #34122** verbatim |
| `fusion.cu`, `fusion.cuh` | new rule `ggml_cuda_convert_add_scratch(cgraph, params)`: find `RMS_NORM → MUL` producers, find quantized `MUL_MAT`/`MUL_MAT_ID` consumers via `ggml_cuda_convert_producer()` (walks `VIEW`/`RESHAPE`), group consumers by `(ds_layout, ne10_padded, ncols)`, `params->add_scratch(...)` per group between the producer and `ggml_cuda_convert_chain_end()` | **port**, plus the grouping (new) |
| `norm.cu` | `T_convert` template param on `rms_norm_f32` + `rms_norm_convert_dst<T>`; `rms_norm_f32_dispatch` returns `bool` and declines (`vec==false`, `ncols % QK8_1`, `n4 > 4096`); `ggml_cuda_op_rms_norm_fused` looks up the scratch and passes it | **port**, with the **MMQ block layout** (`block_q8_1_mmq`) instead of `block_q8_1` |
| `dsv4-hc.cu` | `dsv4_hc_pre`: optional q8_1 store of the row it already has in registers | **new, ours** (this is the 60 % payload) |
| `mmq.cu` | before `ggml_cuda_pool_alloc<char> src1_q8_1`: `const void * y = ggml_cuda_convert_lookup(ctx, src1, group)`; if non-null skip the quantize launch and the allocation, else behave exactly as today | **port**, widened to `block_q8_1_mmq` |
| `ggml-cuda.cu` | `convert_scratch_clear()` at the end of `graph_compute`; call the rule from `graph_optimize`; **disabled when `GGML_CUDA_GRAPH_OPT=1`** | **port** |
| `graph.cuh` | `node_properties::extra_data` for CUDA-graph pointer tracking | **port** |

No new kernel, no new launch: the change is a template parameter on two existing
kernels (smallest possible shape, as #34122 did for norm). `tests/test-backend-ops.cpp`
gains nothing (it bypasses `graph_optimize`, per #34122's own note) — correctness
comes from KLD/PPL and the trace.

### Mechanism

1. At graph build, the rule attaches a scratch to the producer and records the
   last node that may read it (`add_scratch` keeps it off the allocator's
   overlap list until then — the tree already needs this because fused matmul
   epilogues write *later* nodes' dsts, `#34089`).
2. The producer kernel writes f32 **and** the q8_1 copy in **one pass** (both
   stores, from the same registers). **Dtype does not change:** `mixed` is also
   read by the router (an f32 matmul), by `hc_up` through the SiLU and by the
   `get_rows` output capture, so suppressing the f32 write is out of scope.
3. The producer sets `op_params[NROWS]` and `[TYPE]` when it writes; the MMQ
   dispatch reads `ggml_cuda_convert_lookup()`, which returns non-null only if
   rows, type, contiguity and stream match — otherwise `quantize_mmq_q8_1` runs
   exactly as today.
4. `graph_compute` clears the validity flags, so a split graph or a later
   evaluation can never read a stale copy.

**q8_1 block layout.** `block_q8_1_mmq` (256 values) differs from the MMVQ
`block_q8_1` (32 values) only in addressing: `qs` is in natural value order
(`ib = ib0 + k_block*ne1 + column`), and the per-32 scale goes into the union
(`d4[iqs/32]` for D4, `ds4[iqs/32] = (d, sum)` for DS4). So #34122's emitter
carries over, with `k_block = i0/256` and the column stride `ne1`.

**Feasibility, concretely.** `dsv4_hc_pre` (`dsv4-hc.cu:105`) is one thread per
`(i0, token)` with `i0 = ir % n_embd`: a warp holds 32 consecutive values of one
row, so `warp_reduce_max` / `warp_reduce_sum` give that q8_1 block's `d` and
`sum` with no extra traffic — the same shape #34122 used for norm. Gate:
`n_embd % QK8_1 == 0` and no warp straddles a row (`n_embd % 32 == 0`).
`rms_norm_f32` at `block_size=512` covers a 2048-wide row with 8 lanes per
q8_1 block, exactly as #34122's `static_assert(do_vec && block_size % 8 == 0)`.

### Numerics: must be bit-identical

`quantize_mmq_q8_1` (`quantize.cu:588-594`) uses

```
d_inv = 127.0f / amax;  q = roundf(x * d_inv);  d = 1.0f / d_inv;   sum = d * (int)sum_q
```

while `quantize_q8_1` (MMVQ, `quantize.cu:145`) uses `d = amax/127; q =
roundf(x/d)`. **#34122's emitter uses the MMVQ form.** Copying it into the MMQ
path would produce 1-ulp differences in `d` and occasional `q` flips. The
emitters must use the `d_inv` form so the claim stays "same binary, same bits",
the KLD gate reads the control floor exactly, and a PPL digit change is an
immediate red flag. D2S6 (Q2_K/Q3_K...) is **declined** in this cut (different
reduce widths); D4 and DS4 only, which covers IQ4_XS/IQ4_NL/Q8_0/Q4_0/Q4_K/Q5_K.

### Declines (the fast path must fall through, never assert)

- producer output not `F32`/`BF16`, not contiguous, `ne0 % QK8_1_MMQ != 0`,
  `ne0 > 4*4096` (the #34122 cap);
- consumer `src1` has a view offset, is not contiguous, or its `ne[0]` differs
  from the producer's `ne[0]`, or total rows ≠ producer rows;
- `ds_layout == D2S6`, `ids != nullptr` with `dedup_bcast`/scatter layout
  (`quantize_scatter_mmq_q8_1`), native FP4 (`GGML_PREC_Q4`), or a fused gate
  (`fusion->gate != nullptr` on the MMQ side, which changes nothing but is not
  covered by a test yet);
- `ctx.curr_stream_no != 0` (split graph), `GGML_CUDA_GRAPH_OPT=1`, or the
  producer and consumer are in different `graph_compute` calls;
- more than 2 consumer groups per producer (fold the first two, decline the
  rest); scratch bytes for all groups > 64 MiB; `nrows > 2048`.

### Env gate

**Stage A uses upstream's gate, kept verbatim: `GGML_CUDA_CONVERT_SCRATCH`,
default on, `=0` disables.** The gate proposed above
(`GGML_CUDA_FUSE_Q8_1_PROD`) belongs to **stage B** and does not exist in the
stage-A binary; a plan arm that sets it would leave both arms gate-on (default)
and report a false null. Reviewer finding B1, 2026-12-14.

Stage B gate (to be added with the MMQ emitters): `GGML_CUDA_FUSE_Q8_1_MMQ`,
`0` default, `1` all MMQ emitters, `2` norm-only attribution. The off path must
be identical *source* as well: the emitters live in a `do_convert`/`if constexpr`
instantiation that the off path never launches.

Also required by the parent: whether this is HIP-only. **Yes, HIP/CUDA only**
(`fusion.cu` is the CUDA backend's file, as with the existing 11 rules). Vulkan
has the same structure — a separate `quantize_q8_1_x4` pipeline
(`ggml-vulkan.cpp:4019,7620`, `can_quantize_y` at `:7717`) — so a Vulkan port
exists but is a shader change, out of scope. Our HIP lead over Vulkan is only
5–7 %, so a Vulkan port is not where the remaining prefill deficit is.

## Expected gain

Arithmetic from the trace, not from the inventory's "~2-3 %":

- **Hard ceiling: 2.66 %.** 2 004 ms of 75.3 s. Folding the 329-call row only:
  1.92 %. Folding the 87-call row only: 0.74 %.
- **What folding actually removes: the f32 read, not the kernel's whole cost.**
  Per activation value the kernel moves 4 B read + 1.125 B written (q8_1,
  36 B per 32 values); after folding the read is free (value in registers) and
  the 1.125 B write stays, now issued by the producer. So at best 78 % of the
  kernel's bytes disappear → **0.78 × 2.66 % = 2.1 %**.
- **Is that reachable?** 55.7 ms/ubatch for ≈10.5 MB per 0.122 ms call implies
  60–86 GB/s, i.e. 67–97 % of the 89 GB/s measured ceiling: the kernel is
  bandwidth-limited, so removing bytes removes time roughly 1:1. It is **not**
  launch-limited (416 launches at 0.122–0.179 ms each is not a launch-bound
  surface), which is why the inventory's "largest launch count" framing alone
  would over-promise.
- **Sharing multiplies it.** `mixed` is quantized 4–5×/layer today. Collapsing
  those to one copy is where the 2.1 % comes from; a per-edge "fold one launch
  into one producer" implementation without sharing yields ~0.6 %.
- **Decode is separate and already measured.** #34122 on gfx1100: +2…+8 % decode
  (+6.7 % on a 30B-A3B), 289→96 quantize launches/token, PPL identical.

**Estimate: +1.4 … +2.1 % e2e on `pp2048` at 16K and 64K (central ≈1.8 %), and
+2 … +6 % on `tg128`** if the MMVQ half reproduces on gfx1152. The prefill
number is *at* the accept line, not comfortably above it; that is stated up front
so a 1.6 % result is read as "mechanism confirmed, gain below the bar" and not as
a failed implementation.

## Test matrix — stage A (authoritative, reviewer 2026-12-14)

Stage A is **decode-only by construction**: the reservation is
`MMVQ_MAX_BATCH_SIZE` (8) rows and the producer declines above that
(`fusion.cu:3454`, `norm.cu:1000`), and MMVQ is only dispatched at
`ne11 ≤ 8`; at ub 512/2048 the fast path is never taken and the f32 output is
bit-identical. Every prefill arm of the original table is therefore null by
construction and is **not** run for stage A (reviewer B2).

Protocol: `bench/run.py` only, `-r 5` (`--reps 5`; the runner default is 3),
`gpu-first`, arms interleaved and order-reversed (off/on/on/off/off/on, three
rounds). Default gate state is **on**, so only the off arm passes
`--env GGML_CUDA_CONVERT_SCRATCH=0`. `b pair` cannot express a same-binary env
A/B (one `--env` for both arms), so each arm is a separate `b abs`.

| # | what | command | pass looks like |
|---|---|---|---|
| A1 | decode 8K, A/B | `run.py b abs iter10-tg8-{on,off} BIN 8192 --pp 0 --tg 128 --reps 5 [--env GGML_CUDA_CONVERT_SCRATCH=0]` ×3 order-reversed | paired delta from **20.33 t/s**; expect +2…+8 % if it reproduces #34122 |
| A2 | decode 64K, A/B | same at `65536`, from **18.32 t/s** | same sign as A1 |
| A3 | prefill null-check | `run.py b abs iter10-16-{on,off} BIN 16384` once each | **0 ± noise**; anything else means the reservation or `extra` plumbing disturbed the graph |
| A4 | decode numerics (the gate) | `run.py ppl iter10-ub1 BIN --ub 1 --ctx 12288 [--env GGML_CUDA_CONVERT_SCRATCH=0]` | identical to **4 dp** (bit-exact by construction) |
| A5 | decode trace | `run.py p iter10-dec BIN 16384 --tg 128` on both arms | MMVQ `quantize_q8_1` launches **gone**; `rms_norm_f32` ms/call growth smaller than the removed time (R1/R3/R5 stop rule) |

Dropped for stage A: the `=3` census arm (no such mode exists in the diff —
reviewer B3), the `-c 512 --chunks 4` KLD (vacuous at ub 512), and arm 9
(`test-backend-ops` bypasses `graph_optimize`, so it proves nothing about the
change).

## Test matrix — stage B (later; not runnable for stage A)

Kept for the MMQ extension, where the emitter is live at ub 512 and the
prefill arms below are the real ones. Arm 0's census must be *built* as part of
stage B if it is wanted; it does not exist today.

| # | what | command | pass looks like |
|---|---|---|---|
| 0 | census, gate `=3` printing at graph-optimize | `run.py b abs iter10-census BIN 16384 --env GGML_CUDA_FUSE_Q8_1_MMQ=3` | producer→consumer→`ne10/ne11/layout` counts account for 329 + 87 |
| 1 | prefill 16K, A/B | `run.py b abs iter10-16on BIN 16384 --env GGML_CUDA_FUSE_Q8_1_MMQ=1` and `=0`, 3 rounds | paired delta from 295.7 t/s |
| 2 | prefill 64K, A/B | `run.py b abs iter10-64on BIN 65536 --env …=1` and `=0`, 3 rounds | paired delta from 265.7 t/s |
| 3 | attribution | `run.py b abs iter10-16norm BIN 16384 --env …=2` | isolates the norm emitter from the hc_pre emitter |
| 4 | decode 8K and 64K | `run.py b abs iter10-tg64 BIN 65536 --pp 0 --tg 128 --env …=1` and `=0` | no decode regression vs stage A |
| 5 | KLD, prefill/MMQ path | `run.py k iter10 BIN BIN --env-base …=0 --env-test …=1 --ctx 512 --chunks 4` | same-binary floor (mean ≈ −9e-6, max ≤ 1e-6, top-p 100 %) |
| 6 | KLD vs the base build | `run.py k iter10-base <base bin> <test bin> --ctx 512 --chunks 4` | control floor |
| 7 | decode-path numerics | `run.py ppl iter10-ub1 BIN --ub 1 --ctx 12288 --env …=1` and `=0` | 4 dp |
| 8 | trace, per-kernel proof | `run.py p iter10 BIN 16384 --env …=1`, bucketed by ubatch | `quantize_mmq_q8_1` rows **gone**; producers grow by less than the removed time |

No 16K PPL (OOM). Perplexity stays `-ub 512`; the decode arm is `--ub 1`.

## Accept criteria

**Stage A (this round)** — the decode branch of the project rule, because stage A
cannot act on prefill (reviewer B2/B4):

1. **≥ 2 % paired `tg128` at 8K (≥ 3 % reproduces #34122's gfx1100 result), same
   sign at 64K, with prefill unchanged** (A3 within noise, < 0.5 %). This is the
   "decode win with no prefill loss" clause. A 1–2 % decode result is recorded as
   a mechanism win below the bar, not shipped as a performance patch.
2. **PPL at `--ub 1` identical to 4 dp** (A4). Bit-exactness is the design claim;
   any digit change means the emitter diverged from `quantize_q8_1`.
3. **Trace (A5)** shows MMVQ `quantize_q8_1` launches gone and `rms_norm_f32`
   growth smaller than the removed time. A win with the trace unread is not
   accepted.

**Stage B (later)** — the prefill criteria, applied only to the MMQ extension:

4. **≥ 2 % paired e2e on `pp2048` at 16K or 64K** (median of 3 order-reversed
   rounds, same sign, ≥ 2× the paired sd), with no prefill loss at the other
   depth (< 0.5 %) **or** a further decode win with no prefill loss.
5. **KLD at the same-binary control floor** on `-c 512 --chunks 4`, PPL at
   `--ub 1` identical to 4 dp (the `d_inv` arithmetic of `quantize_mmq_q8_1`,
   not the MMVQ form).
6. Arm 8 shows `quantize_mmq_q8_1` gone *and* the producer growth smaller than
   the removed time.

## Review record (2026-12-14)

Stage A reviewed by a fresh context against the diff, verdict **accept** on the
code with no defect found, and four blocking findings in the *measurement
contract*, all now fixed in this file:

- **B1** the matrix set `GGML_CUDA_FUSE_Q8_1_PROD`, which nothing reads; both
  arms would have been gate-on and reported a false null. Stage A uses
  `GGML_CUDA_CONVERT_SCRATCH` (default on).
- **B2** stage A cannot act on prefill: the reservation is 8 rows
  (`MMVQ_MAX_BATCH_SIZE`), the producer declines above it, and MMVQ is only
  dispatched at `ne11 ≤ 8`. Prefill arms and the `-c 512 --chunks 4` KLD are
  null by construction; only decode arms measure this change.
- **B3** the `=3` census arm does not exist in the diff. Dropped for stage A.
- **B4** the accept criterion must be the decode branch. Done (see above).

Verified clean (not just repeating the PR's claims): `extra`/`extra_data` are
used by nothing else in our CUDA backend and every tensor is `extra = NULL`
initialised; the reservation window always starts at the `RMS_NORM` and ends at
`max(chain_end)`; `nrows > 8` plus the exact-`NROWS` consumer check makes a
partial read impossible; flags are cleared per `graph_compute` and the scratch
is recreated per `split_graph`; the emitter is bit-exact against
`quantize_q8_1` (same `d = amax/127`, `roundf(x/d)`, integer sum, same tail
zeroing); f32 values cannot change because only stores are added.

Carried into stage B (from the implementer's read, not yet acted on):

- `RMS_NORM+MUL+ADD` is the *preferred* fusion and has no convert emitter, so a
  scratch is reserved on those edges and never written (flags stay 0 → fallback;
  wasted memory only). Either add the emitter there or skip registration.
- `horizon = 8` is a heuristic: a fused kernel writing a dst more than 8 hops
  away could overlap a live scratch. Our longest chains are 2–3 hops today;
  keep KLD in the loop instead of trusting the trace.

## Risks, and what would prove the plan wrong

- **R1 — the 2a failure mode: a longer critical path instead of a shorter one.**
  `dsv4_hc_pre` is the head of each layer's dependency chain; its consumers
  cannot start before it retires. Adding a 0.28×-row store lengthens it. GDN
  chunk fusion was rejected on exactly this shape (`-1.6 %` at 16K because the
  fused conv re-read `x` on the prep kernel's critical path,
  `GDN-CHUNK-FUSION-2026-12-14.md`). Measure `dsv4_hc_pre_fused` ms/call
  before/after in arm 8, not just the presence of the win.
- **R2 — PDL already hides the quantize kernel (the single falsifier).**
  `quantize_q8_1` and `quantize_mmq_q8_1` begin with
  `ggml_cuda_pdl_lc()/pdl_sync()` (#22522), so they already overlap the
  producer's tail; their wall cost can be below the nominal per-call time.
  Stage A form: if A1/A2 show < 2 % while A5 confirms the MMVQ quantize launches
  are gone and `rms_norm_f32` grew by less than the removed time, the read was
  already hidden and the mechanism is worth ~0 for decode — stop, re-rank.
  Stage B form: same test on arms 1/2/8 for MMQ. (That is also the honest
  reading if the gain lands at 1.5 %.)
- **R3 — register pressure / occupancy.** The `do_convert` instantiation keeps
  the 4-float value set alive across the store (`xs[]` in #34122's version) and
  may drop the norm kernel's occupancy. It is a fixed cost on 1.5 s of
  `rms_norm_f32`; if arm 8 shows `rms_norm_f32` +20 % the norm emitter loses more
  than it saves and must be dropped (arm 3).
- **R4 — numeric divergence.** Covered by construction (`d_inv` form, D2S6 and
  FP4 declined, DS4 sums accumulated as ints). Residual risk: making the
  bf16 producer path exact requires quantizing *after* the cast to the stored
  type, as #34122 does; skipping that would differ by one ulp on bf16 models
  (irrelevant to Qwen4 IQ4_XS, which is f32 activations, but do not silently
  drop the cast).
- **R5 — reader efficiency.** The producer stores 4 B per lane (8 ints per warp
  per 32-value block) where the standalone kernel's grid is column-major. If the
  q8_1 stores serialise in the producer, arm 8 shows the growth exceeding the
  saving — same stop rule as R1.
- **R6 — scratch memory (corrected by the reviewer).** Stage A reserves
  `MMVQ_MAX_BATCH_SIZE (8) × padded_row_blocks × sizeof(block_q8_1)` — 18 KB for
  a 2048-wide row (74 KB for the merged 8192-wide hyper-connection row), not the
  47 MB the first draft estimated (that figure was the
  stage-B `hc_down` source at ub 2048). There is **no** 64 MiB cap and **no**
  `nrows > 2048` decline to add: the producer already declines above 8 rows and
  the scratch sizing follows from that. The only memory question for the tester
  is the compute-buffer size at `-ub 512` vs `-ub 2048`, which already has its
  own answer (keep `-ub 512`, AGENTS.md).
- **R7 — portability.** Porting #34122 verbatim imports its `GGML_CUDA_GRAPH_OPT`
  exclusion and `extra`-pointer plumbing. If `add_scratch`'s lifetime contract in
  our base differs from #34122's snapshot (it was written against `master` on
  2026-12-08), the rule must use `ggml_cuda_convert_chain_end` exactly — a
  shorter lifetime lets a fused epilogue overwrite the scratch (silent wrong
  results, caught only by KLD).

## Next if it fails

Re-rank; do not improvise (loop contract: review→plan on reject).

1. **Gain 0.5–2 % (most likely outcome):** keep the MMVQ/decode half (it is
   measured, upstream-reviewed, and satisfies accept criterion 1's decode
   branch), and take the **GLU edge** next: port strix's
   `quantize_mmq_q8_1_swiglu` (`quantize.cu:555`, D4-only, bit-exact, matches our
   IQ4_XS) plus the `MUL_MAT_ID` variant, which covers the remaining 80
   down-projection launches (0.74 % ceiling by trace, +1.0–1.8 % by #30489's own
   pp2048 measurement). Its ceiling plus this plan's is 2.66 %.
2. **< 0.5 % with the trace showing the reads were already PDL-hidden:** the
   `quantize_mmq_q8_1` surface is closed for MMQ. Next target is CHECKLIST §2b
   (`rms_norm_f32` 1.5 s + `k_bin_bcast` 1.0 s folded into consumers — a
   launch-removal mechanism, not a traffic one), then §2d
   (`convert_unary_cont_vec4`, 0.9 s). Do not re-attempt the MMQ quantize from
   another angle in the same series.
3. **Prefill wins but decode regresses** (norm emitter hurting MMVQ): split the
   gate into `GGML_CUDA_FUSE_Q8_1_PROD=prefill-only` and land that; #34122's
   MMVQ half can be revisited on its own after `hip-iter7-gdn-nofuse`'s lesson
   (multi-token prologue fusion has burned us before).
4. **#33426 turns out to work as-is on our base in arm 0/1:** drop the homegrown
   emitters entirely, carry #33426 as a patch with `pr:33426`, and this plan
   reduces to its test matrix.
