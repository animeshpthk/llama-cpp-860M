# TUNING-PLAN iter11 — §2b: norm + scalar folding into consumers

Status: plan only. No code, no build, no GPU. Target fixed by the parent
(`CHECKLIST.md` §2b), not re-ranked here — but the arithmetic below says the
target's ceiling is **1.5 %**, below the ≥2 % bar, and the plan is written so
that outcome is declared in advance rather than discovered after a week.

Source under test: `src/llama-fork-dual` @ `14c8f565c` (7 patches, clean).
Trace re-read for this plan: `bench/direct/results/logs/ixt-tag_kernel_trace.csv`
(`llama-bench -p 2048 -n 0 -d 16384 -r 1`, Qwen4 IQ4_XS, q8_0 KV) — the same file
the inventory came from.

---

## 1. Target

`FUSION-INVENTORY-2026-12-13.md`, 16K prefill, 36 ubatches × 512 tokens,
75.3 s of kernel time. Re-derived from the inventory, not copied:

| row | ms | calls/ub | calls total (×36) | ms/call | share |
|---|---:|---:|---:|---:|---:|
| `rms_norm_f32<512>` | 1504 | 92 | 3312 | 1504/3312 = **0.454** (table 0.456 ✓) | 2.00 % |
| `k_bin_bcast<op_mul>` | 648 | 114 | 4104 | 648/4104 = **0.158** ✓ | 0.86 % |
| `k_bin_bcast<op_add>` | 341 | 113 | 4068 | 341/4068 = **0.084** ✓ | 0.45 % |
| **combined** | **2493** | | | | **3.31 %** |

3.31 % of 75.3 s, i.e. **69.2 ms of the 2092 ms ubatch**. Largest addressable
item after the quantize family. The three rows are mutually consistent with the
ubatch count, so the inventory's arithmetic stands.

### 1.1 What the trace actually contains (this changes the target's shape)

The CSV was re-read per instantiation. Only **two** `rms_norm` instantiations
exist in the whole run:

| Kernel_Id | signature | meaning |
|---|---|---|
| 254 | `rms_norm_f32<float, 512, 1, true, **true**, false, false, float>` | 4th template arg = `do_multiply` → **RMS_NORM + MUL is already fused** |
| 320 | `rms_norm_f32<float, 32, 1, true, **false**, false, **true**, float>` | 7th arg = `do_scale` → **RMS_NORM + SCALE is already fused** |

There is **no bare `rms_norm_f32` and no `MUL` next to a norm** in the trace.
Both fusions are our own rules (`ggml/src/ggml-cuda/fusion.cu:1192-1235` and
`:1237-1249`, applied at `:3161` and `:3166`), and both fire. **Half of §2b —
"fold the scalar mul into the norm" — is already shipped and already measured
here.** What is left of §2b is the *other* direction: fold the norm into what
reads it.

Geometry, decoded from the CSV (grid/workgroup/VGPR columns; the grid field
reports `blocks × blockdim`):

* `rms_norm<512,1,true,true>` grid = (4, 512) blocks of 512 threads, i.e.
  `nrows = hc = 4`, `nchannels = n_tokens = 512`, and `n4 ≤ 512` → `ncols = 2048`
  (`norm.cu:540-541` selects the 512-block for `n4 ∈ (256, 512]`).
* `dsv4_hc_pre<true>` grid = 1 048 576 threads = `n_embd × n_tokens` = 2048 × 512.
* `dsv4_hc_post_fused` grid = (8, 512) blocks = `ceil(n_embd/256) × n_tokens`.

So **n_embd = 2048, hc = 4, wide row `hc·n_embd` = 8192, T = 512**. (This
corrects the "5120 vs 20480" figure in `HANDOFF.md:80`: at 5120 the norm row
alone would need 160 GB/s, above the box's 102 GB/s DRAM-add ceiling; at 2048 it
computes to 77 GB/s, which is what the trace shows. Arm T0 below re-confirms it
from the grid before any code.)

Consequences:

* The `rms_norm` row = **81 hyper-connection norms** (2 per layer × 40 layers +
  the head mix) **+ ~11 PLE grouped norms** — all 2048-wide, all with the gamma
  already folded, **33.6 MB moved per call** (16.78 MB read + 16.78 MB write) in
  0.436 ms = **77 GB/s = 75 % of the DRAM-add ceiling**.
* Each of those norms has **exactly two readers** (source, `src/models/qwen4exp.cpp:363-433`):
  1. `build_lora_mm(w_down/_down_inject, xn)` at `:389`/`:396` — one MMQ, and the
     trace shows it: dispatch 289 norm → 290 `quantize_mmq_q8_1` → 291 `mul_mat_q`
     → 292 `scale_f32` → 293 `silu`;
  2. `ggml_dsv4_hc_pre_gated(...)` at `:405` → `dsv4_hc_pre<true>` (dispatch 335).
* The wide tensor's traffic per hc mix: norm 33.55 MB + quantize 21.5 MB
  (16.78 read + 4.72 q8_1) + `hc_pre` 37.75 MB (16.78 xn + 16.78 gate + 4.19
  mixed). 93 MB in ~1.17 ms ≈ 80 GB/s. The whole subgraph is **~4.5 % of the
  ubatch** and it is bandwidth-bound, not launch-bound.

## 2. Prior art

| # | where | what it does | measured | verdict |
|---|---|---|---|---|
| 1 | **#34122** `CUDA: write the q8_1 rows of RMS_NORM*w for the matmuls that read it` — https://github.com/ggml-org/llama.cpp/pull/34122 (open, am17an) | `graph_optimize` reserves scratch for an `RMS_NORM → MUL` whose dst is a quantized `MUL_MAT`/`MUL_MAT_ID` `src1`; the norm writes the q8_1 rows; MMVQ reads them. Gate `GGML_CUDA_NORM_Q8`, default on | 5090 decode +7.0/+3.0/+2.5/+0.6 %; 145→48, 311→120 quantize launches/token; **pp2048 unchanged** ("large ubatches go through MMQ and do not use this path") | **Adopt the scaffolding, extend.** We already ported, measured and reverted it: `results/Q8-PROD-QUANT-2026-12-14.md` — on Qwen4 it never launched, 0 non-`void` instantiations, tg128 −0.2 %, ppl identical. Cause: the matcher requires `producer ne0 == consumer ne0`; Qwen4's norm produces `n_embd` = 2048 and its matmul reads `hc·n_embd` = 8192. **That merged-row edge is exactly the gap this plan fills.** |
| 2 | **#33426** (draft) `prequantize RMSNorm and SwiGLU activations into scheduler scratch` — https://github.com/ggml-org/llama.cpp/pull/33426 | planner + prequantize into scheduler scratch, claims MMQ coverage (`mmq.cu` +151) | decode only, +2.10/+1.10/+1.24/+2.12 % at d=0/100/512/4096; **no prefill number anywhere** | **Not the basis.** Its quantizer still *reads the f32 producer output*, so it can only remove duplicate quantize launches (Qwen4 has one consumer per xn), never the 4×-wide write. Test as an arm only if it lands and its MMQ hunk applies to `14c8f565c`. |
| 3 | **#30489** `fuse GLU into the MMQ Q8_1 activation quantization` — https://github.com/ggml-org/llama.cpp/pull/30489 (open) | consumer-side mirror: the gated activation is computed inside the q8_1 kernel, the f32 intermediate is never written | pp2048 +1.8/+1.0/+1.7 % on a 4090, **bit-identical** down-proj outputs | **Different edge**, deferred: it covers `{GLU, MUL_MAT(_ID)}` (the gate/up → down edge, already D4-fused in strix). It does not cover a *norm* producer. Cited because it proves the mechanism and the numerics claim. |
| 4 | **#33287** `vulkan: fuse RMS_NORM + SCALE` — https://github.com/ggml-org/llama.cpp/pull/33287 (open, jeffbolznv) | "catches the pattern in `build_gdn_l2_norm`" | tg128 +2.7/+2.6/+2.5 % on Qwen3.6/3.5/Qwen3-Next | **Already in our tree on both sides** (`fusion.cu:1237`, and the trace's Kernel_Id 320 is exactly this pattern). Contributes **0** to iter11; recorded so the next planner does not "discover" it. |
| 5 | **#33868** (merged) GDN prologue fusion | folds q/k norm + gate/beta into the *sequential* GDN kernel, excludes the chunk path, and **matches `rms_norm_f32`'s sum order** so the fused norm is bit-identical | — | **Source of the numeric requirement** adopted in §5, and prior evidence that a norm fold is only profitable when the consumer owns the whole row. |
| 6 | **strix-llama.cpp** `gfx1152-retune` @ `02958fb`, `ggml-cuda/mmvq.cu:2866-2876` + `:2922-2933` | `mmvq_kq_group_rms_norm_ok`: "y is RMS_NORM(x)*w computed inside the kernel"; `mul_mat_vec_q_kq_group_wide` takes `norm_x`, `norm_w`, `norm_eps` and stages the row in `ncols·4` bytes of LDS | not quantified in their tree | **Does not port to prefill, and does not answer the shared-norm problem.** Its guard is `ggml_nrows(x) == 1` (decode), `ggml_nelements(w) == ncols` (one gamma row), and `y == mul` — i.e. it only exists because at decode the norm has **one** reader and **one** row that fits in 8 KiB of LDS (our `n_embd = 2048` sits exactly on their `ncols/4 <= 512` limit). At prefill (512 rows) it declines. What it *does* transfer is the proof that `n_embd = 2048` fits LDS, which is why the plan's second arm can re-read `x` cheaply. |
| 7 | merged history / our own rules | `fusion.cu` carries 11 rules: `depth_mix`, `gdn_prologue`, `hc_weights`, `inkling2`, `l2_clip`, `loop_ctrl`, `rel_bias`, `short_conv`, `situ`, `ssm_conv_hist`, `ssm_conv_state` (+ the adjacency nets at `:3136-3199`) | — | **None covers a norm with two readers.** The open `rms_norm`-titled PR set (9 items, `gh search`-equivalent via the GitHub API) contains #33287 (scale), #34422/#33137 (workgroup sizes), #30184 (residual add, OpenCL) — no producer-side emitter for a merged row. So the plan's mechanism is **homegrown**, and it earns that by (1) #34122 declining on precisely this topology, measured on this model, and (2) strix's version being decode-only by construction (`nrows == 1`). |

`git log`/`gh` could not be executed in this context (shell denied); the PR
metadata above came from the GitHub API and the diffs were read through the
sources named. The 11 rules were read in the tree, not assumed.

## 3. Change

**One mechanism, two increments, one gate.** Answer to the parent's question
first, because it decides the design:

* **(c) better addressing — refuted.** The norm runs at 77 GB/s and `hc_pre` at
  72 GB/s against a measured 102 GB/s DRAM-add ceiling, with coalesced 16 B
  accesses (grid `(4, 512)` blocks, one `float4` per thread per row). There is no
  addressing defect; the rows are bytes.
* **(b) fold `k_bin_bcast` into the consumer's epilogue — mostly already done,
  and the rest is diffuse.** The gamma mul (norm) and the gate mul
  (`UNARY+MUL`, `fusion.cu:1291/:3181`) and the `SCALE` after `build_gdn_l2_norm`
  are fused; the trace proves all three fire. What survives is 227 broadcast
  muls/adds whose largest single member is the shared-expert gate
  (`mul(ffn_shexp, sigmoid(shared_gate))`, 40/ub ≈ 6 ms = **0.3 %**); their
  correct home is #30489's consumer-side q8_1 kernel (§2c), not this plan.
* **(a) consumer computes the norm so the 4×-wide tensor never materialises —
  half-true, and the half that is true is the whole plan.** A fold into *one*
  reader saves nothing: the other reader still forces `xn` to be written. And a
  fold of *both* readers into one kernel is **impossible**, by graph order:
  `xn → quantize → hc_down MMQ → scale → SiLU → hc_up = gate → hc_pre`, so the
  second reader's input is produced *downstream* of the first. Therefore the
  only shape that removes the write is: **the norm emits the q8_1 rows for the
  matmul and a per-(stream, token) scale for `dsv4_hc_pre`, and the f32 8192-wide
  tensor is never written.**

### 3.1 Mechanism

`xn` (2048-wide × hc, i.e. 8192 per token) is currently written as f32 and read
twice. Replace with:

1. **`rms_norm_f32` writes, in the same pass and from the same registers**
   (a) the `block_q8_1_mmq` rows of `xn` in the **merged** layout
   (`ne0 = hc·n_embd = 8192`) that the `hc_down` MMQ will read, and
   (b) `scale[stream, token]` (4 × 512 f32 = 8 KiB per layer) plus nothing else.
   The f32 `dst` write is suppressed **only** for the edge the rule fused.
2. **`dsv4_hc_pre` gains `pre_normed`**: it reads raw `x` (8192 per token), the
   gate (8192), `scale` (4) and `gamma` (`n_embd×hc` f32 = 32 KiB, L2-resident),
   forms `(scale·x)·gamma` in rms_norm's operand order, then does today's gated
   stream-mean unchanged.
3. **The MMQ skips its quantize launch** for that `src1` when the scratch is
   valid for this evaluation.

Not a new kernel: a template mode on `rms_norm_f32` (the norm must keep its
block shape anyway, §5) plus a new *stateful* `try_fuse_*` rule — **not** the
`ggml_cuda_can_fuse` adjacency net, because the first consumer sits behind a
`RESHAPE`/`VIEW` (`qwen4exp.cpp:381`) and the second is far downstream.

### 3.2 Files (all `ggml/src/ggml-cuda/`)

| file | change | origin |
|---|---|---|
| `norm.cu` | `do_q8` (MMQ q8_1, merged-row addressing, D4) and `scale_out` template modes on `rms_norm_f32<512,1,true,...>` (`:127`); the vec branch `:187-232` gains the second store and the per-stream scale; `rms_norm_f32_dispatch` (`:503`) returns `bool` and declines; `ggml_cuda_op_rms_norm_fused` (`:844`) looks up the scratch | **port of #34122**, with the MMQ block layout (`block_q8_1_mmq`, `QK8_1_MMQ` = 256) instead of the MMVQ 32-value block |
| `fusion.cu` | `ggml_cuda_try_fuse_norm_q8_hc`: match `RMS_NORM → MUL` (the fused pair our tree already forms) whose dst reaches (i) a `MUL_MAT` `src1` through `RESHAPE`/`VIEW` with `ne0 = hc·n_embd` and (ii) `DSV4_HC_PRE`'s `src[0]` through the same reshape; `params->add_scratch(...)` between the norm and the *last* reader; called from `ggml_cuda_try_fuse` (`:2656`, before the adjacency nets at `:3156`) | homegrown rule, `add_scratch` (#31898, in base: `ggml/src/ggml-backend.cpp:1992`) |
| `mmq.cu` | at `:296`, `const void * y = ggml_cuda_q8_1_lookup(src1)`; non-null → skip `ggml_cuda_pool_alloc` + `quantize_mmq_q8_1_cuda`, pass `y`. The layout to reproduce is `:268-306`: `ne10_padded`, `J_best`/`nthreads_best`, `src1_load_chunk_size`, `y_block_size/QK8_1_MMQ`, `ds_layout` = **D4** for IQ4_XS (`mmq.cuh:98-100`) | port, widened to MMQ |
| `dsv4-hc.cu` | `dsv4_hc_pre` (`:104-147`, launch `:352-385`): `pre_normed` mode | homegrown (small) |
| `common.cuh` | scratch/lookup plumbing, `ctx.q8_1_written` flag | port of #34122 |
| `ggml-cuda.cu` | clear the validity per `graph_compute`; refuse when `GGML_CUDA_GRAPH_OPT=1` | port |

`tests/test-backend-ops.cpp` gains nothing: it bypasses `graph_optimize` (stated
in #34122 itself), so correctness comes from KLD + the trace, and the op tests
only guard the fallback path.

### 3.3 Env gate

`GGML_CUDA_FUSE_NORM_Q8_HC` — **default `0`** (opt-in; unlike #34122, because the
ladder has a midpoint we want to measure on its own):

* `0` — off, **byte-identical today**: the `do_q8`/`pre_normed` instantiations
  are never launched, no scratch is reserved, `quantize_mmq_q8_1` runs as now.
* `1` — **N1**: emitter only, f32 `xn` write **kept** (arm to validate the q8_1
  layout and bit-exactness in isolation).
* `2` — **N2**: emitter + `hc_pre` `pre_normed` + no f32 write (the full fold).

### 3.4 Decline conditions (fall through, never assert)

Producer: dst not `F32`, not contiguous rows, `ncols != n_embd` (i.e. not the
2048-wide hc row), `ncols % QK8_1_MMQ != 0`, not the `block_size = 512` launch
shape, `hc != 4`, `n_tokens > 2048` (scratch size), `n_embd·hc·T` scratch > 64 MiB.
Consumer: `ds_layout != D4`; `src1` has a view offset; `ne10_padded`/`J_best` not
derivable host-side; more than one MMQ reader (the `w_inject` fallback at
`qwen4exp.cpp:428`); the `DSV4_HC_PRE` reader missing (head mix without inject);
either reader in a different `graph_compute` call or a different graph split
(this model *has* a CPU-placed tensor, `-ot per_layer_token_embd=CPU`);
`GGML_CUDA_GRAPH_OPT=1`; fused-matmul epilogue writing a later node's dst that
could land on the scratch.

### 3.5 HIP-only, and Vulkan

**Yes, HIP/CUDA only** — `fusion.cu` and MMQ's q8_1 layout are the CUDA
backend's, as with the existing 11 rules. Vulkan has the same structure (separate
`rms_norm_mul`/`rms_norm_scale` pipelines, `quantize_q8_1_x4` +
`can_quantize_y`), so a port is a shader + host-pipeline change; **out of scope**,
and not where the deficit is (HIP leads Vulkan by 3.6-6.8 % at every prefill depth
in `BENCHMARKS.md`). Do not design the Vulkan version here.

## 4. Expected gain (arithmetic, per ubatch, per hc mix × 80)

Per wide row at T = 512, f32 (`n_embd = 2048`, `hc = 4`, 8192 values/token):

| kernel | bytes/mix | measured | rate |
|---|---:|---:|---:|
| `rms_norm` (read x + write xn) | 33.55 MB | 0.436 ms | 77 GB/s |
| `quantize_mmq_q8_1` (read xn + write q8_1) | 16.78 + 4.72 = 21.5 MB | ~0.21 ms | ~100 GB/s |
| `dsv4_hc_pre` (read xn + gate, write mixed) | 37.75 MB | 0.526 ms | 72 GB/s |

* **N1** (emitter, f32 write kept): norm 33.55 + 4.72 = 38.3 MB (it *grows*),
  quantize's 21.5 MB disappears → −16.8 MB/mix ≈ −0.19 ms → 80 × 0.19 =
  **15 ms/ub = 0.7 %**. Worth running only as the bit-exactness arm.
* **N2** (emitter + `pre_normed`, f32 dropped): norm read 16.78 + write 4.72 =
  21.5 MB (~0.25 ms), quantize gone, `hc_pre` unchanged (same bytes, x instead of
  xn) → 0.436 + 0.21 − 0.25 = **0.40 ms/mix** → 32 ms of 2092 ms = **1.5 %**.
* **Floor**: `hc_pre` cannot stop re-reading x (its `gate` input is produced
  after the matmul, §3), so 1.5 % is the mechanism's ceiling, not a first step.
  That is **45 % of the 3.31 %**; the other 1.8 pp is the 227 diffuse
  `k_bin_bcast` calls (largest member 0.3 %) and is not addressable by this rule.

**What I think is reachable: +1.2 … +1.5 % on `pp2048` (central 1.4 %).** Plus a
decode side effect worth measuring rather than assuming: at `T = 1` the same edge
removes one MMVQ `quantize_q8_1` per hc mix — 80 of the 457 launches/token
measured in `Q8-PROD-QUANT-2026-12-14.md`, i.e. 17 % where #34122's 62 % cut was
worth 1-3 % on other models → **+0.5 % at best**.

**This does not clear the ≥2 % bar.** Stated here so that a 1.4 % result is read
as "mechanism confirmed, target's ceiling reached", not as a failed
implementation — the iter10 stage-A precedent.

## 5. Test matrix

`bench/run.py` only, `-r 5`, `gpu-first`, same binary, arms interleaved and
order-reversed (three rounds). `b pair` cannot express a one-sided `--env`, so
every arm is a separate `b abs`.

| # | what | command (shape) | pass looks like |
|---|---|---|---|
| **T0** | **census, no code** | `run.py p iter11-census BIN 16384 --tg 0`, bucketed by ubatch | the `<512,1,true,true>` row is ≥80 calls/ub, every one with grid (4, 512) blocks of 512, every one followed by one `quantize_mmq_q8_1` on an 8192-wide src1 and by one `dsv4_hc_pre<true>`. **Anything else stops the iteration.** |
| P1 | prefill 16K, N1 | `run.py b abs iter11-16-n1 BIN 16384 --pp 2048 --tg 0 --reps 5 --env GGML_CUDA_FUSE_NORM_Q8_HC=1` ×3, plus `=0` | ≥ 0 vs off (N1 is not expected to win; it must not lose >0.3 % — a loss means the norm grew more than the quantize saved) |
| P2 | prefill 16K, N2 | same, `=2` | **≥ 2 %** paired, from 295.7 t/s HIP @16K |
| P3 | prefill 64K, N2 | `65536`, from 265.7 t/s | ≥ 1 % and **no loss** |
| D1 | decode | `run.py b abs ... 8192 --pp 0 --tg 128 --reps 5 [--env ...=2]` and `65536`, from 20.33 / 18.32 t/s | no loss; a ≥2 % win satisfies the second accept path on its own |
| K1 | KLD, standard | `run.py k iter11 <base> <test>` at `-c 512 --chunks 4`, against a **same-binary control** and the base build | at the control floor (mean ≈ 0, max ≤ 4.3e-5, top-p 100 %) — the fold is bit-exact by construction, so *any* digit change is a red flag, not noise |
| K2 | KLD shape that exercises the path | the standard shape packs 4×128 → `ne11 = 128`, which changes MMQ's `J_best`/`ne10_padded`; therefore **also** `--chunks 1 --ub 512` (one sequence, 512 tokens = the benchmark shape), off vs on and on vs off, plus K1 | both at the control floor. **A clean K1 alone is not evidence**: the arm must show the emitter instantiation fired (trace, see risk 4) |
| K3 | decode numerics | `run.py ppl --ub 1 --ctx 12288` if D1 is non-zero | identical to 4 dp |
| R1 | fallback regression | `run.py op` on `RMS_NORM`, `RMS_NORM_MUL_ADD`, `MUL_MAT` with `=0` and `=2` | all pass; the off path unchanged |
| R2 | per-kernel attribution | `run.py p iter11-n2 BIN 16384 --tg 0` with `=2` | `quantize_mmq_q8_1` −80 calls/ub; `rms_norm` ms/call growth **<** the removed quantize ms; `dsv4_hc_pre` unchanged |

Accept (protocol): **≥ 2 % paired e2e on `pp2048` at 16K with no loss at 64K and
KLD at the control floor**, or a decode win with no prefill loss. Pre-declared:
a 1.2-1.5 % result with R2's shape confirmed ⇒ write up as "ceiling reached,
§2b closed"; do not re-tune.

## 6. Accept criteria — restated

1. `pp2048` 16K **≥ +2 %** paired, 64K **≥ 0**, `tg128` 8K/64K **≥ 0**.
2. K1 **and** K2 at the same-binary control floor; PPL `-ub 512`, no 16K PPL.
3. R2 per-kernel shape: 80 fewer `quantize_mmq_q8_1` launches/ub and the norm's
   growth smaller than the time removed.
4. `=0` path byte-identical (no scratch reserved; `quantize_mmq_q8_1` count
   unchanged).

## 7. Risks and what would prove the plan wrong

1. **Head-of-chain (§2a's measured −1.6 %).** The norm is the first kernel of
   every layer. Adding a cross-warp amax over each 256-value block and 4.72 MB of
   stores in front of the matmul is the exact shape that lost before. Pre-
   registered check: R2. If `rms_norm` ms/call grows by ≥ the removed quantize
   time, the mechanism loses and the loop stops (no "tune it harder").
2. **Two readers.** If any hc mix has a third reader (the `w_inject` fallback at
   `qwen4exp.cpp:428`) or the head mix has none, the rule must decline per edge;
   a per-graph all-or-nothing leaves a stale f32 consumer and produces garbage
   that the KLD would blame on arithmetic.
3. **Register pressure / occupancy.** The norm ships at 32 VGPR; the emitter adds
   an amax, an int sum and a second store per block. Above ~48 VGPR the 512-thread
   block drops from 2 to 1 resident block per SIMD and the norm loses more than
   the fold saves. R2 catches it; so does the compiler report.
4. **The gate can be vacuous (the iter10 lesson twice over).** `-c 512 --chunks 4`
   uses `ne11 = 128`, a different MMQ `J_best` and `ne10_padded` than the
   benchmark's 512 columns, and the reservation/instantiation may differ. A clean
   K1 without the trace check is not evidence.
5. **Split graph / CPU-placed tensor.** `-ot per_layer_token_embd=CPU` puts one
   tensor on the CPU; if a layer's norm and readers land in different splits the
   scratch is stale. Must decline (lookup per evaluation), and this is why the
   gate is opt-in.
6. **Rebase burden vs value.** 6 files, HIP-only, for 1.4 %: it cannot move to
   `igpu/core` (which wants a measured win *and* a floor-clean KLD but only on
   `igpu/full` first), so it would sit in `igpu/full` and be replayed weekly for
   a sub-bar gain. That is a cost the parent must weigh, not the implementer.

**The single falsifier:** arm **T0** — if the `<512,1,true,true>` row is *not*
the ~80-per-ub hyper-connection norm with exactly one MMQ reader (via the merged
reshape) and one `dsv4_hc_pre<true>` reader, the mechanism as designed does not
apply and the iteration stops with no code written. (Secondary, if T0 passes and
code exists: R2's norm-growth vs removed-quantize comparison.)

## 8. Next if it fails — re-rank, do not improvise

* **T0 fails** (row is not the wide hc norm, or a reader is missing): the 3.31 %
  is not one mechanism. Re-derive the census per instantiation and rank by
  absolute ms; §2b is then closed as diffuse and the next target is chosen from
  the inventory *after* subtracting the already-fused families.
* **N2 measures 1.2-1.5 % with the mechanism confirmed**: expected outcome — close
  §2b, record the arithmetic, and re-rank to the largest remaining absolute item:
  §2d `convert_unary_cont_vec4` pairs (906 ms, 1.2 % ceiling, a producer dtype
  choice), or the untested single-pass form of the `concat_non_cont` conv-state
  concat (1804 ms, §2a's row — the *fusion* was rejected, the *single-pass store*
  was never tried).
* **N1 or N2 loses** (> 0.3 % at 16K): revert immediately, record the head-of-
  chain data point next to `GDN-CHUNK-FUSION-2026-12-14.md`, and do **not** try a
  third variant of the same fold in this section.

---

### One-line recommendation

Re-apply our reverted #34122 port and extend it with the merged-row q8_1 layout
plus a per-(stream, token) scale so the norm's 8192-wide f32 tensor is never
written and `dsv4_hc_pre` normalises on the fly — **expected +1.4 % e2e prefill
(ceiling 1.5 %)**, i.e. below the 2 % bar, so gate the whole iteration on the
30-minute T0 census and expect to close §2b rather than ship it.
