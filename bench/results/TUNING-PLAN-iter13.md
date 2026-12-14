> **OUTCOME (2026-12-14): rejected, diff deleted.** The tile is −1.4…−5.9 % at
> `-ub 512`, −9.0 % at `-ub 1024`; it admits 1 of 31 calls per ubatch and is 1.7×
> on that call. The attribution below (concat = 57 % of the ubatch penalty) came
> from the pre-`_fq` trace and does not reproduce. See
> `results/CONCAT-TILE-2026-12-14.md`.

# TUNING-PLAN iter13 — why prefill gets slower with a larger ubatch, and what to fix

Scope note: the trace has already narrowed this to **one mechanism** (a copy) plus
**one config cliff** (an MMQ tile). This is not a fan-out plan: Change A is the
single shippable change, Change B is an op-level experiment that cannot move the
number we ship.

Evidence base: `bench/results/DECODE-BUDGET-2026-12-14.md` (E1/E2/E4),
`BENCH_ROOT/results/runs/{ub512,ub1024}/trace-pp2048@d16384*` (same binary
`14c8f565c07f+dirty`, `-p 2048 -n 0 -d 16384 -r 1 -ctk q8_0 -ctv q8_0`, only
`-ub` differs), and the sources read: `ggml/src/ggml-cuda/{concat.cu,concat.cuh,
mmq.cuh,mmq.cu,mmq-config-rdna3-5.cuh,norm.cu}`,
`src/models/qwen4exp.cpp`.

## Target

`pp2048@d16384` is 304.7 / 294.7 t/s at `-ub 512`, **227.4** at `-ub 1024`,
241.5 at `-ub 2048` (E1). Per token 3.282 → 4.398 ms, i.e. **+34 %**. The
per-kernel trace (bucketed by ubatch) puts **+0.733 ms/token** on the table:

| kernel | ub 512 | ub 1024 | Δ ms/token | share of the regression |
|---|---:|---:|---:|---:|
| `concat_non_cont<uint32_t,0>` (GDN + PLE conv-state) | 0.093 | **0.512** | **+0.419** | **57 %** |
| `mul_mat_q<(ggml_type)23 (IQ4_XS), 16→32, false, …>` | 0.461 | 0.901 | +0.34…0.44 | 46–60 % |
| `mul_mat_q<(ggml_type)8 (Q8_0), 128, true, …>` | 0.123 | 0.092 | −0.031 | −4 % |
| `mm_ids_helper<8>` | 0.018 | 0.022 | +0.004 | +1 % |
| attention / GDN / norm / quantize / scalar | — | — | flat | — |

The prompt's rows sum to +0.732 ≈ +0.733, so the attribution is complete; using
the raw ms/ub values the IQ4_XS delta is the larger +0.440 (`922.70/1024 −
235.98/512`) and the sum slightly overshoots — I keep the pack's +0.34 and quote
the raw value where it matters.

**Ranking.** The concat is the largest *single* deficit and the only one that is
also paid on the shape we publish: at `-ub 512` it is **0.093/3.213 = 2.9 %** of
prefill (40.73 ms/ub, 3.2 %, flat across depth — `elemwise` goes 258.2 ms at
n_kv 512 to 237.4 ms at 20 K). The IQ4_XS row is *zero* at `-ub 512` (J is
unchanged) and only exists if we raise ub; and raising ub does not pay yet (below).
So: fix the copy, then measure whether larger ubatches become worth it.

### Why the copy costs 12.5× — the mechanical answer

`build_conv_state_at()` (`qwen4exp.cpp:1507-1538`, also used by the PLE conv at
`:1615`) does `ggml_concat(state, ggml_transpose(x), 0)` with `state` = `[hist,
channels, n_seqs]` and `x` = `[channels, tokens, n_seqs]`, so the destination is
`[hist+T, 8192, n_seqs]` f32 — GDN `channels = 8192`, PLE `channels = hc·n_embd =
8192` as well. Because `src1` is a **transposed view**, the op takes
`concat_non_cont` (`concat.cu:206-252`), not `concat_cont` and not the flat
kernel (`use_flat` needs `dst->ne[0] ≤ 128`, and `ne0 = hist+T` = 515/1027).

Four candidate causes, checked against the trace:

1. **Not the grid.** The CSV `Grid_Size_*` columns are *work-items* on this
   profiler (calibrated: `rms_norm_f32<512,…>` reports 2048 = 4 blocks × 512, and
   the indexer's `concat_cont` reports 131072 = 512 blocks × 256 for a
   `[256, 512]` f32 concat). `concat_non_cont` is `2097152 = 8192 × 256`, i.e.
   **grid.x = 8192 = `dst->ne[1]` = one block per channel, constant with ub**
   (same value in both traces).
2. **Not the history copy.** `src0` is 3 (GDN) or 9 (PLE) rows per channel —
   ≤ 0.3 MB of the 33.7 MB. `LDS_Block_Size = 0`, so it is not staging anything.
3. **Not the row/flat choice.** The flat kernel indexes `dst` linearly, i.e.
   `i0` (tokens) fastest — the same strided pattern. Switching would not help.
4. **The stride.** For `dim = 0` with a transposed `src1`, adjacent threads
   (`threadIdx.x` = `i0`) read floats **32,768 B apart** (`x->nb[1] = 8192·4`):
   each 32-lane load touches 32 distinct 128 B lines for 128 B of payload (32×
   amplification), and each line is shared by 32 *different blocks* (one per
   channel) whose co-residency decides whether it is an L2 hit or a refetch.
   Iterations per thread = `ceil((hist+T)/256)` = 3 → 5, which explains only
   1.67× of the 12.5×; the rest is the memory system: **useful** bandwidth falls
   8.3 GB/s → 1.3 GB/s, and the per-call cost inside one ubatch at `-ub 1024` is
   bimodal — first six calls of bin 0: 3.92, 3.32, 4.01, **17.66**, 1.85, 1.88 ms.
   That spread is the signature of a miss/TLB-latency stream, not a bandwidth
   stream, and it is why the fix must *remove the pattern* rather than model it.

The last factor (why doubling the span tips it from partly-L2-served to
fully-missed) is a hypothesis, not proven here; it does not have to be proven,
because the fix deletes the pattern. The falsifier below tests whether it was the
copy or something else.

### Why 32 columns cost 3.9× — the mechanical answer

`ggml_cuda_mmq_get_J_best()` (`mmq.cu:141-168`, **stock upstream**, identical in
`src/llama-upstream-dual`) walks J = 8…128 and keeps the first J with the fewest
tiles, so for MoE (`mmq.cu:255-262`, `ncols_opt = ceil(n_tokens·top_k/n_expert)`)
the ladder is J = 16 / 32 / 64 at ub 512 / 1024 / 2048. The IQ4_XS RDNA3.5 rows
(`mmq-config-rdna3-5.cuh:235-246`) are:

| J | nthreads | I | measured VGPR | per-call (trace) |
|---:|---:|---:|---:|---:|
| 16 | 128 | 64 | 176 | 4.6 ms |
| 32 | 128 | 64 | **248** | **15.8 ms** |
| 64 | 256 | 128 | — | (no trace) |

So J = 32 is **not a different tile** — it is the same 128-thread/I = 64 row with
twice the columns, and its instantiation needs 41 % more VGPRs. With `I` fixed,
the weight tile per block and the *number* of blocks per expert are the same at
J = 16 and J = 32 (one tile already covers 16 or 32 columns), so nothing is
amortised: per-column time should have stayed flat, and instead it rose 1.7× —
worse than two launches of J = 16 (2 × 4.6 = 9.2 ms vs 15.8 ms). Q8_0 at
J = 128 is a *different* config (256 threads, I = 128) and that is why it gains
25 %/token instead. **This also explains the non-monotonicity the brief asks
about:** ub 2048 lands on J = 64, which switches to the 256-thread/I = 128 row,
so ub 2048 > ub 1024 (241.5 vs 227.4) without anything else changing. The same
ladder, not a second bug.

## Prior art

Searched: GitHub REST search for open PRs (see below — `gh` itself is unavailable
in this read-only planner context, so the implementer must re-run the four `gh`
commands from the brief before committing the diff), the two worktrees
(`src/llama-strix` = halo-box gfx1152 retune, `src/llama-upstream-dual` = stock
base), and the base sources.

| prior art | what it is | measured | verdict |
|---|---|---|---|
| **[#28303](https://github.com/ggml-org/llama.cpp/pull/28303)** open, "HIP: shared-memory tiled transpose fast path for F32 concat on RDNA3.5" | `concat_f32_transpose` in `concat.cu`: 32×8-block, 32×33 LDS tile, guarded on `IS_RDNA3_5`, F32, `src1->ne[0] ∈ {512,1024,2048}`, `dst->ne[1] ≥ 64 ∧ % 32 == 0`, transposed `src1` strides, grid-z ≤ 65535. + 20 exactness tests (`memcmp`) incl. `[3,8192]+512/1024/2048` | **pp2048 +5.54 % / +7.79 % / +9.92 %** at ub 512/1024/2048, `tg128` +0.01 %, 272/272 CONCAT, on gfx1151 / Radeon 8060S | **Adopt.** Same ISA, same model family (Qwen3.6-A3B), same shape, upstream-mergeable, one source file |
| **[#34200](https://github.com/ggml-org/llama.cpp/pull/34200)** open, "cuda: 32x32 tile transpose kernel for dim0 concat" | same idea, CUDA/NVIDIA, `(32,8)` block, `tile[32][33]`, adds `v & 16` transposed test cases | `[3,8192]+512` 111.66 → 36.75 µs (3.04×) on an L4 | Not adopted (no AMD gate, CUDA-only), but it is the proof that *our* baseline is pathological: the same shape costs ≥1.0 ms/call here vs 0.11 ms there |
| **`halo-box/strix-llama.cpp`** (`src/llama-strix`, gfx1152 retune) | `concat_transposed_src1_dim0` + `concat_transposed_tile_y()` = 16 on RDNA3.5 / 8 otherwise; gate is `src1->ne[0] ≥ 2`, so it also covers decode widths | "qwen4exp conv-state concat at 2–16 tokens: 24.5 → 7.9 µs (gfx1151)" | Same mechanism, **broader width gate**, but only decode-size numbers and no test coverage. Used as the documented fallback: if #28303's 8-row block underperforms here, `tile_y = 16` is a 2-line A/B (their retune, for our part) |
| **[#34310](https://github.com/ggml-org/llama.cpp/pull/34310)** open, "CUDA: pipeline quantized MoE MMQ" | new MoE MMQ for Q4_K/Q5_K/**IQ4_XS**, "choose wider tiles by the mean number of tokens per expert" (i.e. the J ladder we already have) | +6.3…+8.4 % prefill, Qwen4-35B-A3B, DGX Spark | Not adoptable (NVIDIA `cp.async`), but it is the upstream effort that owns the MoE-kernel direction — our Change B is only a config row, not a competing kernel |
| base `mmq.cu` / `src/llama-upstream-dual` | `J_best` is stock upstream; the RDNA3.5 IQ4_XS table in **strix is byte-identical to ours** | — | Nothing to port on the MMQ side; Change B is a new row, gated on its own op-level measurement |

Why not the local alternatives (all measured or code-read, not opinions):

- **Fold the conv prologue so the concat disappears** (§2a, `results/GDN-CHUNK-FUSION-2026-12-14.md`): already tried, **−1.6 % at 16K** — the fused conv had no LDS
  staging and re-read `x` from global once per tap (4× bytes) on the prep
  kernel's critical path. Change A does not touch the graph, adds no work to the
  head of the layer chain, and stages through LDS *inside the copy*.
- **Read the state with an offset in the conv kernel** (no copy at all): still
  the correct end state, but it changes `ssm_conv`'s interface, the cache store
  and the chunk-boundary contract. Not justified while a 30-line op-level fix is
  on the table, and it inherits the §2a failure mode.
- **Hoist the transposed read into the producer** (write `x` transposed): the
  producer's output is consumed by the conv and by `q/k` views with token stride
  12288; transposing it would move the cost to every other consumer.

## Change

**A. Port #28303 (the shippable change).**
Files: `ggml/src/ggml-cuda/concat.cu` (+~100 lines: kernel + `concat_try_f32_transpose`
guard + one call at the top of `ggml_cuda_op_concat`), `tests/test-backend-ops.cpp`
(+ the `v & 16` transposed cases with `memcmp` exactness and the four perf
entries). Mechanism: 32×32 tile staged through `__shared__ float tile[32][33]`;
reads coalesced along channels, writes coalesced along tokens, the history rows
(`src0`) copied by the `blockIdx.y == 0` blocks as today. Pure copy — **no
arithmetic change, no order change, byte-identical output**.

Two deviations from the PR as posted, both required by this repo:

1. **Env gate** (`GGML_CUDA_CONCAT_TILE=0|1`, static, default 1 when shipped) so
   the tester can run a same-binary A/B, the same pattern as
   `GGML_CUDA_FA_TILE_DECODE` / `GGML_CUDA_FUSE_GDN_CHUNK`.
2. **Test coverage for our shapes:** add `state_width = 9` (the PLE `hist =
   (kern−1)·dil`) alongside the PR's `{1,3,4}`, and `channels = 8192` with
   `ne[2] = 2` (multi-sequence), so the guard's `dst->ne[1] % 32 == 0` and the
   z-dimension path are covered on exactly what Qwen4 runs.

Do **not** widen the width gate in this iteration. Real chat ubatches are not
512/1024/2048; the PR's narrow gate is a known limitation and strix's `ne[0] ≥ 2`
is the follow-up, but a widened gate changes which shapes are unproven, so it
needs its own numbers.

**B. IQ4_XS J = 32 config row (op-level, not in the accept decision).**
File: `ggml/src/ggml-cuda/mmq-config-rdna3-5.cuh`, 2 CASE lines for both
`fallback` values: `CASE(GGML_TYPE_IQ4_XS, 256, 2, 128, 32, LAYOUT_Q8_0,
MMQ_ITER_K, false, {true,false})` — i.e. give J = 32 the J = 64-style tile
instead of the 128-thread/I = 64 one. A config-table change only; no new kernel
(the brief's preference). Second op-level arm if that row loses: cap J at 16 for
IQ4_XS when `ncols ≤ 32` (the trace says 2 × J = 16 beats the J = 32
instantiation by 1.7×). Ship whichever wins at the op level, or neither.
Neither can move the shipped `-ub 512` number (J = 16 is untouched), so B is
measured for the record and to answer "would a larger ubatch ever pay".

## Expected gain

From the profile, `pp2048@16K`, per token, in the trace's own basis
(`-ub 512` = 3.213, `-ub 1024` = 3.946), where a tile copy should cost the
DRAM-round-trip of the same bytes: 16.9 MB/ub at ub 512, 33.7 MB at ub 1024,
i.e. ~0.02 ms/token and ~0.04 — an 80 % recovery at ub 512 and 92 % at ub 1024.

| arm | sum | result |
|---|---|---|
| A, `-ub 512` | 3.213 − (0.093 − 0.019) | 3.139 → **+2.3 %** → ~312 t/s |
| A, `-ub 1024` | 3.946 − (0.512 − 0.041) | 3.475 → **+13.6 %** → ~258 t/s |
| A+B, `-ub 1024` | 3.946 − 0.471 − 0.34 | **3.135 → +25.9 %** → ~286 t/s |
| A+B vs A, `-ub 512` | 3.139 vs 3.139 | **no change** (J = 16 already) |

The answer to the question as posed — *if ub 1024's concat stayed at 0.093 ms/token
and the IQ4_XS tile matched its 16-column per-row rate*:
`3.946 − 0.419 − 0.340 = 3.187 ms/token`, a 1.238× improvement on the same basis;
anchored to the measured e2e row that is **227.4 → ~282 t/s (+24 %)**, and ub 512
becomes **304.7 → ~312 t/s (+2.4 %)**. ub 1024 stays ~10 % behind ub 512, so the
honest statement is "the ub penalty shrinks from 34 % to ~10 %", not "larger
ubatches now win".

At 64K the same absolute saving is a smaller share (per-token 3.76 instead of
3.28): **+1.4…1.8 %**, which is why the accept is written on 16K.

## Test matrix

`bench/run.py` only, `-r 5`, `gpu-first`, q8_0 KV on both sides, one GPU owner.

```bash
BIN=.../build/bin                      # one binary, both arms via the env gate
# e2e, same-binary A/B, interleaved, order-reversed (the GDN-CHUNK precedent)
bench/run.py b abs iter13-a512off  $BIN/llama-bench 16384 --pp 2048 --ub 512  --reps 5 --env GGML_CUDA_CONCAT_TILE=0
bench/run.py b abs iter13-a512on   $BIN/llama-bench 16384 --pp 2048 --ub 512  --reps 5 --env GGML_CUDA_CONCAT_TILE=1
bench/run.py b abs iter13-a64off   $BIN/llama-bench 65536 --pp 2048 --ub 512  --reps 5 --env GGML_CUDA_CONCAT_TILE=0
bench/run.py b abs iter13-a64on    $BIN/llama-bench 65536 --pp 2048 --ub 512  --reps 5 --env GGML_CUDA_CONCAT_TILE=1
bench/run.py b abs iter13-b1024off $BIN/llama-bench 16384 --pp 2048 --ub 1024 --reps 5 --env GGML_CUDA_CONCAT_TILE=0
bench/run.py b abs iter13-b1024on  $BIN/llama-bench 16384 --pp 2048 --ub 1024 --reps 5 --env GGML_CUDA_CONCAT_TILE=1
bench/run.py b abs iter13-b2048off $BIN/llama-bench 16384 --pp 2048 --ub 2048 --reps 5 --env GGML_CUDA_CONCAT_TILE=0
bench/run.py b abs iter13-b2048on  $BIN/llama-bench 16384 --pp 2048 --ub 2048 --reps 5 --env GGML_CUDA_CONCAT_TILE=1
# order-reversed repeats of the two headline pairs: +2.3 % at ub 512 is inside the
# documented drift (E1's two ub-512 controls differed 3.3 %), so a single order is
# not decidable. Same binary, same flags, opposite order.
bench/run.py b abs iter13-a512on-r  $BIN/llama-bench 16384 --pp 2048 --ub 512  --reps 5 --env GGML_CUDA_CONCAT_TILE=1
bench/run.py b abs iter13-a512off-r $BIN/llama-bench 16384 --pp 2048 --ub 512  --reps 5 --env GGML_CUDA_CONCAT_TILE=0
bench/run.py b abs iter13-a64on-r   $BIN/llama-bench 65536 --pp 2048 --ub 512  --reps 5 --env GGML_CUDA_CONCAT_TILE=1
bench/run.py b abs iter13-a64off-r  $BIN/llama-bench 65536 --pp 2048 --ub 512  --reps 5 --env GGML_CUDA_CONCAT_TILE=0
# per-kernel trace at both ubatches, gate off then on (kernel must move, not the total)
bench/run.py p iter13-t512off  $BIN/llama-bench 16384 --pp 2048 --ub 512  --env GGML_CUDA_CONCAT_TILE=0
bench/run.py p iter13-t512on   $BIN/llama-bench 16384 --pp 2048 --ub 512  --env GGML_CUDA_CONCAT_TILE=1
bench/run.py p iter13-t1024off $BIN/llama-bench 16384 --pp 2048 --ub 1024 --env GGML_CUDA_CONCAT_TILE=0
bench/run.py p iter13-t1024on  $BIN/llama-bench 16384 --pp 2048 --ub 1024 --env GGML_CUDA_CONCAT_TILE=1
# decode guard (the guard is width-gated, so this must be a no-op)
bench/run.py b abs iter13-tg-off $BIN/llama-bench 16384 --tg 128 --env GGML_CUDA_CONCAT_TILE=0
bench/run.py b abs iter13-tg-on  $BIN/llama-bench 16384 --tg 128 --env GGML_CUDA_CONCAT_TILE=1
# correctness: the op itself (both gate states), then KLD at the floor
bench/run.py op iter13-cat1 $BIN/test-backend-ops CONCAT --test --env GGML_CUDA_CONCAT_TILE=1   # tile launches
bench/run.py op iter13-cat0 $BIN/test-backend-ops CONCAT --test --env GGML_CUDA_CONCAT_TILE=0   # old path
bench/run.py k iter13-kld-std  $BIN/llama-perplexity $BIN/llama-perplexity --ctx 512 --chunks 4 --env-base GGML_CUDA_CONCAT_TILE=0
bench/tools/kld_gate.py --base $BIN/llama-perplexity --test $BIN/llama-perplexity \
    --tag iter13-kld-512 --ctx 512 --chunks 1 --ub-base 512 --ub-test 512 \
    --ctk-base q8_0 --ctk-test q8_0 \
    --env-base GGML_CUDA_CONCAT_TILE=0 --env-test GGML_CUDA_CONCAT_TILE=1
# THE HISTORY ARM. `--ctx 512 --chunks 1` is single-shot, so `src0` is the all-zero
# initial state and a wrong `i % ne00` / channel mapping in the history copy
# (concat.cu:362-367) is invisible. `--ctx 2048 --chunks 1 --ub 512` is one chunk
# fed as 4 ubatches, so chunks 2-4 carry a *nonzero* history across the concat.
bench/tools/kld_gate.py --base $BIN/llama-perplexity --test $BIN/llama-perplexity \
    --tag iter13-kld-hist --ctx 2048 --chunks 1 --ub-base 512 --ub-test 512 \
    --ctk-base q8_0 --ctk-test q8_0 \
    --env-base GGML_CUDA_CONCAT_TILE=0 --env-test GGML_CUDA_CONCAT_TILE=1
# chunked-vs-single-shot equality: the concat exists to make a chunked prefill
# equal a single-shot one. 4x512 ubatches against one 2048 ubatch, same build.
bench/run.py ppl iter13-ppl-chunked  $BIN/llama-perplexity --ctx 2048 --chunks 1 --ub 512  --env GGML_CUDA_CONCAT_TILE=1
bench/run.py ppl iter13-ppl-single   $BIN/llama-perplexity --ctx 2048 --chunks 1 --ub 2048 --env GGML_CUDA_CONCAT_TILE=1
```

**Which KLD shape exercises the path (this is the trap here).** The new kernel
fires only when `src1->ne[0] ∈ {512,1024,2048}`. The standard gate
`-c 512 --chunks 4` packs **four sequences of 128 tokens**, so `ne[0] = 128` and
**the new kernel never launches** — it measures the floor for both arms and
proves nothing. The exercising shapes are `--chunks 1 --ub 512` (one sequence,
512 tokens, `ne[0] = 512`) and `--ctx 2048 --chunks 1 --ub 2048`. The decisive
numerical check is `test-backend-ops -o CONCAT --test` with the `v & 16` cases,
which `memcmp`s; a copy that is byte-exact there cannot change the graph. The
standard `-c 512 --chunks 4` run is kept only as a "nothing else moved" control.
Same KV quant on both sides (q8_0/q8_0) per `AGENTS.md`.

**The history arm is separate and it is the one the reviewer insisted on.**
`--ctx 512 --chunks 1` is *single-shot*, so `src0` (the conv history) is the
all-zero initial state: a wrong `i % ne00` or channel mapping in the history copy
(`concat.cu:362-367`) copies 0 into 0 and the KLD reads the floor for the wrong
reason. Only `--ctx 2048 --chunks 1 --ub 512` (one chunk, four ubatches) carries
a **nonzero** history across the concat, and the chunked-vs-single-shot PPL
equality is the property the op exists to preserve. Both are in the matrix above.


**Arm B (separate diff, after A's verdict):**

```bash
bench/run.py op iter13-mm-id16 $BIN/test-backend-ops MUL_MAT_ID --case "<m=2048,k=2048,ncols=16>"
# ncols 16 / 32 / 64 on the same binary, J=32 row on vs off (env gate), plus the
# VGPR_Count column from one trace of each to confirm 248 → the 256-thread row.
```

Target for B: ≥1.8× at `ncols = 32` (from 0.90 to ≤0.50 ms/token-equivalent) with
no loss at `ncols = 16`. Below 1.5× do not carry it.

## Accept criteria

- **A: ≥2 % paired e2e at `pp2048@16K`, `-ub 512`, same binary, with no loss at
  64K** (expected +2.3 % / +1.4…1.8 %); and a *larger* gain at `-ub 1024`
  (expected +13 %) with `-ub 2048` no worse than `-ub 1024` after the fix.
  **Both orders** (`off,on` then `on,off`): the sign must be stable, because a
  single order cannot separate +2.3 % from the 3.3 % drift already measured
  between two identical ub-512 controls (E1).
- **The kernel moved, not the total**: `concat_non_cont` (or its replacement) per
  ub ≤ 8 ms at ub 512 (from 40.73) and ≤ 60 ms at ub 1024 (from 510.89) in the
  paired traces.
- **KLD at the control floor**: mean ≈ 0, max ≈ 4.3e-5, top-p 100 % on both
  exercising shapes **including the history arm** (`--ctx 2048 --chunks 1
  --ub 512`); chunked-vs-single-shot PPL equal (`--ub 512` vs `--ub 2048` at
  `--ctx 2048 --chunks 1`); `test-backend-ops test -o CONCAT` passes in **both**
  gate states, including `state_width = 9`, `channels = 8192`, `ne[2] = 2` and a
  `ne[3] = 2` case (the `i3 = blockIdx.z / ne2` path).
- Decode (`tg128@16K`) unchanged within paired sd.
- Arm B: op-level only, ≥1.8× at `ncols = 32`, no loss at `ncols = 16`. It does
  **not** gate A.

## Risks

1. **§2a failure mode (added work on a head-of-chain kernel).** The concat is the
   first op of every GDN/PLE conv chain, so anything that makes it slower is paid
   by the whole layer. #28303's tile is *not* the §2a mistake (no extra global
   reads, LDS-staged, and the guard is width-gated so small shapes keep the old
   path), but the same shape of risk exists: at the smallest width the tile
   stages 32 tokens to move 512, so the guard's narrow width set is doing real
   work. Mitigation: never widen the gate in this iteration; keep the decode
   arm in the matrix as the regression detector.
2. **Chunked-prefill boundary correctness.** The concat exists precisely so a
   chunked prefill equals a single-shot one (`hist` = the previous ubatch's tail).
   A byte-identical copy preserves that by construction — but only if the new
   kernel writes the *same* addresses, including the `src0` history rows and the
   `dst->ne[2]` (sequence) axis. Proof required: `memcmp`-exact CONCAT cases with
   `state_width ∈ {1,3,4,9}`, `ne[2] ∈ {1,2}`, plus a chunked-vs-single-shot PPL
   equality at 512 tokens (the `chunk-vs-seq` shape) and the `--chunks 1 --ub
   512` KLD above. If any of those differ, the guard is wrong.
3. **ub 2048 was already faster than ub 1024 (241.5 vs 227.4).** The plan
   explains it with the J ladder (J = 64 → 256-thread/I = 128 row). Consequence
   for the test: after A, the expected order is ub 512 ≥ ub 1024 ≈ ub 2048 with
   the 1024 penalty gone. **If ub 2048 instead stays between them, the J-ladder
   explanation is wrong** and B's premise (a config change at J = 32 is the only
   thing between ub 1024 and the J = 64 row) must be re-derived before it is run.
4. **Trace attribution drift.** Per-call times drift 1.8× between runs and the
   CSV's `Grid_Size_X` is work-items, not blocks; both arms must be traced in the
   same session, bucketed by ubatch, and the *count* of concat calls per ubatch
   recorded (it was not established here — the spacing implies ~20 per ubatch,
   while the graph has up to 70 conv concats, so the tester must print the count
   before any per-call claim is published).
5. **Paired-noise floor.** 16K `pp2048` at `-r 5` has ±0.6 % sd, but E1's two
   `-ub 512` controls differed by 3.3 %. A 2.3 % win is at the edge: run the A/B
   in both orders and require a stable sign (the GDN-CHUNK precedent: off→on
   −2.44 %, on→off −0.72 %, combined −1.6 %).
6. **Arm B is a shape hack if done carelessly.** Adding a config row keyed on
   `(IQ4_XS, J = 32)` is device-generic and rebase-safe; capping J for one model's
   token distribution would not be. Keep it a table row or drop it.

**Single falsifier.** If, in the paired trace at `-ub 512` and `-ub 1024`, the
new tile kernel is less than **3× faster than `concat_non_cont` on the same
ubatch** (i.e. ≥ 0.6 ms/ub still spent at ub 512, ≥ 100 ms at ub 1024), then the
copy was not the cost — the 12.5× is cache interference from the surrounding
working set — and the 0.42 ms/token is not recoverable by copying better. Stop
and re-rank; do not try a second copy variant.

## Next if it fails

Re-rank, in this order, with numbers already in hand:

1. **The other 46 % (IQ4_XS J = 32)** becomes the target even though it cannot
   help `-ub 512`: run Change B's op-level arms; if neither row wins, the honest
   conclusion is that the MoE small-tile regime needs a kernel (that is #34310's
   territory, NVIDIA-only today), and it leaves the prefill lever list.
2. **Eliminate the concat instead of copying it** (the conv kernel reads
   state + x with an offset), now with the §2a lesson applied: LDS-stage `x`
   once per channel, do not multiply the global reads by the tap count. This is
   the only route if the falsifier fires, because it removes the op rather than
   optimising it.
3. **`§2b` norm + scalar folding** (`CHECKLIST.md` §2, 3.3 % trace share) — the
   next prefill candidate that does not depend on either finding.

## Reviewer findings (2026-12-14, verdict: accept)

Applied to this plan: the history arm (§Test matrix), the reversed-order pairs,
the gate-off op arm, an `--env-base` on the standard KLD control, and the accept
criteria above (both orders, history KLD, `ne[3] = 2` coverage).

Applied to the code: a `ne[3] = 2` transposed CONCAT case (the reviewer's finding
3: `i3 = blockIdx.z / ne2` was unexercised) and a blank-line nit.

**Recorded, deliberately not fixed** — the kernel and guard stay verbatim to the
PR so the upstream port stays a copy:

- device query (`ggml_cuda_get_device()`) precedes the shape rejects at
  `concat.cu:403`; ~70 concats per ubatch, so the API call is noise;
- `tile_dim`/`block_rows` are declared twice (kernel `:341-342`, launch `:396,418`)
  with no linkage — a divergence would be a silent wrong result, so it is a
  should-fix **upstream**, not here;
- the comment at `:385` says "unset or any other value enables it", but
  `GGML_CUDA_CONCAT_TILE=false` parses to 0 and disables it (inherited verbatim
  from `gated-delta-net-chunk.cu:547`);
- a CUDA-specific wording in a backend-generic test file.

On commit, the manifest row must be `pr:28303` **plus** two fork-only deviations
(the `GGML_CUDA_CONCAT_TILE` env gate and the test additions), and the env gate
has to be dropped or made compile-time in anything that goes upstream — #28303 is
open on the same file and we do not open a competing PR.
