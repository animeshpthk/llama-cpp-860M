> **OUTCOME (2026-12-14): accepted and shipped as series entry 8 (numbered patch 9 at the time).** +1.9–2.5 % at 8K,
> +1.1–1.4 % at 16K, +1.2–1.4 % at 64K (36 arms, 3 reversed rounds, 2 pairings);
> bit-exact (`ppl --ub 1` identical); the conversion is gone (2560 -> 0). Memory
> saving not demonstrated (below the sampler's noise). The 128K +6.4 % in r1 did
> not reproduce (+0.34 % in r2, opposite order). Verdict:
> `results/FA-SPARSE-QUANT-KV-2026-12-14.md`; evidence:
> `results/TUNING-EVIDENCE-iter14.md`.

# TUNING-PLAN iter14 — the decode stack: read q8_0 K/V in the sparse tile, and the last launch threshold

Status: plan only. No code, no build, no GPU. Base = the shipped 8-patch series
(`fb7c8e979`, upstream `467be7e230`, `src/llama-fork-dual`). Targets decode on
Qwen4-35B-A3B IQ4_XS, gfx1152, q8_0 KV.

**Scope: narrowed, no fan-out.** Two of `CHECKLIST.md` §1's four candidates survive
prior-art and arithmetic screening (A1, A2); two are killed with numbers below
(A3, A4). Only A1 is a new mechanism; A2 is a one-line threshold. The plan is one
binary, two gates, four leave-one-out arms.

## Target

**A 16K decode token is 44.9 ms** (`tg128@d16384` = 22.28 t/s, `BENCHMARKS.md`,
8-patch build, `-r 5`) against a byte floor of **33–39 ms** (≈3.4 GB/token at the
measured 88–100 GB/s of 102). That is 6–11 ms of headroom, i.e. 14–24 %, and it
is the largest deficit in the project: prefill holds at 296 t/s with "no remaining
≥2 % item in the trace" (`CHECKLIST.md` §2), while decode still has an unexplained
5–11 ms.

Two of §1's candidates are **already implemented upstream and already in our
base** — native q8_0/q4_0 in the tile loader (merged #31234, 2026-12-14) and
rope/norm fusion (#26767/#29393/#34163). The first does not fire for us for a
reason that is **ours**: the sparse selector is checked first, and the sparse
tile loader is still f16-only. That is what this iteration is about.

### Step 0 — re-profile on the shipped binary (mandatory, tester, before any code)

iter13 died because its attribution came from a pre-`_fq` trace. Decode has not
been traced since `_fq` shipped (kernels/token 2204 → 1912,
`quantize_q8_1` 57 946 → 20 595, matvec mean 75.9 → 68.2 µs/call), and the one
number this plan's ranking rests on is attributed **two different ways in our own
documents**:

| document | owner of `k_get_rows` 20 calls + `dequantize_block_q8_0_f16` 20 calls (1.93 ms/token) |
|---|---|
| the iter12 record (`HISTORY.md`) | the q8_0→f16 **K/V** conversion |
| `DECODE-BUDGET-2026-12-14.md` §engram | the **PLE engram** gather |
| `CHECKLIST.md` §1 | the **K/V** conversion (1.07 ms) |

Both cannot be right, and the e2e depth curve already contradicts the
whole-cache-conversion reading: 8K→16K is only **+0.42 ms/token** (44.46 → 44.88)
while a whole-cache conversion would grow by ~1.2 ms there and a selected-row
conversion would not grow at all. The plan therefore does not inherit either
attribution.

**Step 0 deliverable** (two traces, both ≤ 16K, same binary, back-to-back, no
build running):

```bash
SHIP=$BENCH_SRC/llama-fork-dual/build/bin/llama-bench   # the 8-patch build, fb7c8e979
bench/run.py p iter14-dec8k  "$SHIP"  8192 --pp 0 --tg 128 --dev ROCm0
bench/run.py p iter14-dec16k "$SHIP" 16384 --pp 0 --tg 128 --dev ROCm0
```

`trace_bins.py` cuts Qwen4 bins correctly (the indexer calls are present), so
each `--tg 128` run yields ~128 single-token bins. Report, for **both** depths, a
table with one row per kernel name: `calls/token`, `µs/call`, `ms/token`, and
`share of the 44.9 ms`, plus the TOTAL rows and kernels/token. Then add a fourth
column computed by the planner, not the tester: `ms/token(16K) / ms/token(8K)`
per kernel.

The table is the ranking. It must settle four questions with numbers:

| # | question | what answers it |
|---|---|---|
| Q1 | Is the KV preparation pair K/V or the PLE? | depth ratio: K/V rows scale with the *listed* rows (flat) and the PLE with nothing (~1.0); a whole-cache conversion scales 2× from 8K to 16K. Together with the row count (20 = 10 attention layers × K,V) and the byte check: 20 calls × 96.6 µs for a whole 16K cache would imply 240 GB/s, i.e. impossible — so the whole-cache reading is only admissible if the measured µs/call is ≤ 1/3 of the iter10 value |
| Q2 | Does anything else scale with depth at all? | the ratio column; `indexer`/`lightning_indexer`, mask compaction (`flash_attn_mask_to_sparse_indices`) and `flash_attn_tile` are the candidates |
| Q3 | What is the residual non-matvec kernel total and the launch count after `_fq`? | SUM of every row except `mul_mat_vec*`; kernels/token must read ≈1912, and the gap is `wall − Σ kernel` |
| Q4 | Which lines are the top-6 by **launch count**? | the gap is ~4.2 ms over ~1912 launches (2.2 µs each, calibrated by iter12's exact closure); kernel-count reduction is the only remaining lever on it |

**The gate each candidate must beat**, fixed before the numbers arrive:

- A1 must show the KV preparation pair (whatever its owner) at **≥ 0.9 ms/token
  at 16K** to be built. Below that its ceiling is < 2 %.
- A2 must show the Q8_0 `ne10 = 4096` group at **≥ 40 launches/token** (the
  iter12 census says 40). At 40 it is a ≤1 % claim and is measured, not assumed.
- A3 must show `cpy*` + `k_bin_bcast*` + rope/`set_rows` at **≥ 1.0 ms/token at
  16K** (which they do not today, see below) to be built.
- A4 is already dead (see below).

## Step 0 result (2026-12-14) — the gate passes, the target splits, and the "4.2 ms gap" dies

Shipped binary `fb7c8e979`, clean, `tg128` at 8192 and 16384, 128 token-bins each,
no profiler on the e2e arms (`results/TUNING-EVIDENCE-iter14-step0.md`).

| | 8K | 16K | ratio |
|---|---:|---:|---:|
| traced kernel sum | 44.409 | 44.931 ms/token | +0.522 |
| kernels/token | 2205 | 2204 | — |
| published `tg128` | 44.46 | 44.88 ms | — |

**The preparation pair is two different consumers, and only one of them scales.**

| kernel | calls/token | 8K | 16K | ratio | owner (from the trace's own neighbourhood) |
|---|---:|---:|---:|---:|---|
| `k_get_rows<32, …dequantize_q8_0>` | 20 | 0.557 | **1.067** | **1.92** | `rms_norm_mul_rope → k_get_rows → fill → lightning_indexer`: the **indexer's K** |
| `dequantize_block_q8_0_f16<true,true>` | 20 | 1.006 | 1.077 | 1.07 | immediately before `flash_attn_tile`: the **sparse tile's listed rows** |
| `lightning_indexer_kernel_vec` | 10 | 0.195 | 0.351 | 1.80 | the indexer itself |
| `flash_attn_mask_to_sparse_indices` | 10 | 0.042 | 0.044 | — | index compaction |
| `flash_attn_tile` | 10 | 0.701 | 0.702 | 1.00 | the sparse attention |

So the 8K→16K delta of +0.522 ms is **the indexer preparation chain**: `k_get_rows`
alone is +0.511. Every weight-bound matvec is flat (ratio 1.00), which is what a
streaming kernel should look like.

**Consequences for this plan.**

1. **A1 passes its gate but its ceiling halves.** The sparse-tile conversion is
   **1.077 ms/token, flat** → A1 is worth **≈2.4 % at 16K and 2.2 % at 64K**, not
   the 4.3 % the plan's arithmetic gave. Still above the 2 % bar, but only just.
2. **A new, better sibling appears: A1b.** The indexer's own K preparation is
   1.067 ms/token at 16K and **scales with depth** (0.557 at 8K), i.e. ~4.3 ms at
   64K ≈ **8.7 %**. Same mechanism family (read the quantized block where the
   consumer is), different consumer, and the one with the depth profile.
3. **A1b is probably not kernel work.** `lightning-indexer.cu:579-587` already
   instantiates `GGML_TYPE_Q8_0` (plus Q4_0/Q4_1/Q5_0/Q5_1/F8_E4M3/BF16/F32) for
   the vector kernel, so the q8_0→f32 pass is issued *upstream in the graph*.
   The implementer must locate the `get_rows`/cast site and report it before
   changing anything; if it is a graph-level type propagation the fix is small.

**Correction to this plan's own "next if it fails" item 4a, and to
`DECODE-BUDGET`: the ~4.2 ms dispatch gap does not exist.** With tracing on, the
wall reads 50.77 / 51.34 ms/token while the kernels sum to 44.83 / 45.33 — a
11.7 % "gap" that is **profiler serialisation** (~2.7 µs per dispatch over 2204
kernels). Two independent checks agree: the traced kernel sum already equals the
*real* wall (44.93 vs 44.88), and HIP graphs on/off was 1 % (20.51 vs 20.31 t/s).
So the real per-dispatch cost is ≈1 %, not 9 %, and **fusion is not a lever** —
which also means decode's remaining time is kernel time, and the only way down is
fewer bytes or fewer kernels *in the same proportion*.

## Premise correction (2026-12-14, from the implementation)

**"#31234 is already in our base" is wrong.** `fork-dual`'s merge-base with
`upstream/master` is `d6affb538` (2026-12-13); `fe1563f36` ("CUDA: use q4_0 and
q8_0 K/V in the tile kernel", 2026-12-14) is **not an ancestor of `fb7c8e979`**.
The base has no `ggml_cuda_fattn_kv_dtype`, no `can_use_quant`/`shall_use_quant`
and no quantized tile instances. So A1 is **not** "wire the sparse branch into an
existing loader" — it also ports the minimal subset of `fe1563f36` (block-reading
loader, the dtype case, the head-size-32 instance set) and then adds the sparse
branch upstream does not have.

Consequences:

- The diff is 5 files (+248/−31) plus 8 generated `fattn-tile-instance-q8_0-q8_0-*.cu`
  TUs, not the ~100 lines the plan projected. Rebase burden (R7) is therefore
  real: this sits on top of `fe1563f36`'s territory as well as #32741's.
- **A confound to check in review**: if the new `can_use_quant` can select the
  tile for *dense* attention layers (where the base currently uses the vec
  kernel, which already reads q8_0), then the A/B measures two changes at once.
  The arm must only alter the sparse path.
- A1's expected gain is unchanged (the sparse conversion is still 1.077 ms/token,
  flat), but the port is bigger than planned and the estimate is now for a
  larger change.

Also from this session (A1b, for the next iteration — **not** part of A1): the 20
`k_get_rows<32,…dequantize_q8_0>` calls are **two gathers per attention layer on
the q8_0 indexer K cache**, issued by the QSA k-pool helpers
(`llama-memory-hybrid-idx.cpp:587-610`, `qwen4exp.cpp:925-961`), and only the
pooled half scales with depth (`n_pool = ceil(n_kv/kpool)`). A1b is **not** a type
propagation: `ggml_get_rows` is F32-only by construction
(`ggml.c:4084-4088`, "TODO: implement non F32 return"), so removing it needs a
type-preserving block-copy gather (34 B/row instead of 34 B read + 512 B write,
a 15× write amplification) or a row-index list in `lightning_indexer` — core
`ggml` work with its own CPU reference, not a fork patch.

## Prior art

Checked at planning time, 2026-12-14. **Three of the four mechanisms are merged
upstream, and two of them are already in our base.** The plan adopts them and
says where the remaining gap is.

| # | source | mechanism | measured | verdict for us |
|---|---|---|---|---|
| 1 | **PR #31234, MERGED 2026-12-14** (clarkbox) — "CUDA: use q4_0 and q8_0 K/V in the tile kernel", https://github.com/ggml-org/llama.cpp/pull/31234 | the tile kernel reads q4_0/q8_0 K and V **as stored**, dequantizing the blocks while the tile is loaded; `GGML_CUDA_FA_QUANTS` (default list already has `q4_0-q4_0` and `q8_0-q8_0`); RDNA3/4 select it ahead of vec/WMMA at ≤64 Q columns per KV head. **"Sparse attention stays FP16 only."** | R9700 gfx1201: Qwen3.6-35B-A3B (**head 256, GQA 8** — our shape) q8_0 `tg128@d65536` 71.49 → 82.10 (1.15×); `FLASH_ATTN_EXT` perf case "256, GQA 12, kv 16384, nb 1" q8_0 176.7 → 83.7 µs (0.47×). RDNA3/3.5 uses the same selection but **was not measured by the author** | **ALREADY IN OUR BASE** — `ggml_cuda_flash_attn_ext_tile_shall_use_quant` / `can_use_quant` are in master and `GGML_CUDA_CC_IS_RDNA3` **includes** gfx1150–1170, so it is compiled and selected for us… except that on HIP `can_use_quant` returns `!shall_use_sparse(...)`, and patch 7 sends our decode to the sparse tile. The tile half of §1's candidate 2 is therefore **not a port, it is a dispatch question** |
| 2 | **PR #33682, MERGED 2026-12-07** (milescoviello / ServeurpersoCom) — "CUDA: sparse flash attention decode for a q8_0 K/V cache", https://github.com/ggml-org/llama.cpp/pull/33682 | index lists are computed **before** the f16 conversion and only the listed rows are converted, via the `kv_rows` row converter (`ggml_get_to_fp16_rows_cuda`) — no backend kernel change, `fattn-common.cuh` only. Measured **on Qwen4-35B-A3B IQ4_XS**, q8_0 KV | RTX 5090 Laptop `tg128`: d16384 124.82 → **142.41** (+14 %), d65536 92.26 → 135.64 (+47 %), d131072 67.91 → 121.93 (+80 %); f16 flat. Also: q4_0 has no row converter and stays on vec | **ALREADY IN OUR BASE** (merged Dec 7 < base Dec 14). It only re-routes the MMA sparse path; our sparse path is `#32741`'s **tile**, whose loader is still `const half2 *`. This is the mechanism A1 generalises: **convert nothing; read the quantized blocks where the indices point** |
| 3 | **`halo-box/strix-llama.cpp`**, `src/llama-strix` @ `02958fb`: `mmvq.cu` `mul_mat_vec_q_fq`, `mul_mat_vec_q_kq_wide`, `mmvq_kq_group_rms_norm_ok` | `_fq` (shipped as our patch 8) and a norm prologue inside the grouped matvec | `_fq` premise: ~2 µs launch gap on gfx1151; `MMVQ_KQW_MAX_NCOLS 2048`, with K = 2560: 61.5 vs 62.1 t/s and K = 5120: 12.0 vs 12.2 (i.e. **long K loses**) | `_fq` adopted (patch 8). The **norm prologue** is candidate A3/strix-only: see the kill below. The K≈2560 loss is the direct risk on A2 |
| 4 | **Merged rope/norm fusions** — #26767 `rms_norm + mul + rope (+view + set_rows)`, #29393 `RMS_NORM + SCALE`, #34163 "do not fuse rms_norm_mul_rope when the norm or mul is reused" (merged 2026-12-09) | graph rules in `fusion.cu` | — | **Already in the base.** §1's "rope into consumers" is done upstream; what is left is `cpy`/`k_bin_bcast` |
| 5 | **PR #34122** (producer-side q8_1) + our `Q8-PROD-QUANT-2026-12-14.md` | fold the activation quantize into the producer | +2.7…+6.1 % on gemma4/groot; **0.0 % on Qwen4 — the emitter never launches** (no eligible `RMS_NORM→MUL→matmul` edge: hyper-connection/PLE norms merge `n_embd×hc` into one row, GDN gated norm has a sigmoid between) | **The measurement that kills A4.** The norm-fusion family needs the same adjacency strix's prologue needs |
| 6 | **PR #30792** (open, Woody-Hu) + #31802 (open, diabluz) + #33978 (Metal, merged: "skip the FA F16 KV scratch on the sparse path") | q8_0 K/V in the tile kernel; fused q8_0/q4_0 dequant in the MMA kernels; no-scratch sparse | gfx1151 (LZQ-2020, independent): Qwen-arch q8_0 `tg128@16384` 46.1 → 52.6 (+14.1 %), `@63241` 31.5 → 46.6 (+48.2 %) — but the **baseline there is the vec kernel**, not a sparse tile | **Not an arm of its own**; it is the same code as row 1 and its gains are over the path our patch 7 already replaced. Cite, do not port |
| 7 | merged history (`git log upstream/master --grep`) | `_fq`-adjacent: #29184 shared-expert MMVQ, #32065/#31533 few-row MMQ, #32224 few-row MMQ WMMA, #32308 MMVQ `ne11` gate RDNA3_5, #34209 Q4_K/Q5_K MMVQ↔MMQ crossover | — | already accounted for; nothing left to port on the matvec side |

**Verdict.** A1 adopts #31234's loader idea **inside the sparse tile** (the one
combination nobody has built: #31234 says "sparse stays FP16 only", #33682 kept
the f16 scratch for the MMA path, #33978 removed the scratch on Metal). A2 is
strix's threshold, re-derived from our census. A3/A4 are killed with our own
measurements.

### Corrections this plan makes to `CHECKLIST.md` §1

- **Item 2 is mis-stated as a port.** `fattn-tile.cu` is **not** f16/f16-only in
  our base: `ggml_cuda_flash_attn_ext_tile_switch_head_size<Q8_0,Q8_0>` and
  `<Q4_0,Q4_0>` exist (head sizes that are multiples of 32, 256 included) and the
  RDNA3/RDNA4 selection is in master. The item that is real is the **sparse**
  loader, which is `const half2 *` and therefore forces the f16 pass. That is why
  the item "improves with depth" in the checklist's framing and not in reality:
  the f16 pass touches the *listed* rows (#33682), so its cost is depth-flat.
- **Item 1's "+2–3 %" does not follow from the census.** 40 launches ×
  (2.2 µs gap + 1.59 µs kernel) = 0.15 ms = 0.34 %; adding `_fq`'s measured
  per-call matvec gain (555 calls, 75.9 → 68.2 µs, 4.3 ms) pro rata gives
  +0.31 ms = 0.69 %. The arm measures it; the plan does not promise 2–3 %.
- **Item 3's ceiling is 1.3 % and the mechanism cannot engage on this model**
  (iter10's eligibility table). Killed.
- **Item 4 is ~80 % already shipped** (#26767/#29393/#34163); the residue is
  `cpy_scalar` + `k_bin_bcast` ≈ 0.07 ms kernel + ~270 launches ≈ 0.6 ms = 1.5 %
  *and* it is a graph rule per chain, which is the §2a failure shape. Deferred,
  with the trace threshold above.

## Change

**A1 (the mechanism): delete the q8_0 → f16 K/V preparation for decode by reading
the quantized blocks where the sparse tile's indices point.**

Today, a q8_0 decode at `n_kv ≥ 8192` runs, per attention layer and per tensor,
`k_get_rows` (gather the listed rows) **and** `dequantize_block_q8_0_f16`
(dequantize them into the f16 scratch), and then the sparse tile
(`flash_attn_tile<256,256,1,8>`, measured 71.6 µs/call, 10 calls/token) reads the
scratch. 20 + 20 calls/token, ~1.93 ms/token in the last trace.

A1 replaces both passes with one: the sparse loader takes the q8_0 row directly
(`d` and the 32 `int8` values per block) and produces the same `half2` values it
produces today from the f16 scratch, using the type-generic loader that #31234
already added for the dense tile (`get_load_tile<type_K>` / `get_load_tile_V<type_V>`).

### Files (our base `fb7c8e979`)

| file | change |
|---|---|
| `ggml/src/ggml-cuda/fattn-tile.cuh` | the `use_sparse` branch of `flash_attn_load_tile_impl` currently selects `const half2 * src = KV + i_KV*stride_KV + …`; make the sparse gather go through the same `type_K`/`type_V`-templated loader the dense path uses, and keep the f16 path byte-identical when `type_K == F16` |
| `ggml/src/ggml-cuda/fattn-tile.cu` | instantiate `flash_attn_ext_tile_case<..., Q8_0, Q8_0>` for the **sparse** `ncols1 = 1` variants (the dense ones are already there from #31234) |
| `ggml/src/ggml-cuda/fattn.cu` | one hook: `ggml_cuda_flash_attn_ext_tile_can_use_quant` must not return false merely because the sparse path applies **when `Q->ne[1] <= 2`** (decode) and the type pair is compiled; and `ggml_cuda_flash_attn_ext_get_alloc_size` must then stop reserving the f16 K/V scratch. Prefill (`Q->ne[1] > 2`) keeps today's choice exactly |
| `ggml/src/ggml-cuda/fattn-common.cuh` | none expected: with `need_f16_K == false` the conversion block is skipped. If a change is needed here it is a reject signal (see R3) |
| `tests/test-backend-ops.cpp` | add `FLASH_ATTN_EXT` cases that reach the change: q8_0/q8_0 with `n_kv_max` set (sparse), head size 256, GQA 8, `nb = 1`, `kv = 5376` and `kv = 16384` (a partial last tile), with and without `kv_rows` (§1's Qwen4 path uses a row list) |
| `ggml/src/ggml-cuda/mmvq-fq.cu` (A2) | `MMVQ_FQ_MAX_NCOLS` is used for the plain kernel too; add `stage == 4` that admits **Q8_0** at `ne10 ≤ 4096` through the plain kernel (LDS check: 128 blocks × 36 B = 4608 B ≪ `MMVQ_FQ_LDS_MAX`) |

### Env gates (one per candidate, off path identical to today)

| candidate | gate | values |
|---|---|---|
| A1 | `GGML_CUDA_FA_SPARSE_QUANT_KV` | `0` = shipped (convert to f16, read the scratch); `1` = read q8_0 blocks in the sparse loader (decode only, `Q->ne[1] <= 2`); `2` = also q4_0 K/V |
| A2 | `GGML_CUDA_MMVQ_FQ` | `2` = shipped stage; `4` = stage 2 + Q8_0 at `ne10 ≤ 4096` |

**"All off"** = `GGML_CUDA_FA_SPARSE_QUANT_KV=0 GGML_CUDA_MMVQ_FQ=2`.
**"All on"** = `GGML_CUDA_FA_SPARSE_QUANT_KV=1 GGML_CUDA_MMVQ_FQ=4`.
Both gates stay at their off value in the committed diff; the shipped default
changes only for an arm that passes.

### Mechanics that must not drift

1. **The arithmetic is unchanged.** `dequantize_block_q8_0_f16` computes
   `__hmul2(make_half2(qs.x, qs.y), d)`; the loader must do the same
   (`half(q) * half(d)`, one rounding of the exact product), not
   `float(q) * d → half` with a different order. Bit-exactness is the design
   claim and the accept criterion; a digit of drift at `ppl --ub 1` means the
   port diverged (that is how iter12's two SIMD corrections were caught).
2. **The loader must read the same rows the gather read.** The sparse branch
   keeps `i_KV = max(indices[k_VKQ_0 + min(i, i_sup - 1)], 0)`; the row address
   becomes `i_KV * (ne00/32) * sizeof(block_q8_0)` instead of
   `i_KV * stride_KV * sizeof(half2)`. Nothing about the index compaction moves.
   (#33682 moved that compaction *before* the conversion; in our tree that is
   already the case after the merge, and A1 must not move it again.)
3. **Decode only.** The gate reads `Q->ne[1] <= 2`; prefill rows must be
   untouched, and the prefill arms exist to prove the hook did not leak.
4. **Generic keys only**: K/V type (`Q8_0`, then `Q4_0`), head size multiple of
   32, `Q->ne[1] <= 2`, `GGML_CUDA_CC_IS_RDNA3` if the arm shows RDNA-specific
   behaviour. No layer counts, no model names, no `n_kv` constants beyond the
   existing sparse threshold.

## Expected gain

Arithmetic from the last trace (per token, 16K, 44.88 ms wall). A1's prize is the
two preparation rows plus their 40 launches:

| item | ms/token | % of 44.9 |
|---|---:|---:|
| `k_get_rows` 20 calls × 42.9 µs | 0.86 | 1.9 % |
| `dequantize_block_q8_0_f16` 20 × 53.7 µs | 1.07 | 2.4 % |
| 40 launches × 2.2 µs gap | 0.09 | 0.2 % |
| **A1 gross** | **2.02** | **4.5 %** |
| less the q8_0 rows now read once in the tile (0.56 MB × 20 = 11 MB, 100 GB/s) | −0.11 | −0.2 % |
| **A1 net, full removal** | **≈1.9** | **≈4.3 %** |
| **A1 net, one pass only removed** (gather folded into the dequant) | ≈0.9 | ≈2.0 % |

A1 is **+2.0…+4.3 % at 16K**, with 4.3 % the central estimate. Its absolute value
is **depth-flat** (the two rows touch the *listed* rows, which do not grow with
depth), so per published depth: +4.3 % at 8K (44.46 ms wall), +4.2 % at 16K,
+3.8 % at 64K (49.50 ms). Under the *other* attribution — a whole-cache
conversion — the absolute cost would grow with depth and the win would be smaller
at 8K and larger at 64K; Step 0 decides which, and the arm matrix reproduces
whichever it is. Either way this is the only candidate that clears 2 % at every
published depth, which is why it is first.

A2, from the same census (40 Q8_0 `ne10 = 4096` calls/token):

| piece | ms/token | % of 44.9 |
|---|---:|---:|
| 40 × (1.59 µs quantize kernel + 2.2 µs gap) | 0.15 | 0.34 % |
| 40 × `_fq` per-call matvec gain, pro rata of 75.9 → 68.2 µs over 555 calls | 0.31 | 0.69 % |
| **A2** | **0.15–0.46** | **0.3–1.0 %** |

**A2 is a sub-2 % claim and is measured, not promised.** If it reads 0.3 % the
mechanism is confirmed and recorded (the same disposition `_fq` stage 1 got).

Not in either number, and not claimable: the 37.1 ms of matvec time itself is at
88–100 GB/s of a 102 GB/s ceiling (`DECODE-BUDGET-2026-12-14.md` E2), and the
~4.2 ms residual dispatch gap needs kernel-count reduction (A3's territory), not
these two arms.

## Review outcome (2026-12-14) — revise, with the mechanism confirmed

The reviewer re-derived the loader by hand against `convert.cu:87` and confirmed,
independently of the implementer: **bit-exactness PASS** (same operands, same
`__hmul2`, same pair order, same 34 B block layout, `memcpy_1<8,2>` for the
4-mod-8 `qs` pointer), **sparse read equivalence PASS** (index decode identical to
the f16 loader including the `min(i, i_sup-1)` clamp, and the zeros-vs-clamped-row
difference is provably excluded from `KQ_max_new`/`KQ_sum`/VKQ), **gate-off
identity PASS** (`<F16,F16>` reduces to the base statement: `need_f16 = true,true`,
`K_ne == 2`, same `launch_fattn` arguments), and **rebase mechanical** (when
`fe1563f36` lands, ~60-80 lines of residue survive: `use_sparse` in upstream's
loader, `can_use_quant`, the alloc hook, the float alias).

Fixes required before upstream, none of which change the HIP `<Q8_0,half2>`
codegen, so the perf matrix may run in parallel:

- **B1 (blocking, portability).** Only the `block_q8_0, half2` specialization was
  ported; a default CUDA build (`sm_50`/`sm_61`, where `T_vec_dot = float`) needs
  the `block_q8_0, float` sibling with `ne = 4` (`cpy_nv = 4` for `T_dst = float`).
- **S1 (scope).** `can_use_quant` must mirror the launch condition exactly:
  `bias_indexed` and `may_use_sparse`'s `DKQ > 64` / `get_config_*` terms are
  missing, so some configurations would take a **dense** q8_0 tile instead.
  Numerically neutral, but it is the confound this plan pre-registered.
- **S3 (test).** The dense control must use `kv = 16384, nb = 4, n_kv_max = 2051`,
  not `n_kv_max = 0` (which reaches the tile by fall-through and never tests the
  `Q->ne[1] > 2` interaction).
- **S2 (gate semantics).** The gate is boolean; the plan's `2` = "also q4_0" does
  not exist, so the q4_0 block below would compare two identical configurations.
  Treat stage 2 as absent until implemented.
- **Numeric claim.** `4536/4536` in both arms is a *correctness* check against the
  CPU reference, **not** evidence of bit-exactness; that comes only from
  `ppl --ub 1 --ctx 12288` with the full printed digits.

**Pre-registered confound for the 64K number.** Enabling the gate also stops
reserving the whole-cache f16 K/V scratch (`ggml_cuda_flash_attn_ext_get_f16_extra_data`
sizes `ggml_nelements(K)*2`): ≈336 MB at 16K and ≈1.34 GB at 64K of GTT for 10
attention layers × (K,V) at 2 KV heads. The *loader* saving is depth-flat
(~1.08 ms + 40 launches ≈ 2.4 %), but the *memory* saving grows with depth — so a
64K delta materially above ~2.4 % is the scratch, not a leak, and must be read
that way rather than re-attributed to the kernel.

## Execution note (2026-12-14): A2 was never implemented

The matrix was dispatched assuming A2 exists as `GGML_CUDA_MMVQ_FQ=4`, but
`mmvq-fq.cu` is clean at `fb7c8e979` and clamps `v >= 1 && v <= 3 ? v : 0`, so
**`=4` means stage 0 (off)**. No `stage == 4` exists in the tree. A2 was in this
plan but was never handed to the implementer — a dispatch error, not a code
error, and it is caught before any number is written up.

Consequences, and why the run continued:

- The four tags still span all four (A1 off/on) × (FQ stage 2/off) combinations,
  so **A1's marginal is clean twice**: `looa2 − off` and `on − looa1`.
- The same arms give a **free `_fq` stage-2 control** (`off − looa1`), which
  should reproduce iter12's +9.9/+10.6/+8.0 % — a same-session sanity check.
- **A2 is dropped from this iteration.** Its pre-registered ceiling was
  0.3-1.0 %, i.e. below the 2 % bar and therefore "measured, not shipped"; it is
  recorded as not implemented rather than as a null. Revisit only if `_fq`
  becomes interesting again for another reason.

## Test matrix

One binary (`TEST_BIN` from the implementer's report), `-r 5`, `gpu-first`,
`ROCm0`, q8_0 KV unless stated. Four arms = two gates, leave-one-out:

| arm | `GGML_CUDA_FA_SPARSE_QUANT_KV` | `GGML_CUDA_MMVQ_FQ` |
|---|---:|---:|
| **off** (control) | 0 | 2 |
| **loo-a1** (A2 only) | 0 | 4 |
| **loo-a2** (A1 only) | 1 | 2 |
| **on** (both) | 1 | 4 |

Marginal A1 = `on − loo-a1`; marginal A2 = `on − loo-a2`. Three rounds, order
reversed each round, arms reversed inside each round:

- round 1: off, loo-a1, loo-a2, on
- round 2: on, loo-a2, loo-a1, off
- round 3: off, loo-a2, loo-a1, on

### Step 0 (tester, first, no implementer needed)

```bash
SHIP=$BENCH_SRC/llama-fork-dual/build/bin/llama-bench   # the 8-patch build, fb7c8e979
bench/run.py p iter14-dec8k  "$SHIP"  8192 --pp 0 --tg 128 --dev ROCm0
bench/run.py p iter14-dec16k "$SHIP" 16384 --pp 0 --tg 128 --dev ROCm0
```

Report the two per-kernel tables described in Target, then **stop**. The planner
answers the four gate questions in one line each before the implementer is
started, or re-ranks; the implementer does not begin on an unconfirmed gate.

### Arms (after Step 0, on `TEST_BIN`)

```bash
BINDIR=<TEST_BIN>; LB=$BINDIR/llama-bench; PP=$BINDIR/llama-perplexity
TOP=$BINDIR/test-backend-ops; D=ROCm0
OFF="GGML_CUDA_FA_SPARSE_QUANT_KV=0"; ON="GGML_CUDA_FA_SPARSE_QUANT_KV=1"
FQ2="GGML_CUDA_MMVQ_FQ=2";             FQ4="GGML_CUDA_MMVQ_FQ=4"

# depth 8K (8192), 16K (16384), 64K (65536); repeat for rounds r1/r2/r3 in the order above
bench/run.py b abs i14-off-16k-r1    "$LB" 16384 --pp 0 --tg 128 --dev $D --reps 5 --env $OFF --env $FQ2
bench/run.py b abs i14-looa1-16k-r1  "$LB" 16384 --pp 0 --tg 128 --dev $D --reps 5 --env $OFF --env $FQ4
bench/run.py b abs i14-looa2-16k-r1  "$LB" 16384 --pp 0 --tg 128 --dev $D --reps 5 --env $ON  --env $FQ2
bench/run.py b abs i14-on-16k-r1     "$LB" 16384 --pp 0 --tg 128 --dev $D --reps 5 --env $ON  --env $FQ4
#   ... same 4 lines at 8192 and 65536, then rounds 2 and 3 in the reversed order

# prefill guard (must be null: the gate reads Q->ne[1] <= 2)
bench/run.py b abs i14-pp16-off "$LB" 16384 --pp 2048 --tg 0 --dev $D --reps 5 --env $OFF --env $FQ2
bench/run.py b abs i14-pp16-on  "$LB" 16384 --pp 2048 --tg 0 --dev $D --reps 5 --env $ON  --env $FQ4
bench/run.py b abs i14-pp64-off "$LB" 65536 --pp 2048 --tg 0 --dev $D --reps 5 --env $OFF --env $FQ2
bench/run.py b abs i14-pp64-on  "$LB" 65536 --pp 2048 --tg 0 --dev $D --reps 5 --env $ON  --env $FQ4

# A1 numerics — decode-shaped, exercises the sparse tile for the last 4096 tokens
bench/run.py ppl i14-ub1-off "$PP" --ctx 12288 --ub 1 --dev $D --env $OFF --env $FQ2
bench/run.py ppl i14-ub1-on  "$PP" --ctx 12288 --ub 1 --dev $D --env $ON  --env $FQ4

# A2 numerics — same shape (the matvec only acts at n_tokens == 1)
bench/run.py ppl i14-ub1-fq4 "$PP" --ctx 12288 --ub 1 --dev $D --env $OFF --env $FQ4

# null sanity: the standard KLD shape must read the floor (the gates are decode-only)
bench/run.py k i14-kld-null "$PP" "$PP" --dev $D --ctx 512 --chunks 4 \
  --env-base $OFF --env-base $FQ2 --env-test $ON --env-test $FQ4

# op correctness — first list the rows, then pass the exact params string it prints
# (run.py op refuses an ambiguous --case match, see METHOD "Known measurement traps")
bench/run.py op i14-fa-list "$TOP" FLASH_ATTN_EXT --dev $D --env $ON
bench/run.py op i14-fa  "$TOP" FLASH_ATTN_EXT --dev $D --env $ON --case "<q8_0/q8_0, head 256, GQA 8, n_kv 16384, nb 1>"
bench/run.py op i14-fa2 "$TOP" FLASH_ATTN_EXT --dev $D --env $ON --case "<same, n_kv 5376 (partial last tile)>"
bench/run.py op i14-mm-list "$TOP" MUL_MAT --dev $D --env $FQ4
bench/run.py op i14-mm  "$TOP" MUL_MAT --dev $D --env $FQ4 --case "<q8_0 x f32, m 2048, n 1, k 4096>"

# traces, proof the mechanism fired (round 1 only)
bench/run.py p iter14-dec16k-off "$LB" 16384 --pp 0 --tg 128 --dev $D --env $OFF --env $FQ2
bench/run.py p iter14-dec16k-on  "$LB" 16384 --pp 0 --tg 128 --dev $D --env $ON  --env $FQ4
```

**q4_0 arm (A1 stage 2, own gate, measured only if A1 stage 1 passes).** Same
binary, same depth, and the gate is **our q4_0 against stock q4_0**, never q4_0
against q8_0:

```bash
STOCK=$BENCH_SRC/llama-upstream-dual/build/bin
bench/run.py b abs i14-q4-on-16k "$LB" 16384 --pp 0 --tg 128 --dev $D --reps 5 --env $ON --env $FQ4 --kv q4_0
bench/run.py logits q4-stock "$STOCK/llama-perplexity" --ctx 512 --chunks 4 --dev $D --kv q4_0   # note the printed .kld path
bench/run.py k i14-q4-gate "$STOCK/llama-perplexity" "$PP" --dev $D \
  --ctx 512 --chunks 4 --kv q4_0 --base-kld <path printed by the logits call> --env-test $ON --env-test $FQ4
```

`--kv` is a documented `run.py` flag on `b`/`p`/`logits`/`k`/`ppl`; `STOCK` is
the same-base stock arm used by `BENCHMARKS.md`. The whole q4_0 block is
**skipped** if A1 stage 1 is null — it exists to size a KV type trade, not to
rescue a null.

Runtime estimate: 4 arms × 3 depths × 3 rounds ≈ 36 `b abs` rows (~4 min each
including load and reps) ≈ 2.5 h, plus 2 traces (~10 min), 3 ppl (~25 min),
1 KLD pair (~15 min), 3 op cases (~5 min). One GPU owner, one sitting.

### Which shape actually exercises each path (the iter13 lesson)

| candidate | exercising shape | shape that is **blind** to it |
|---|---|---|
| A1 | `ppl --ub 1 --ctx 12288`: decodes every token, and the last 4096 tokens run with `n_kv ≥ 8192`, which is where the sparse tile is selected. K/V type q8_0 so the loader is the new one | `-c 512 --chunks 4` packs 4×128-token batches → `Q->ne[1] > 2` → the decode gate never fires; both arms read the floor (this was iter12's R6 and iter13's history-arm lesson) |
| A2 | `ppl --ub 1 --ctx 12288` (matvec path is `n_tokens == 1`) | again `-c 512`, which runs the MMQ path at 512 columns |
| q4_0 KV | the two `k` sides both at `-ctk/-ctv q4_0`, `-c 512 --chunks 4` | a q4_0-vs-q8_0 comparison, which measures the KV type, not our code |

## Depth weighting (owner decision, 2026-12-14)

**64K is co-primary for A1, not a direction check.** Decode at 8K is 44.46 ms and
at 16K 44.88 ms — the two shallow points differ by 1 %, so a decision written only
on 16K is measuring a degenerate axis. A1's kernel saving is depth-flat
(`dequantize_block_q8_0_f16<true,true>` is 1.006 → 1.077 ms, 8K → 16K), so its
*share* of the token shrinks with depth (2.4 % at 16K, 2.2 % at 64K) — but the
**f16 K/V scratch it stops reserving scales with `n_kv`** (≈336 MB at 16K,
≈1.34 GB at 64K, ≈2.7 GB at 128K of GTT), so depth is where any memory-side gain
would appear, and where the patch has value outside the kernel number.

Therefore: report the A1 marginal at 8K, 16K **and 64K** from both pairings, add a
one-sample **128K pair** after the matrix, and decide on the depth curve rather
than on the 16K row alone. A rejection at 16K that turns into a real gain at 64K+
is not a rejection; a flat 1.5 % everywhere is.

**Retraction pending measurement (2026-12-14).** The "≈0.9 serving slots" figure
below assumed all 20 FA nodes' f16 scratch buffers are resident at once. They are
appended to each node's own `dst` allocation (`fattn.cu:1027` returns
`f16_extra.end - dst->data`), and ggml's allocator reuses buffers across nodes with
disjoint lifetimes — consecutive layers do not overlap — so the true peak is
probably **one layer's K+V (≈184 MB at 180K)**, not 20 layers' worth (≈3.7 GB).
The 128K off/on pair now samples `mem_info_gtt_used` at 1 Hz; ~200 MB of delta
means one buffer reused, ~4 GB means all resident. **Treat the capacity claim as
unverified until that lands, and do not use "0.9 slots" in the record.**

### Amended accept criteria (2026-12-14, owner decision)

The original 2 % bar is a **speed** bar. A1 is judged on three things, in this
order:

1. **No harm**: bit-exact (`ppl --ub 1 --ctx 12288`, full digits) and no
   regression at 8K, 16K, 64K or the 128K pair, in both pairings.
2. **Work removed**: `dequantize_block_q8_0_f16` **absent** from the `on` trace
   and kernels/token down by ~40.
3. **Capacity returned**: the f16 K/V scratch is no longer reserved — ≈336 MB at
   16K, ≈1.34 GB at 64K, ≈2.7 GB at 128K, i.e. **≈0.9 serving slots at any
   depth** (KV is ~360 MB/slot at 16K, ~1.44 GB at 64K).

A speed gain ≥2 % at 16K is now a *bonus*, not the gate. A flat 1.5 % with (1)–(3)
satisfied is an **accept**; a flat 1.5 % with any depth regression, or with the
conversion still in the trace, is a reject. See `TUNING-ROLES.md` "What counts as
an accept".

### Accept unit: A1 alone (corrected 2026-12-14)

An earlier version of this block proposed pairing A1 with a "dense half", on the
reading that Qwen4 has 10 sparse and 10 dense attention layers. **That is wrong.**
Qwen4 is **10 QSA + 30 GDN + 1 MTP**; there is no dense-attention set, and the
`dequantize_block_q8_0_f16<false,false>` + `flash_attn_ext` calls in a decode
trace are **prefill-only** (the depth-fill section): 640 calls over 32 ubatches =
20 per ubatch (10 layers x K,V), ~3 ms per ubatch, ~0.006 ms/token.

Decode-only bins (last 128 tokens, 16K), per token:

| | off | on |
|---|---:|---:|
| `dequantize_block_q8_0_f16<true,true>` (20 calls) | 1.086 ms | **0** |
| `flash_attn_tile` (10 calls) | 0.707 ms | **1.111 ms** |
| `gdn` (30) / `lightning_indexer` (10) | 1.383 / 0.353 | 1.422 / 0.345 |

So A1 is **minus 1.086 ms of conversion plus 0.404 ms of in-tile dequantisation =
0.68 ms/token = 1.5 %**, which is what the matrix measured. The reason it is not
the predicted 2.4 % is the in-tile cost, not a missing second half.

Consequence: A1 is accepted or rejected **alone**. There is no paired patch to wait
for on the decode side, and the prefill-side conversion is a 0.006 ms/token
non-target. The one thing that would still change the verdict is numerics
(`ppl --ub 1`), which is a loader defect to fix, not a sizing question.

## Accept criteria

1. **A1: ≥ 2 % paired e2e decode at 16K**, median of 3 order-reversed rounds,
   **≥ 2× the paired sd**, same sign at 8K and 64K. If the paired sd at 16K
   exceeds 0.4 %, add rounds 4–5 before deciding; do not lower the bar.
2. **A2: pass bar is the same 2 %;** a confirmed 0.3–1.0 % is recorded as a
   mechanism win below the bar and **not** shipped as a perf patch (the `_fq`
   stage-1 precedent).
3. **No prefill loss:** `pp2048` at 16K and 64K within 0.5 % of
   **295.7 / 265.7** (`BENCHMARKS.md`). A non-null prefill delta is a reject
   regardless of sign: it means the decode-only gate leaked.
4. **Numerics, A1 and A2: `ppl --ub 1 --ctx 12288` identical to 4 dp** across
   the three arms (the mechanism is arithmetic-preserving; bit-equality is both
   the expected and the required result). If not identical, fall back to the
   same-binary control floor: mean KLD 0.000000, max ≤ 4.3e-5, top-p 100 %.
5. **The null KLD arm reads the floor** (mean −0.00001…0, max ≤ 1e-6, top-p
   100 %). A non-null here means the gate fires outside `n_tokens == 1`.
6. **q4_0 arm (if run):** our q4_0 vs stock q4_0 mean |KLD| ≤ 1e-5, top-p 100 %,
   i.e. at our q4_0's own control, not at the q8_0 reference.
7. **The traces prove the mechanism:** the two preparation rows drop by ≥ 80 %
   and kernels/token falls by ~40 (A1); `quantize_q8_1` falls by ~40 and the
   Q8_0 k=4096 matvec per-call time rises by **less** than the removed
   1.59 µs + gap (A2). A win without the trace is not accepted.
8. `op --test FLASH_ATTN_EXT` and `op --test MUL_MAT` pass on the new cases.

## Risks

- **R1 — the four effects are individually at or below the noise floor.** A1 is
  the only ≥2 % candidate and even it is 2.0 % on the conservative branch. A
  leave-one-out with 2 gates is the minimum design that can resolve that: with
  one gate per arm and 3 order-reversed rounds the paired sd on this box is
  0.1–0.3 % at 16K (measured in the `_fq` and iter13 rounds), so 2× sd ≈ 0.6 %
  and a 2 % effect is 3× resolvable. **If the four arms' sd exceeds 0.5 % the
  design cannot resolve A2 at all** — then A2 is reported as "not resolvable"
  rather than "null", which is a different finding and must not be written as a
  rejection.
- **R2 — the attribution is unproven, and Step 0 can kill the plan.** Three
  different documents assign the 20 + 20 calls to two different owners, and the
  8K→16K e2e delta (+0.42 ms) already contradicts the whole-cache reading. The
  kill is by **magnitude, not by owner**: if the two rows sum to < 0.9 ms/token
  at 16K, A1's ceiling is < 2 % and the item is dead whatever it belongs to (a
  low-byte-rate gather over listed rows would still be the same prize, so a
  "PLE" verdict does not by itself kill it — a small one does). In that case the
  plan is wrong, not the mechanism: stop at Step 0, re-rank (see "Next if it
  fails"), and write the corrected attribution into
  `DECODE-BUDGET-2026-12-14.md` — that alone is the iteration's deliverable,
  exactly as iter13's corrected attribution was.
- **R3 — the sparse loader is not ours.** `#32741` is another author's code
  (`STACK.md` rule: do not modify without the author). If the type-generic
  loader cannot be expressed without changing the FP16 sparse path or
  `fattn-common.cuh`'s conversion block, **stop and report (implement → plan)**.
  Do not fork their kernel and do not carry a rewritten `fattn-tile.cuh` — that
  is an unmaintainable rebase against a PR that may merge any week.
- **R4 — the §2a head-of-chain trap, inverted.** A1 removes work from the head of
  the attention chain, so the failure mode is the opposite of §2a's: the tile
  loader's per-block dequant may cost more than the removed passes (the dense
  path already hit this: #31234 caps at 64 Q columns because "dequantizing them
  in every tile was slower" above it, and lost on q4_0's `576/512 2.0×` at
  `nb 1`). Falsifier: per-call `flash_attn_tile` growth ≥ 2× the removed rows'
  conversion time. If it fires, stop; do not try a second loader variant.
- **R5 — depth.** All 64K claims are e2e only (traces cap at 16384, and a 64K
  trace hard-crashed this host once). Do not extrapolate a 64K kernel split from
  a 16K trace; 64K is a direction check on the e2e number.
- **R6 — measurement hygiene.** One GPU owner; no build/quantize/compressor in
  the window (`run.py` refuses); `tuned-adm active` checked first (it was found
  dead on 2026-12-14); log sclk per arm; the box throttles 5 % after long
  sessions, so rounds must alternate rather than run all-off-then-all-on.
- **R7 — rebase burden.** A1 touches `fattn-tile.cu`/`fattn-tile.cuh`/
  `fattn.cu`, which is exactly where `#32741` and `#31234` live. Check
  `bench/sync_upstream.sh` before building: if `#32741` merged, this becomes a
  small patch on top of it; if `#31234`'s RDNA selector changed, re-read
  `can_use_quant` before porting. The manifest row is `no-pr` until the
  iteration passes, then it is a candidate PR **on top of #32741's author's
  branch** (ask first — `STACK.md` rule).

## Next if it fails

Re-rank from Step 0's table; do not improvise (loop contract: test → plan).

1. **Step 0 kills A1** (the pair reads < 0.9 ms/token at 16K, whatever its owner).
   The corrected attribution goes to `DECODE-BUDGET-2026-12-14.md` and §1's second
   item is rewritten. The ranking becomes A2 (~0.3–1.0 %) → the **launch gap** →
   model experiments. Run only A2 plus the trace proof; if A2 is under the bar,
   this iteration's honest conclusion is that decode at 16K is at its memory
   ceiling.
2. **A1 is null but the pair is real (R4 fires).** The passes cost what the
   trace said, but the in-tile dequant eats it. The next arm is then the
   **q4_0 KV** arm alone (halve the listed-row bytes; #33682 notes q4_0 has no row
   converter, so this needs the same loader work) — and it is a *KV-type* trade,
   gated at our q4_0 vs stock q4_0. If that is also null, stop the KV line.
3. **A1 wins, A2 null.** Ship A1 as series entry 8 (stage 1), then take #31234's stacked
   follow-up (**quantize Q to int8 in shared memory + dp4a over q8_0/q4_0
   blocks**, the author reports tile −26 % geomean, q4_0 long-context +7–11 %)
   as an *arm*, and only if it ports without touching the FP16 path.
4. **Both null.** The only ≥2 % surfaces left, in order: (a) the **residual
   dispatch gap**, ~4.2 ms = 9 % at 1912 launches, addressable only by
   kernel-count reduction on Step 0's top-6 launch-count lines — that is a fusion
   iteration with `FUSION-INVENTORY-2026-12-13.md`'s rules 2/4 (`rms_norm`,
   `k_bin_bcast`, `cpy_scalar`), and §2a is the precedent that it loses when the
   fused op has no LDS staging; (b) **multi-slot aggregate throughput**
   (`CHECKLIST.md` §1, last item) — a different question with a different
   harness; (c) the **dense-set re-quant to ~4.5 bpw**, the only remaining
   double-digit decode lever (79 µs per bit-per-weight, ~2.7 GiB/token dense
   set ⇒ ~+20–25 % decode), which is a model experiment with its own KLD and its
   own CPU-heavy window.
5. **Do not re-propose**: MTP, n-gram speculation, `GGML_HIP_NO_MMQ_WMMA`, the
   #34122 producer-side quantize for Qwen4, norm folding into matvec for Qwen4,
   `-ub` as a free win, the concat tile, or grouping MMVQ matvecs (§1's own
   violations of the density/eligibility rules).

### What would make me say "decode has no remaining ≥2 % item"

The same position prefill holds today needs all four of these, from one fresh
profile of the shipped+accepted binary:

1. **Matvec at its roofline:** `mul_mat_vec*` ≥ 88 GB/s implied (E2's measured
   88–100 of 102). It is already there (82.5 % of the token at ~74 GB/s
   aggregate, with the short-row cases the only laggards).
2. **KV/attention at its roofline:** the preparation pair ≤ 0.4 ms/token at 16K
   *and* `flash_attn_tile` + indexer + mask compaction ≤ 1.2 ms/token, with the
   gather at ≥ 60 % of the byte roofline for the listed rows.
3. **Residual gap < 2 ms/token** at 16K (from ~4.2 ms), i.e. the launch surface
   reduced to the point where `wall − Σ kernel` is under 5 %.
4. **Every remaining arm < 2× paired sd with a stable sign** across 3
   order-reversed rounds at 8K/16K/64K — including the ones this plan kills
   (A3/A4), re-measured rather than assumed.

If (1)–(3) hold and (4) holds, then no decode kernel change can reach 2 % on this
part, and the next lever is a model experiment (item 4c), not more kernel work.
