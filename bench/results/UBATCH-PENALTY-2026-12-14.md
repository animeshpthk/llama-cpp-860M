# Why larger ubatches cost 15–23 % — it is one config row

**Question.** `pp2048@16K` on the shipped build is 296.3 t/s at `-ub 512`, 256.8
at `-ub 1024` (−13.3 %) and 241.3 at `-ub 2048` (−18.6 %). Raising the ubatch is
supposed to help: one weight read serves 2× the tokens. What actually happens?

**Answer.** The weight reuse does happen, and it is visible — but it is outweighed
by **one kernel**: the IQ4_XS MoE matmul changes shape at each ubatch step and the
`J = 32` instantiation is **2× less efficient per column** than the `J = 16` one.
Everything else in the graph improves.

## The ladder

`ggml_cuda_mmq_get_J_best()` (stock upstream) walks J = 8…128 and keeps the first
J with the fewest tiles; for MoE it is driven by
`ncols = ceil(n_tokens · top_k / n_expert)` = 512·8/256 = 16, 32, 64. So:

| `-ub` | columns per expert | J picked | row (threads / I) | VGPR |
|---:|---:|---:|---|---:|
| 512 | 16 | 16 | 128 / 64 | 176 |
| 1024 | 32 | **32** | 128 / 64 | **248** |
| 2048 | 64 | 64 | 256 / 128 | — |

`J = 32` is **not a different tile** — same 128-thread block, same I = 64 weight
tile, twice the columns, and 41 % more VGPRs to hold them.

## What that costs (paired gate-0 traces, ≈19.5 k tokens each)

| ub | IQ4_XS kernel | calls | ms/call | ms/token |
|---:|---|---:|---:|---:|
| 512 | `mul_mat_q<IQ4_XS, 16>` | 3120 | 3.12 | **0.488** |
| 1024 | `mul_mat_q<IQ4_XS, 32>` | 1560 | 12.50 | **1.003** |

Same total work, same token count: calls halve exactly as J doubles, but each
call gets 4× slower — so **time per column doubles**. No spills
(`Scratch_Size = 0`); the only structural difference is 176 → 248 VGPRs, i.e. the
`J = 32` instantiation is register-pressure-limited and loses the latency hiding
the narrow one has. It is not a tile-shape problem and not a bandwidth problem: it
is that *this particular config row is 2× off*.

## The rest of the graph does get faster

Per token, ub 512 → 1024:

| kernel class | Δ ms/token |
|---|---:|
| IQ4_XS MoE matmul (`J16` → `J32`) | **+0.515** |
| dense `mul_mat_q<Q8_0, 128>` + quantize + attention + GDN + rope/cpy | **−0.211** |
| **net** | **+0.304** (+8.9 % trace, +15.4 % e2e) |

The dense tile amortises exactly as the theory says (0.123 → 0.092 ms/token), and
the `J = 16` kernel disappears entirely. The reused weights are real; the expert
kernel gives it all back and more.

## `-ub 2048` — no trace, and the old non-monotonicity is gone

There is no ub-2048 trace (the tester traced 512 and 1024). The earlier session
had `-ub 2048` *better* than 1024 (241.5 vs 227.4) and explained it with the
J = 64 row's 256-thread/I = 128 tile. On the current build the curve is
**monotonic**: 296.3 → 256.8 → 241.3. So either that row's advantage is smaller
than the rest of the graph's scaling loss at 64 columns, or the earlier
non-monotonicity was a property of the pre-`_fq` binary. A single ub-2048 trace
would settle it.

## Consequence

The ubatch penalty is **recoverable, not intrinsic**: it is a config row for one
type. Giving `J = 32` the 256-thread/I = 128 tile (or capping IQ4_XS at
`J = 16` and launching twice) is iter13's Change B, worth up to ~0.5 ms/token at
`-ub 1024`. It cannot move `-ub 512`, where `J = 16` already runs — so it is only
worth doing if larger ubatches are wanted for something else (e.g. multi-slot
serving), and even then it is a *recovery* toward the `-ub 512` rate, not a gain
above it.
