# q8_0 K/V read in the sparse tile (A1) — verdict

> **Historical note (2026-12-21):** this is the iter14 record and is superseded
> by `bench/results/FA-SPARSE-QUANT-KV-ITER35-2026-12-21.md`. Its "Accepted as
> series entry 8" disposition was later reversed: the original all-in-one patch
> was rejected at iter22 for the Gemma HIP q8_0 dense-decode regression. The
> corrected sparse-only implementation (separate appended TU, predicate parity,
> Q8 config revert, explicit occupancy override) was accepted on 2026-12-21 in
> iter35 as series entry 7. The measurements below are retained unedited as
> the iter14 historical evidence and are not the current final evidence.

**Question.** Decode at `n_kv >= 8192` runs `dequantize_block_q8_0_f16` on the
selected KV rows before the sparse tile reads them (20 calls/token). Does reading
the q8_0 blocks in the tile itself pay, and does it free memory?

**Answer.** It pays a little, consistently, and is bit-exact: **+1.9–2.5 % at 8K,
+1.1–1.4 % at 16K, +1.2–1.4 % at 64K** (two pairings × three order-reversed
rounds). It does **not** deliver a measurable memory saving. Shipped as series entry 8
(numbered patch 9 at the time) on the owner's "consistent up, work removed,
bit-exact" rule; the memory claim is withdrawn. Evidence: `TUNING-EVIDENCE-iter14.md` (36 arms + stages, 500 lines).

## Speed (decode `tg128`, `-r 5`, three order-reversed rounds)

| depth | A1 `looa2 − off` | A1 `on − looa1` | `_fq` control |
|---|---:|---:|---:|
| 8K | **+1.93 %** (sd 0.33) | **+2.50 %** (sd 0.94) | +9.4 / +8.1 % |
| 16K | **+1.14 %** (sd 0.21) | **+1.44 %** (sd 1.42) | +8.9 / +9.0 % |
| 64K | **+1.40 %** (sd 0.84) | **+1.20 %** (sd 1.24) | +8.8 / +9.0 % |

Pairing 1 positive 9/9 rounds; pairing 2 7+/1 zero/1 negative (16K r3 −0.50 %).
The `_fq` control reproduces at +8.1–9.4 % throughout (session certificate).

**The 128K point is an outlier, not a trend.** Two one-sample pairs, opposite
order:

| pair | order | off | on | delta |
|---|---|---|---:|---:|
| r1 | off → on | 16.76 | 17.83 | +6.38 % |
| r2 | on → off | 17.62 | 17.68 | **+0.34 %** |

Same-arm drift r1→r2: off **+5.1 %**, on −0.84 %. r1's off arm was the slow
outlier; the effect at 128K is not distinguishable from noise.

## Where the 1.5 % comes from (decode bins, 16K, per token)

| | off | on |
|---|---:|---:|
| `dequantize_block_q8_0_f16<true,true>` (20 calls) | 1.086 ms | **0** |
| `flash_attn_tile` (10 calls) | 0.707 ms | **1.111 ms** |
| `gdn` (30) / `lightning_indexer` (10) | 1.383 / 0.353 | 1.422 / 0.345 |

A1 removes 1.086 ms of conversion and adds **0.404 ms** of in-tile
dequantisation: net 0.68 ms/token ≈ 1.5 %. That is the whole difference between
the 2.4 % the plan projected and what was measured.

## Memory: no saving demonstrated

The f16 K/V scratch A1 stops reserving is appended to each FA node's `dst`
allocation (`fattn.cu:1027`). At 128K, GTT (`mem_info_gtt_used`, 1 Hz, four runs):

- all-ten-layers hypothesis (≈2.7 GiB) is **refuted** — the gate-on arm is not
  lower;
- one-buffer-reused (~134 MB) is **below the sampler's noise** (±0.5 GiB within a
  single run);
- measured deltas (on − off) are mixed-sign and larger with the gate on: plateau
  +30 / +197 MB, peak +1000 / +275 MB, end +389 / +370 MB.

No leak: the diff adds no allocation or persistent state, the in-run series is
non-monotonic (1.2 GiB drawdown inside one run), and GTT returns to baseline after
exit.

## Correctness

- **Numerics**: `ppl --ub 1 --ctx 12288` → off and on both `[1]4.7672,[2]5.6887,
  [3]6.1942,[4]6.3359`, `PPL = 6.3359 +/- 0.10017` — identical.
- **Null KLD** (standard `-c 512 --chunks 4`, gate should not fire): mean
  −0.000009, max 1e-6, top-p 100 %.
- **Prefill guard** (`pp2048` 16K / 64K): +0.49 % / +0.55 %, inside sd. The gate
  is decode-only (`Q->ne[1] <= 2`).
- **Op**: 4/4, 1/1 passed each (q8_0 sparse target and the `nb=4` dense twin),
  3/3 backends; full FA suite 4537/4537 both arms at the implementation stage.

## Verdict

**Accept and ship as series entry 8.** Consistent small win, bit-exact, 20 conversions/token
removed. Not a capacity patch: the memory effect is below measurement resolution,
so the ≥100 MB rule is neither met nor refuted — the acceptance rests on the speed
+ work removal, per the owner's earlier call. What it leaves on the decode side:
nothing — the whole-cache conversion that remains is prefill-only and amortised
(640 calls per 32 ubatches ≈ 0.006 ms/token).
