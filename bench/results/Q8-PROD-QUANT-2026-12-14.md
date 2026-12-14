# Does producer-side q8_1 quantization help on gfx1152? (PR #34122)

**Question.** Fold the activation quantization of a matmul's `src1` into the op
that produces it (upstream #34122: `RMS_NORM → MUL` writes the q8_1 rows for the
MMVQ matmuls that read them), so the activation is not re-read from DRAM once per
consumer. Target: `CHECKLIST.md` §2c; outcome in `HISTORY.md` (iter10 entry).

**Short answer.** On **Qwen4 it is a no-op**: the model has no eligible
`RMS_NORM → MUL → matmul` edge, so the emitter never launches and the measured
delta is zero. The mechanism is not refuted — it is inapplicable to this
architecture. It is applicable to `gemma4` and `qwen35moe` topologies, which is
what #34122 measured it on.

## Method

- Binary `src/llama-fork-dual` @ `14c8f565c` + #34122 (7 files, +333/−19),
  gate `GGML_CUDA_CONVERT_SCRATCH` (default on, `=0` off). Same binary both arms.
- `bench/run.py`, `-r 5`, `gpu-first`, order-reversed pairs, 3 rounds.
- Trace: `run.py p <tag> BIN 16384 --tg 128`, bucketed by ubatch.
- KLD/PPL: decode shape `run.py ppl --ub 1 --ctx 12288` (the change only acts on
  MMVQ, i.e. decode; `-c 512 --chunks 4` cannot see it).

## Measured, Qwen4-35B-A3B IQ4_XS (gfx1152, q8_0 KV)

| arm | 8K `tg128` | 64K `tg128` | 16K `pp2048` | `ppl --ub 1` @12K |
|---|---:|---:|---:|---:|
| gate off (`=0`) | 20.41 / 20.71 / 20.51 | 18.75 / 18.85 / 18.50 | 306.64 | 6.3359 |
| gate on (default) | 20.53 / 20.59 / 20.39 | 18.72 / 18.45 / 18.48 | 305.95 | 6.3359 |
| paired delta | **−0.2 %** | **−0.8 %** | −0.2 % (single) | identical to 4 dp |

Decode was already at 20.33 / 18.32 t/s from the 7th patch, so both arms read
the same within session drift. No win, no loss outside noise.

## Why it does nothing: no eligible edge

The emitter requires `nodes[i] == RMS_NORM` and `nodes[i+1] == MUL` (adjacent),
and a quantized `MUL_MAT`/`MUL_MAT_ID` that reads that MUL (or a contiguous
view/reshape of it) with the **same `ne0` and element count**. Qwen4 fails all
three of its norm families:

| Qwen4 edge | builder | why it declines |
|---|---|---|
| hyper-connection norm (`build_hc_mix`) | `xn = rms_norm(x); xn = mul(xn, w_norm); xn = reshape_2d(xn, hc*n_embd, nt)` | consumer `ne0` = `4 × n_embd`, producer `ne0` = `n_embd` → matcher's equality fails |
| PLE grouped norm (`build_ple`) | same `[n_embd, hc]` gamma then merge | same merged-row `ne0` |
| GDN gated norm (`build_norm_gated`) | `mul(build_norm(x, w), sigmoid(gate))` | `SIGMOID` node sits between the norm and the `MUL`, so adjacency fails |

Trace proof, not inference (gate on vs off, same binary):

- the convert instantiation (`rms_norm_f32<…, block_q8_1>` / non-`void`
  `T_convert`) **never appears**; only `rms_norm_f32<…, float, void>` runs;
- per-ubatch kernel counts are **identical** (2912 vs 2912 per bin);
- `quantize_q8_1<float>` (the MMVQ quantize) is **58 509 launches in both arms**.

So the port compiles, links and is inert; the flat numbers are the no-op, not a
hidden read (the R2 PDL falsifier therefore does not apply to this model).

## What qualifies

A model qualifies when its builder emits the plain pre-norm topology

```
x = rms_norm(h)            # adjacency: the very next graph node
x = mul(x, norm_weight)    # f32/bf16, ne0 % 32 == 0, ne0 <= 16384
y = mul_mat(quant_weight, x)   # or mul_mat_id; MMVQ at decode
```

i.e. ordinary pre-norm transformers (Llama/Qwen2/Qwen3/Gemma/Mistral/Phi shape),
and `ne11 ≤ 8` at decode so the MMVQ kernel is the one dispatched.

It does **not** qualify for:
- hyper-connection streams that merge `n_embd × hc` into one row before the
  matmul (Qwen4 here), unless the producer writes the merged-row layout;
- gated norms where another op (sigmoid/silu) is created between norm and mul;
- `RMS_NORM+MUL+ADD` edges: that fusion is preferred by the dispatcher and has
  no convert emitter (scratch reserved, never written — wasted memory only);
- prefill at all: the reservation is `MMVQ_MAX_BATCH_SIZE = 8` rows and the
  producer declines above it, so the fast path is never taken at ub 512/2048.

## Verdict for Qwen4

Stage A is reverted (a no-op patch is not carried). The remaining §2c value is
stage B only: an emitter on **`dsv4_hc_pre`** (`mixed`, `ne0 = n_embd`, read
directly by 4–5 matmuls/layer) plus a shared q8_1 copy. That edge does satisfy
the `ne0` rule; it needs its own plan, its own matrix and the critical-path risk
check that sank §2a.

## Qualifying models: the mechanism works, and the split is architectural

Two local models have the canonical edge (`build_norm → build_lora_mm`), so the
same reviewed port was re-applied and screened at `d4096 --tg 24` (trace, gate
on vs off), then timed at `tg128 @ d8192`, `--reps 5`, two order-reversed rounds.

**Engagement** (the emitter instantiation appears only with the gate on):

| model | arch | emitter instantiation | emitter calls | `quantize_q8_1` per decode token |
|---|---|---|---:|---:|
| Gemma4 26B-A4B Q4_K_XL | `gemma4` | `rms_norm_f32<1024,1,true,true,…float,block_q8_1>` | 2281 | **236 → 90** |
| Groot 19B-A3B Q4_K_M | `qwen35moe` | `rms_norm_f32<512,1,true,true,…float,block_q8_1>` | 2029 | **311 → 120** |
| Qwen4 35B-A3B IQ4_XS | `qwen4exp` | none (0 non-`void`) | 0 | 457 → 457 |

Per decode token the kernel count drops with it: gemma4 1278 → 1132 launches,
groot 1232 → 1041, for the same ~40 ms / ~33 ms token.

**Decode A/B, `tg128@d8192`** (two rounds, order reversed; same binary):

| model | off R1 / R2 | on R1 / R2 | paired delta |
|---|---|---|---:|
| Gemma4 | 24.25 ± 0.30 / 24.80 ± 0.31 | **24.91 ± 0.35 / 25.08 ± 0.33** | +2.7 %, +1.1 % (mean +1.9 %) |
| Groot | 25.59 ± 0.11 / 27.09 ± 0.12 | **27.16 ± 0.24 / 27.27 ± 0.27** | +6.1 %, +0.7 % (mean +3.3 %) |

Groot's R2 `off` read 27.09 against 25.59 in R1, so its magnitude is uncertain
between 0.7 % and 6 %; gemma4's signal is consistent in both rounds (+1–3 %).
Both are in the range #34122 reports on other parts (+2…+8 %), and the launch
counts reproduce its 266→90 / 311→120 almost exactly.

## Verdict

- **Qwen4 (this repo's model): no effect.** The port is reverted. The emitter is
  never launched, so there is nothing to measure and nothing to ship.
- **The mechanism is sound** and gives a real decode win (1–3 %, up to 6 % on one
  round) on `gemma4` / `qwen35moe` topologies on gfx1152, with a 2.5× cut in the
  MMVQ quantize launches. It is a **model-shape** property, not a device one.
- **Do not carry it in the series** (AGENTS: a patch must win on the published
  model; a no-op costs rebase burden). Track upstream **#34122** instead —
  when it merges, `sync_upstream.sh` picks it up for free and Qwen4 stays
  unaffected. If a non-hyper-connection model ever becomes a target here, the
  measurement above is the prior art to cite.
- **§2c for Qwen4 reduces to stage B**: the `dsv4_hc_pre` emitter (its `mixed`
  output does satisfy the `ne0` rule) plus one shared q8_1 copy for its 4–5
  consumers. Ceiling from the trace is ~1.1–1.4 % e2e, and the emitter sits at
  the head of each layer's chain (the §2a failure shape), so it is a low-value,
  high-risk next step versus §2b.

## Harness note

`run.py p` on these models exited 0 but wrote a header-only `trace-*.txt`:
`trace_bins.py` needs indexer calls to cut ubatch bins, and `gemma4` /
`qwen35moe` have no `lightning_indexer`, so it printed
`no indexer calls: cannot cut ubatch bins` and `run.py` treated that as success.
The numbers above were cut manually by inter-dispatch gaps (100 µs).
Recorded as an open harness item.

