# TUNING-EVIDENCE — iter20 (phase 1)

Status: **rejected by owner 2026-12-16 after phase 1 — below the 2 % d0 speed
bar; branch/worktree deleted; deep 64K/128K and `tg128` phase 2 not run.**

Binary/worktree: `/var/home/fine/llama-swap/bench/direct/src/llama-iter20`,
branch `iter20-fa-mask-bounds` at `0b3736cf2` (base `89504443d`), built
dual-backend. Tester only; `bench/run.py`; `gpu-first`, `performance`,
clocks ramped (see per-row sclk); all commands exit 0. Gate:
`GGML_CUDA_FA_MASK_BOUNDS=0` (control/off) vs `=1` (test/on); other shipped
gates `GGML_CUDA_MMVQ_FQ=2 GGML_CUDA_FA_SPARSE_QUANT_KV=1 LLAMA_IDX_K_RAW=1`
held on every arm.

## Correctness

`test-backend-ops -o FLASH_ATTN_EXT --test --dev ROCm0`:
**4583/4583 passed** for gate 0 and gate 1 (`iter20-fa-verify-{off,on}`,
logs persisted; includes new vec `KV_min>0`, stream-K trailing-empty, SWA
wrap/shift, all-masked, partial/padded and odd-`n_kv` cases).

## Quality gates (same binary, q8_0 KV)

| tag | model/shape | mean KLD | max KLD | 99.9% KLD | top-p |
|---|---|---:|---:|---:|---:|
| `iter20-gemma-kld1536` | Gemma `-c1536 --chunks1 --batch512 --ub512` | -0.000000 | 0.000050 | 0.000046 | 100.000% |
| `iter20-gemma-kld512` | Gemma `-c512 --chunks4 --batch512 --ub512` | -0.000000 | 0.000051 | 0.000050 | 100.000% |
| `iter20-qwen-kld512` | Qwen4 `-c512 --chunks4 --batch512 --ub512` | -0.000000 | 0.000056 | 0.000055 | 100.000% |

Raw logs under `$BENCH_ROOT/results/runs/iter20-*-kld*`. Note: the KLD tool's
`PPL(base)` column is reconstructed from uint16-quantized base log-probs and is
biased low for Gemma (`21.70` vs `PPL(Q)=22.547`, while the base save-logits
run itself printed `Final estimate: PPL = 22.5470`); Qwen matches
(`6.014418` vs `6.014416`). Gate stats used are KLD/top-p; max 5.0–5.6e-5 is
within the same-binary metric floor (~4.3e-5 nominal), no top-p disagreement.

## Speed (Gemma Q4_KXL, q8_0 KV, `pp2048 --tg 0 --reps 5`)

Primary paired runs, d0 and d16K, off/on/on/off order, shipped gates + bounds:

| depth | off1/off2 t/s | on1/on2 t/s | mean delta | sclk max |
|---:|---:|---:|---:|---:|
| 0 | 940.10 / 941.97 | 949.77 / 951.37 | **+1.01 %** | 2994–2996 MHz |
| 16384 | 574.38 / 577.71 | 579.36 / 579.74 | **+0.61 %** | 3000 MHz |

### Owner-requested `-ub` sweep at d0 (`--batch 4096` on every arm)

| ub | off mean t/s (off1/off2) | on mean t/s (on1/on2) | delta | sclk max |
|---:|---:|---:|---:|---:|
| 256 | 962.61 (961.50/963.71) | 961.64 (960.99/962.30) | -0.10 % | 2996–2997 |
| 512 | 940.98 (941.00/940.96) | 949.81 (949.61/950.01) | +0.94 % | 2995–2996 |
| 1024 | 914.44 (914.06/914.81) | 921.12 (921.49/920.74) | +0.73 % | 2992–2993 |
| 2048 | 902.55 (904.47/900.62) | 917.19 (916.00/918.37) | +1.62 % | 2980–2983 |
| 4096 | 905.92 (906.21/905.63) | 914.40 (915.77/913.04) | +0.94 % | 2979–2982 |

No ub failed; all 20 rows exit 0. `ub2048`/`4096` sclk max was below the
2990 MHz band (recorded as-is); gate-off at `ub256` (~962.6 t/s) remains the
fastest single configuration, above gate-on `ub512` (~949.8 t/s).

## Traces (paired off/on, `run.py p`, marker `softcap_f32`, reps 3, timed bins)

Per-2048-token kernel means (ms):

| trace | SWA `fattn_ext_f16<256,256,16,4>` | full `fattn_tile<512,512,8,4>` | scan kernel | flash class total |
|---|---:|---:|---:|---:|
| d0 off | 117.45 | 127.21 | 0.00 | 251.72 |
| d0 on | 103.13 (-12.2 %) | 117.19 (-7.9 %) | 2.07 | 229.34 (-22.38) |
| d16K off | 127.70 | 1494.82 | 0.00 | 1631.71 |
| d16K on | 117.07 (-8.3 %) | 1474.98 (-1.3 %) | 2.15 | 1603.42 (-28.29) |
| d0 ub4096 off (baseline trailing scan) | 137.68 | 118.87 | 1.73 | 266.48 |
| d0 ub4096 on | 101.61 (-26.2 %) | 119.29 (+0.4 %) | 2.36 | 231.62 (-34.86) |

d0 removed-work breakdown: SWA -14.32 ms, full tile -10.02 ms, scan overhead
+2.07 ms, combine/other -0.12 ms -> net flash -22.38 ms, matching the +1.01 %
e2e d0 speed delta. d16K net flash -28.29 ms (~-0.8 % trace total; e2e speed
+0.61 %). `ub4096` SWA skips 26 % because its cache is 4608 cells with the
same 512-token window, but ub4096 baseline is slower overall. Gate-off d0/16K
traces show no scan kernel (baseline path); gate-off ub4096 still runs the
baseline trailing-only scan under the same kernel name.

## Verdict / next

- Mechanism confirmed exact (quality/correctness) and removes real work; gain
  is **+1.0 % d0 at production ub512** (best sweep +1.6 % at ub2048, still
  below the 2 % bar; smaller/zero at ub256). Plan's accept criteria therefore
  say **reject/no-ship** unless the owner explicitly waives the 2 % bar.
- Phase 2 (`tg128` 0/16K/64K/128K no-regression, deep 64K/128K prefill ladder,
  optional `-ub` d16K sweep) was not run because the primary bar is missed.
- **Owner rejected 2026-12-16.** Worktree `llama-iter20` and branch
  `iter20-fa-mask-bounds` deleted; large KLD base logits and /tmp scratch
  removed; raw run logs/traces/summaries retained; harness `run.py --batch`
  support and README retained. Next CHECKLIST target is #2 deep full-attention
  head_dim=512 (WMMA validation).
