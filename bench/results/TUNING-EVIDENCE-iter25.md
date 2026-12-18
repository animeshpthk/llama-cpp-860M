# TUNING-EVIDENCE — iter25 (Stage-0 coalesced Q8_0/Q8_0 tile loader)

Status: **REJECTED at Tier 2 (Stage-0 decisive op)** — no production patch, no
KLD/PPL/e2e matrix, probe worktree/branch deleted, raw runs retained. The
reviewer accepted the probe diff for Stage-0 measurement only
(`bench/results/TUNING-VERDICT-iter25.md`, committed `0d294c973`).

Worktree reviewed/measured: `/var/home/fine/llama-swap/bench/direct/src/llama-iter25`,
branch `iter25-q8-coalesced` from `98ab422e0`, gate
`GGML_CUDA_FA_TILE_Q8_COALESCED` default 0. Binary dir
`.../llama-iter25/build/bin`; `test-backend-ops` SHA256
`e82559bb11b35132ccf8cceb878266b7a7f4cd2f95a868a718f9150bc4d2b7c8`,
`libggml-hip.so` SHA256
`48d2da9f25e7544e80412ef884bb650253a08239cde5b66152d2bd9ba3083dc8`.
`run.py op` summary `sha` was `98ab422e0df4+dirty`; `sclk` is not sampled by
op mode (idle sysfs showed 3000 MHz max before and after).

## Tier 1 — correctness (all pass)

All via `bench/run.py op ... FLASH_ATTN_EXT --test --dev ROCm0`, exit 0, no
`NO_DEVICE_CODE`/trap:

| tag | filter | gate | result |
|---|---|---:|---:|
| iter25-tier1-fa-test-g0 | full `FLASH_ATTN_EXT` | 0 | **4717/4717 passed**, 3/3 backends |
| iter25-tier1-fa-test-g1 | full `FLASH_ATTN_EXT` | 1 | **4717/4717 passed**, 3/3 backends |
| iter25-tier1-d512-g0 | `hsv=512,nh=2,nr23=.4,1.,kv=512,nb=8` | 0 | **2/2 passed** (q8_0 + f16) |
| iter25-tier1-d512-g1 | same | 1 | **2/2 passed** (q8_0 + f16) |

Logs under `$BENCH_ROOT/results/runs/iter25-tier1-*/`.

## Static metadata (D=512 Q8_0/Q8_0, ncols=32 config)

| kernel | VGPR | spills | private | LDS | static instr | dot2 / pk_fma / WMMA |
|---|---:|---:|---:|---:|---:|---|
| baseline `flash_attn_tile<512,512,8,4,Q8_0,Q8_0>` | 167 | 0 | 0 B | 59,392 B | 12,999 | 2048 / 4096 / 0 |
| final gate=0 same symbol | 167 | 0 | 0 B | 59,392 B | 12,999 | 2048 / 4096 / 0 |
| final gate=1 `flash_attn_tile_q8_coalesced<512,512,8,4,Q8_0,Q8_0>` | 179 | 0 | 0 B | 59,392 B | 12,974 | 2048 / 4096 / 0 |

Gate-0 is byte-exact/codegen-exact to baseline. Gate=1 has no spills/private
memory and unchanged LDS/launch bounds; VGPR +12 does not cross the 4-wave/SIMD
occupancy budget (LDS-limited to 2 blocks/WGP = 4 warps/SIMD).

## Tier 2 — Stage-0 decisive op (Q8_0)

Shape: `hsk=512,hsv=512,nh=2,nr23=[4,1],kv=33280,nb=512,mask=1,sinks=0,max_bias=0.000000,logit_softcap=0.000000,prec=f32,type_K=q8_0,type_V=q8_0`.
Env arms all held `GGML_CUDA_MMVQ_FQ=2 LLAMA_IDX_K_RAW=1`, with
`GGML_CUDA_FA_TILE_Q8_COALESCED=0|1`. Each arm 6 runs, 279.17 GFLOP/run.
Interleaved order `off1,on1,on2,off2`:

| arm | gate | us/run | TFLOPS | speed vs paired off |
|---|---:|---:|---:|---:|
| iter25-stage0-q8-off1 | 0 | **170,610.00** | 1.64 | 1.000 |
| iter25-stage0-q8-on1 | 1 | **173,707.50** | 1.61 | 0.9822× (**+1.82 % slower**) |
| iter25-stage0-q8-on2 | 1 | **173,209.17** | 1.61 | 0.9779× (**+2.26 % slower**) |
| iter25-stage0-q8-off2 | 0 | **169,387.67** | 1.65 | 1.000 |

Paired mean off 169,998.84 us vs on 173,458.34 us: **0.9801× (~2.0 % slower)**.
No third reversed pair was run because both directions agree on gate-on being
slower (not near the +1.07× gate).

## F16 sibling control

Same shape, `type_K=f16,type_V=f16`, interleaved `off1,on1,on2,off2`:
`171,702.67 / 175,371.00 / 178,331.83 / 174,478.17` us/run (1.63/1.59/1.57/1.60
TF); gate-on also read ~2.2 % slower (off mean 173,090.42 vs on 176,851.42 us),
so the control was not flat to ≤1 % and indicates ~2 % op-run drift/noise. The
Q8 gate-on deficit is no better than this drift and is nowhere near the
required ≥1.07× improvement.

An optional `kv=8192,nb=512` q8_0 filter matched an unrelated unsupported
`hsk=192,hsv=192,nr23=[8,1]` case and produced no summary row (exit 2, not
retried); it is not evidence.

## Verdict / next move

**Reject/no production patch.** Stage-0 gate was ≥1.07× faster in both
interleaved directions; observed gate=1 is ~1.8–2.3 % slower (and F16 control
drifted ~2.2 %), so the coalesced-loader instruction/load hypothesis is
falsified on this shape. Stop before Tier 3/4/5: no KLD/PPL, no e2e, no
`patches/`/manifest entry. Worktree `llama-iter25` and branch
`iter25-q8-coalesced` discarded (raw runs retained). The D=512 non-config
routes are now exhausted by current evidence: iter21 WMMA rejected, iter24
config rows rejected, iter25 coalesced loader rejected, iter20 SWA mask bounds
sub-bar. Pivot away from Gemma deep-tile micro-tuning (owner direction:
multi-instance serving and/or other models), or reopen only with a materially
new architecture/lever.

Raw runs (`BENCH_ROOT=/var/home/fine/llama-swap/bench/direct`):
`results/runs/iter25-tier1-fa-test-g0`, `iter25-tier1-fa-test-g1`,
`iter25-tier1-d512-g0`, `iter25-tier1-d512-g1`,
`iter25-stage0-q8-{off1,on1,on2,off2}`, `iter25-stage0-f16-{off1,on1,on2,off2}`.
