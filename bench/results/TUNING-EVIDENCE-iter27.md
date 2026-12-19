# TUNING-EVIDENCE — iter27 (Stage-0 Nanbeige Q6_K forced-MMQ at ub512)

Status: **REJECTED at Tier 2 (Stage-0 decisive op)** — no production patch, no
KLD/PPL/e2e matrix, worktree/branch deleted, raw runs retained. Reviewer
accepted the probe diff for Stage-0 measurement only
(`bench/results/TUNING-VERDICT-iter27.md`; plan
`bench/results/TUNING-PLAN-iter27.md`).

Worktree measured: `/var/home/fine/llama-swap/bench/direct/src/llama-iter27`
(branch `iter27-q6k-mmq-ub512` from `98ab422e0`, later removed; diff archived
at `/tmp/opencode/iter27.diff`). Probe build `/tmp/opencode/iter27-build/bin`
(same test binary in `/tmp/opencode/iter27-dist/bin`):
- `test-backend-ops` SHA256
  `8cf3025f7b70ff77eda534c9fbf9ac1e4db171d3c154320bce934a37cdab826e`
- `llama-bench` SHA256
  `d0db270202ab44e39d1526d90e4b17bf4274bef4db1f6ae4049b095a5bd5170111`
- Gate: host-only default-off RDNA3.5 dense Q6_K env
  `GGML_CUDA_MMQ_RDNA35_Q6K_FORCE=0/1` in `mmq.cu`; all arms also carried
  `GGML_CUDA_MMVQ_FQ=2 LLAMA_IDX_K_RAW=1`.
- Tier 0: ancestry checks all true; 172 `.cu.o` identical; 10,340/10,340 device
  kernel metadata identical; target `mul_mat_q<Q6_K,128>` 211 VGPR/0 spills/
  2,742 instr/16 WMMA with zero normalized diffs after path remap; no new
  kernels/templates.

## Tier 1 — correctness (all pass, rc 0)

Via `bench/run.py op ... --test --dev ROCm0`, gate 0 and gate 1:

| tag | op / filter | rows | result |
|---|---|---:|---|
| `i27-t1-q6k-up-g0/g1` | `MUL_MAT`, `type_a=q6_K,type_b=f32,m=10752,n=512,k=3072` | 1 | `1/1 passed` each |
| `i27-t1-q6k-dn-g0/g1` | `MUL_MAT`, `type_a=q6_K,type_b=f32,m=3072,n=512,k=10752` | 1 | `1/1 passed` each |
| `i27-t1-q6k-id-g0/g1` | `MUL_MAT_ID`, `type_a=q6_K` | 12 | `12/12 passed` each; same 12 rows/order |
| `i27-t1-q8eval-g0/g1` | `MUL_MAT`, `type_a=q8_0,type_b=f32,m=32,n=509,k=2112` | 1 | `1/1 passed` each |

No trap/`NO_DEVICE_CODE`/fallback/warn/error lines. Test rows report `OK`
(no numeric error value). The two Q6_K eval fixtures had `n=512 > 256` and
reached the new gate; Q8_0 eval control used the existing `n=509` row because
no exact-shape Q8_0 eval sibling was added.

## Tier 2 — Stage-0 decisive op

Exact printed rows (one row per run, `33.82 GFLOP/run` for all four shapes):

- Q6_K up: `type_a=q6_K,type_b=f32,m=10752,n=512,k=3072,...`
- Q6_K down: `type_a=q6_K,type_b=f32,m=3072,n=512,k=10752,...`
- Q8_0 siblings: same m/n/k with `type_a=q8_0`.

Interleaved order `0,1,1,0,0,1,1,0` (two reversed blocks, four samples/arm);
all rc 0, logs under `$BENCH_ROOT/results/runs/i27-s0-*`; raw scratch
`/tmp/opencode/iter27-tester/`; sclk sampled every 0.25 s over active range
1038–2515 MHz (first run ramped from 1038; later windows ~1800–2113 mean).

### Q6_K up (m=10752,n=512,k=3072)

| gate | mean us/run (n=4) | sd | eff. TF |
|---:|---:|---:|---:|
| 0 | 10008.96 | 212.83 | 3.38 |
| 1 | **9084.92** | 193.16 | 3.72 |

Speedup gate1/gate0: overall mean **1.1017×**; block1 1.0894×, block2
1.1144×; adjacent-pair mean **1.1021×** (sd 0.0339, 95% CI 1.0482–1.1560).
Meets the ≥1.08× bar on this shape.

### Q6_K down (m=3072,n=512,k=10752)

| gate | mean us/run (n=4) | sd | eff. TF |
|---:|---:|---:|---:|
| 0 | **8258.45** | 186.70 | 4.10 |
| 1 | 9358.77 | 327.68 | 3.61 |

Speedup gate1/gate0: overall mean **0.8824×** (gate1 **+13.32 % slower**);
block1 0.8478×, block2 0.9186×; all 4/4 adjacent pairs <1.0×; paired mean
**0.8836×** (sd 0.0467, 95% CI 0.8093–0.9579). Fails the ≥1.08× bar decisively.

### Q8_0 controls

| shape | gate0 mean us | gate1 mean us | drift / speedup |
|---|---:|---:|---|
| up | 7009.65 (includes r1-g0 anomaly 9353.45; other 7 = 6005–6312) | 6144.26 | all-sample gate1/gate0 1.1408× (drift -12.35 %); block2 0.9997× (+0.03 %) |
| down | 6194.54 ± 33.70 | 6217.29 ± 51.12 | **+0.37 % drift** (≤1 %), paired 0.9964×, CI 0.9815–1.0113 |

The Q8_0 up r1-g0 outlier is recorded, not discarded; it fails the ≤1 % control
screen over all four samples, while block 2 is stable and Q8_0 down is stable.
The decisive stop is the Q6_K down loss, not the control anomaly.

**Stop condition:** require **both** Q6_K shapes ≥1.08× faster with Q8_0 drift
≤1 %. Q6_K down is 0.8836× (slower), so the pre-registered stop gate fails.
Stopped at Tier 2: no Tier 3 KLD/PPL, no Tier 4 e2e/trace, no Tier 5 patch.

## Verdict / interpretation / next move

**Reject/no production patch.** The existing RDNA3.5 Q6_K `ne11 <= 256` cutoff
is not simply too conservative at ub512: forcing MMQ helps the gate/up shape
(~+10 %), but the down shape (`m=3072,n=512,k=10752`) loses ~13 % because the
baseline dequant+F16 hipBLAS GEMM is much stronger when `k` is large. A blanket
forced-true threshold would regress half of the dense Q6_K matmuls, so it
cannot ship. A shape-conditioned heuristic could be a new hypothesis, but is
not improvised here and must not hardcode model/layer shapes.

- Worktree `llama-iter27` and branch `iter27-q6k-mmq-ub512` discarded; diff
  archive `/tmp/opencode/iter27.diff`; raw runs retained under
  `$BENCH_ROOT/results/runs/i27-*`.
- Next per HANDOFF ranking: long-context floor diagnostics — decode traces for
  Nanbeige q8_0/q5_1 (`nanbeige-q5-1-kv-decode`, promoted) and Groot BF16 decode
  conversion; then Inkling indexed-bias D128 attention spill, Inkling NVFP4 MoE
  MMQ, D256 WMMA spill mechanism.
