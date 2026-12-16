# TUNING-EVIDENCE — iter21 (rejected)

Binary/worktree: `/var/home/fine/llama-swap/bench/direct/src/llama-iter21`,
branch `iter21-wmma-512` at `27a387044` (base `89504443d`); reviewer accepted
source diff. Gate `GGML_CUDA_FA_WMMA_512=0` (control direct q8_0 tile) vs `=1`
(existing RDNA WMMA D=512 config + existing whole-cache q8_0→f16 conversion);
shipped gates on both arms (`GGML_CUDA_MMVQ_FQ=2
GGML_CUDA_FA_SPARSE_QUANT_KV=1 LLAMA_IDX_K_RAW=1`); `bench/run.py` only,
ROCm0, `gpu-first`/`performance`, no busy jobs.

## Correctness

`test-backend-ops -o FLASH_ATTN_EXT --test --dev ROCm0`: **4561/4561 passed**
both gate 0 and gate 1 (`iter21-fa-verify-{0,1}`, 15 new D=512 eval cases:
GQA 4/8/2, q8_0/F16/view, softcap, nb 1..1024 threshold sweep).

## Decisive op perf (`kv=33280,nb=512`, D=512 GQA4 q8_0, `us/run`)

Order off1/on1/on2/off2:

| tag | WMMA gate | us/run | TFLOPS |
|---|---:|---:|---:|
| `iter21-op-off1` | 0 | 171,632.33 | 1.63 |
| `iter21-op-on1` | 1 | 310,445.00 | 0.899 |
| `iter21-op-on2` | 1 | 317,287.75 | — |
| `iter21-op-off2` | 0 | 169,707.00 | — |

Means: off 170,669.67; on 313,866.38; **on is 1.839× → +83.9 % slower**
(pair1 +80.9 %, pair2 +87.0 %, both orders strongly negative). Backend OK,
no trap/fallback; gate-on timing is not the tile path. This matches prior-art
issue #30838's direction on RDNA4 (existing RDNA 512 config slower than tile).

## Verdict / cleanup

- Plan Tier 1 decisive gate failed: gate-on not faster; **reject/no-ship**
  (no KLD/PPL/Tier2 matrix needed per plan).
- Worktree `llama-iter21` and branch `iter21-wmma-512` deleted; raw runs
  `$BENCH_ROOT/results/runs/iter21-*` retained.
- Next target: CHECKLIST shallow Q4_0 `mul_mat_q` ubatch sensitivity (and
  fallback direct D=512 Q8_0 tile config only via a fresh plan).
- Overnight directive continues in `bench/results/OVERNIGHT-PLAN-2026-12-16.md`.
