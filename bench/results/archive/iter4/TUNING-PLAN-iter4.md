# TUNING-PLAN-iter4 - FA prefill: gather the quantized KV directly

Iteration 4, one change, `src/llama-tune4` (`vk/tune4`), base `igpu` (`63dea6ee9`).

## Target, path today

Shape (fixed by the model, never hardcoded by the change): qwen4exp, HSK=HSV=256, 16 q / 2 KV heads (GQA 8), N=512, q8_0 K/V, sparse mask hint n_sel=2051, 10 full-attention layers, gfx1152 (8 CU, UMA, subgroup 64, 64 KiB LDS, coopmat1).

What runs (code plus per-call times; the tester's attribution confirms it):

- the model passes the n_kv-wide sparse mask with hint n_kv_max = n_sel = 2051;
- `sparse_prefill` fires, the tile is retuned for gqa_group=8: coopmat1, Br=16, Bc=64, row_split=4, subgroup 64, wg=256, no flip;
- `use_dequant_kv` is true (q8_0, dense cache view, N>=64), so every call first dequantizes the whole cache into an F16 scratch, then the FA gathers 2051 rows per token from that scratch.

## Current share / achieved / roofline

| depth | FA share | per call | per ubatch (10 layers) | gather bytes per layer |
|---|---:|---:|---:|---:|
| 8K  | 12.6% | 20.2 ms | 216 ms | dense, no gather |
| 16K | 19.9% | 37.7 ms | 377 ms | 2.15 GB (f16) |
| 64K | 24.5% | 41.7 ms | 417 ms | 2.15 GB (f16) |

Gather bytes = 512 tokens x 2 KV heads x 2051 keys x 1024 B (K+V f16). Achieved: 57 GB/s at 16K, 52 at 64K, against the 128 GB/s DRAM roofline; at the roofline the FA would be 168 ms/ubatch, so the gather is the binding constraint. Arithmetic: 34.4 GFLOP per layer-call (344 per ubatch) = 0.9 TF = 7% of the 12.3 TF FP16 peak; the logger's 3.76/5.86 TF is dense-equivalent over the whole cache (k->ne[1]) and must not be used.

Fingerprint: the per-call time is nearly depth independent on the sparse build (37.7 ms at 16K, 41.7 at 64K) and 66 ms at 64K on the dense build. That is the gather path, not the dense kernel, and the byte count is the lever.

## Change

Gather the quantized cache rows directly on the sparse path: do not build the F16 scratch when the op is a sparse gather over a quantized K/V.

The cm1 shader already does this: `USE_DECODE_K`/`FaTypeK` route each gathered row through `dequantize4()` (q8_0 supported) into the same LDS staging the WMMA reads, and the address math already divides the head/batch byte offset by `FaBlockBytesK`. No shader edit, no new pipeline variant, no spec-constant change. The tile is unchanged: `get_fa_tuning_params_coopmat1` returns Br=16/Bc=64/row_split=4 for F16 and q8_0 alike at n_rows=8 (flip needs F16 and n_rows>=64; q_in_regs needs n_rows>=64). Bytes per gathered row drop from 512 B to 272 B per tensor (q8_0 = 34/32 B/elem) and the scratch pass (~53 MB/call) disappears: 2.15 GB -> 1.14 GB, 1.9x.

Files: `ggml/src/ggml-vulkan/ggml-vulkan.cpp`, inside `ggml_vk_flash_attn` only: the `use_dequant_kv`/`k_type_eff` choice (~9738-9755), the sparse-hint gate (~9771-9796), `use_sparse`/`min_ratio` (~9814-9831). `tests/test-backend-ops.cpp`: one sparse-prefill FA case with q8_0 K/V at N=512.

Decision order, to keep the diff small:

1. read scale/max_bias/logit_softcap/n_kv_max before the KV-representation choice;
2. sparse_hint = op property (mask, n_kv_max>0, nem0==KV, N>8, no kv_rows, max_bias==0, logit_softcap==0, KV >= ratio*n_kv_max);
3. if sparse_hint && k_quant && v_quant && dense KV view -> `use_dequant_kv = false`;
4. let the sparse type gates accept f16/bf16 and the quantized raw types;
5. keep min_ratio=16 for the N==1 scalar gather (decode); the prefill gather uses the f16 ratio (2), because gqa_group rows share every gathered row.

Everything else stays: dense prefill keeps the scratch, decode keeps its gates, kv_rows keeps its compaction, `get_fa_tuning_params*` is untouched.

## Expected gain

Op-level: 22-26 ms/call at 16K (target 24, -35%; range -25..-45%) and 24-28 ms at 64K. Confidence medium: the 1.9x byte cut is certain, but 272 B rows may stream below 57 GB/s and the in-shader dequant adds a few percent of ALU.

End-to-end: +6..8% prefill at 16K, +7..9% at 64K, 128K no regression; confidence medium. Decode and 8K are outside the change (N<=8 and the 8K ratio both fail the sparse gate) and must stay flat.

## Numerical risk

Inert. The WMMA consumes f16 values with the same accumulation order (the compact pass and the ascending list are untouched); q8_0 -> f16 in the shader uses the same `d * qs` formula as the scratch kernel, so K/V tiles are bit-equal up to a possible 1-ulp f16 rounding difference. Expected KLD = same-binary control (mean 0, max 4.3e-5, top-p 100%); a 1-ulp difference is reordering-class and must stay far below the 0.0114 floor.

## Test matrix

- `llama-bench` pp512/tg128 at 8K/16K, two interleaved rounds, stock balanced, q8_0 KV (`run_tuning_evidence.sh TAG=iter4`).
- the same with `DEEP=1`: 64K/128K.
- KLD: same-binary control and base-vs-test, `-c 512 --chunks 4` (`kld_upstream.sh`).
- Deep sparse numeric check: full-vocab `--save-all-logits` at 16K is ~15.2 GiB (16384 x 248320 x 4 B) and does not fit with the ~19 GiB backbone in 30 GiB. Use PPL-only at `-c 16384 --chunks 1`, q8_0 (no `--save-all-logits`), base vs test. q8_0 is bit-identical, so the two PPL values must match; the ctx-512 KLD remains the full-vocab gate and the sparse FA cases cover the kernel. All KLD/PPL stages run under a 26G systemd scope so a failure kills the stage, not the tester.
- `test-backend-ops -o FLASH_ATTN_EXT`, all cases, including the new q8_0 case.
- `llama-server` `/health` startup smoke only; never benchmark through the server.
- runbook attribution stage on both arms; the planner reads the raw FLASH_ATTN_EXT per-call us at 16K/64K (the `10 x ... us` line), not GFLOPS.

## Accept criteria

1. FA op-level: 16K per call <= 30 ms and 64K <= 34 ms (target 24/26) at the same shape (512 x 16896 x 2 / 512 x 66048 x 2).
2. pp512: 8K and 16K no regression (each >= -1.0%), 16K target +5..8%.
3. pp512 64K >= +3% (target +6..9%); 128K >= -1%.
4. tg128 >= -1% at 16K and 64K.
5. KLD control-identical (mean 0, max <= 4.3e-5, top-p 100%); a 1-ulp element difference only at mean <= 1e-3 and max <= 1e-3 with reviewer sign-off. At or above 0.0114 = reject.
6. FLASH_ATTN_EXT: every case passes.
7. Generic key: sparse-hint op property + quantized K/V + dense cache view. No device name, no model constant, no per-shape table.

## Risks and fallbacks

- Rate: if 272 B rows stream well below 57 GB/s the op gain can fall under 20%; with no regression the change still clears 64K and is kept only if the e2e criteria hold. If 16K regresses, do not tune around it: implement -> plan. The stated fallback is the direct gather only at >= 16x reduction (64K+), which trades away the 16K criterion; that is a re-plan, not an improvised edit.
- Mis-route: the type-gate relaxation must only affect the sparse branch; the reviewer checks `use_dequant_kv` is still true for every non-sparse op.
- Shmem: the q8_0 gather stages dequantized tiles in the same LDS as f16 (`ggml_vk_flash_attn_coopmat_shmem_support` is type-independent for staging), so coopmat1 must still be selected; a scalar fallback shows as a regression.
- The sparse patch is local, not upstream: keep the dense-vs-sparse envelope (ratio gate value, list order) unchanged so the prior 64K evidence stays comparable.

## Next target

Dense `MUL_MAT q8_0` + `q5_K` path selection (12.1% + 11.1% at 16K, ~3.5 TF), then the MoE structural change (16.8% + 9.5%, plateaued on tiles). FA follow-up if this lands: the gather is still 1.5x the DRAM roofline, so the next lever is the access pattern (Bc/prefetch, sorted walk), not more byte reduction. 8K FA stays dense and is not a target while the sparse gate excludes it.

## Implementer contract

Files: `ggml/src/ggml-vulkan/ggml-vulkan.cpp` (the selection only) and `tests/test-backend-ops.cpp` (one case). No shader, no `ggml-vulkan-types.h`, no tuning-table or `get_fa_tuning_params*` edit.

Build:
```
cmake -S src/llama-tune4 -B src/llama-tune4/build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DGGML_VULKAN=ON -DGGML_NATIVE=ON \
  -DLLAMA_BUILD_SERVER=ON -DLLAMA_CURL=OFF
cmake --build src/llama-tune4/build --target \
  llama-bench llama-server llama-perplexity test-backend-ops -j16
```
Correctness: `src/llama-tune4/build/bin/test-backend-ops test -o FLASH_ATTN_EXT`.

Report: changed files, build rc, test rc, binary path, and the selected pipeline state for the target op (path/Br/Bc/type) so the reviewer can confirm the tile is unchanged and the type is q8_0.

Do not: benchmark, run the KLD, add env knobs or a second arm, add a device-name or model-shape check, change the sparse compact pass or the index order, change the dense/decode/kv_rows selection, commit or open a PR.
