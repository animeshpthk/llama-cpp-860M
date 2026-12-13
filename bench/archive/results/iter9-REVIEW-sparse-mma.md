# iter9 review — sparse MMA enablement (private notes)

Diff under review: `ggml/src/ggml-cuda/fattn.cu`, `ggml_cuda_flash_attn_ext_mma_f16_shall_use_sparse`
(env-gated `GGML_HIP_FA_SPARSE_MMA`). Reviewed against `skills/code-review/SKILL.md`
(scope, security, ggml/backend, general) plus the prior-review step.

## Blocking before this becomes a patch

1. **Debug logging in a dispatch path.** `fprintf(stderr, ...)` runs once per
   dispatch. Backend checklist says strip it. Keep it only in the experiment
   tree, or move it behind `GGML_LOG_DEBUG` and reconsider whether it is wanted
   at all.
2. **Stray file + co-mingled experiment.** `ggml/src/ggml-cuda/fattn-mma-f16.cuh.pristine`
   is untracked, and the same file already carries the iter8 knobs
   (`GGML_HIP_FA_FORCE_TILE`, `GGML_HIP_FA_SPARSE_RDNA`, tile-gate printf).
   The patch must contain only the sparse-MMA hunk.
3. **Arch scope is wider than the evidence.** `amd_wmma_available` covers RDNA3
   discrete (gfx1100/1102) and RDNA4. The MMA sparse path is measured only on
   gfx1152 here. Either narrow to RDNA3_5 or produce data for the others;
   #32741 measured the RDNA3 dense regression that this class of change causes.
4. **Decode changes too.** The predicate is shared with the single-query gather
   (`fattn.cu:824`). No decode number yet.
5. **No new test case.** The suite hits the sparse MMA path exactly once in
   4532 cases (`n_kv=4096, n_kv_max=512, ne1=64, ncols1/2=8/8`). The existing
   qwen4-shaped sparse cases use GQA 12, which does not map to `ncols2=8`, so
   they never reach this kernel. Two prompt-shaped cases were added locally
   (gqa 8, 256/256, nb=512, kv=8192, budget 512, f16 and q8_0).
6. **The KLD gate did not cover the change.** `-c 512 --chunks 4` reaches
   `n_kv = 2048`, below the 4096 floor in `shall_use_sparse`, so the dense and
   sparse arms were the same code path. Only the 8K PPL exercised it.

## Evidence still missing

- A KLD at a depth where the sparse path fires (8K KLD is memory-borderline on
  this host; the 4K floor makes a 512-token KLD useless).
- A speed sweep 8K/16K/32K dense vs sparse, not only 64K. The `2*n_kv_max` ratio
  is NVIDIA/CDNA-tuned; with a 2051-cell budget it starts firing at ~4K, where
  compaction cost may not be paid back.
- Run-to-run variance of the 8K PPL (1.8425 vs 1.8386). MoE routing makes this
  estimator jumpy; two runs per arm are needed before calling it equal.

## Prior art / coordination (from the prior-review step)

- **#32741** (IMbackK, open): enables and tunes the sparse path in the *tile*
  kernel for RDNA2/3/4. Same goal, different kernel. It also optimizes
  `flash_attn_mask_to_sparse_indices`, which this patch calls, so the two are
  potentially additive and should be measured together.
- **#33992** (pepijndevos, open): `kv_rows` MMA FA on RDNA3/4, the row-list
  route. Complementary: with q8_0 KV the row-list probe fails, which is why the
  mask route fires for Qwen4.
- **#34480** (open): CUDA row-sparse for memory, not a duplicate.
- Upstream first-time-contributor rule allows one open PR; #34371 is open.

## Design note

For upstream the gate should not be env-only: `amd_wmma_available(cc)` belongs in
the arch test next to `amd_mfma_available(cc)`, with the shape check left to
`may_use_sparse`. The env switch is a fork affordance, not the final form.
