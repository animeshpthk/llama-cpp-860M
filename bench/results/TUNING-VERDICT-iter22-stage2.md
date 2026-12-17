# TUNING-VERDICT — iter22 (Stage 2 final fix)

**Verdict: accept** — no blocking or should-fix findings.

Reviewed branch `iter22-fa-q8-fix` at `b7eb02a2a` on tag `igpu-20261217`
(`3bbb570ad9`), diff `git diff 3bbb570ad9..HEAD`, one file
(`ggml/src/ggml-cuda/fattn-common.cuh`):

- Dense `flash_attn_load_tile_dequant` template/body and dense q4_0/q8_0
  specializations match upstream `98c03e148c` exactly (source/semantic
  equivalence; gate-off dense path restored).
- Sparse q8_0 read moved to a separate `flash_attn_load_tile_dequant_sparse`
  specialization preserving patch-8 index-list/tail (`min(i, i_sup - 1)`,
  `max(...,0)`), OOB zeroing, dequantize offsets/arguments, and half2/float
  variants; `KV_indirection` requirement asserted.
- Host predicate, `GGML_CUDA_FA_SPARSE_QUANT_KV` gate, allocation logic and
  patch-8 tests unchanged; no unrelated edits.
- Candidate built cleanly (`rc=0`) at `/tmp/opencode/iter22-build-fix` /
  `/tmp/opencode/iter22-dist-fix` (dual HIP+Vulkan).

Reviewer did not run GPU/build/tests. Tester verification follows under the
compacted deadline matrix (`TUNING-EVIDENCE-iter22.md`).
