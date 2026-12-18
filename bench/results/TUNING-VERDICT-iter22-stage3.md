# TUNING-VERDICT — iter22 (Stage 3 split sparse TU)

**Verdict: accept** — no blocking or should-fix code findings.

Branch `iter22-fa-q8-split` at `fba80afb7` (worktree
`/var/home/fine/gitclones/llama-iter22-split`; parent `9a489776f`; diff from
tag `3bbb570ad9` is accumulated Stage 2 + H1 + split). Dual build `rc=0` at
`/tmp/opencode/iter22-build-split`, packaged `/tmp/opencode/iter22-dist-split`.

Reviewer verified from build objects (`compile_commands.json`, `build.ninja`,
`.ninja_log`, symbol tables) because its external-directory allowlist did not
include the worktree; author-side source glance covered the diff:
- New top-level `ggml/src/ggml-cuda/fattn-tile-sparse-quant.cu` is picked up
  by the HIP CMake glob and instantiates only q8_0 `flash_attn_tile` kernels
  with `use_sparse=true` (head sizes 64/96/128/192x128/256/320x256/512/576x512;
  expected ncols2 sets) — no dense `use_sparse=false` or F16/Q4_0 kernels.
- All eight dense `fattn-tile-instance-q8_0-q8_0-dkq*-dv*.cu.o` objects contain
  only dense `use_sparse=false` kernels, no sparse instantiation;
  `fattn-tile.cu.o` contains no `flash_attn_tile` kernels and references the
  separate sparse launcher.
- Gate predicate `ggml_cuda_flash_attn_ext_tile_sparse_quant` remains cached,
  default off, mirrors the old conditions (decode Q<=2, q8/q8 compiled,
  block-aligned, no indexed bias, ncols2/GQA, config fallback, logit softcap 0,
  `shall_use_sparse`); `GGML_CUDA_FA_SPARSE_QUANT_KV` symbols/wiring present.
- Dense loader is upstream-exact; host predicate, `get_alloc_size` OR, and
  patch-8 test cases remain; generic, env-gated, non-HIP guarded.

Measurements follow in `TUNING-EVIDENCE-iter22.md`.
