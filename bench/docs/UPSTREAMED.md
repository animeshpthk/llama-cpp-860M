# UPSTREAMED — merged PRs that carry our patch

| PR | title | merge commit | merged | by | our role | effect measured here | removed from this tree |
|---|---|---|---|---|---|---|---|
| #32741 | `CUDA/HIP: optimize the masking kernel for sparse tile fattn and tune for RDNA3/4 and CDNA1` | `9eb67f8fe` | 2026-12-18 18:43Z | Carl Philipp Klemm | none (carried on gfx1152 and measured; superseded our own sparse-MMA enablement) | 64K `pp512` 152 → 245 t/s (+61 %); 4K KLD max 4e-6, 8K PPL = dense, d0 unchanged | `hip-sparse-tile-rdna` patch deleted, manifest row removed; series 7 → 6 at 2026-12-19 upstream `075e6c75d9` rebase |
| #34421 | `vulkan: support the internal op ggml_internal_top_k_rows` | `0dd4d2268` | 2026-12-14 20:58Z | jeffbolznv | none (upstream superseded f0ld's sparse-prefill gist; we had validated and carried it on gfx1152) | prompt batches now read only the QSA selection through Vulkan K/V row lists; Qwen4 matrix parity | sparse-prefill patch deleted, manifest row removed; series 8 → 7 |
| #34371 | `vulkan: add dequant+transpose fast path for Q5_1/Q5_0/Q4_1/IQ4_NL KV cache` | `51071835c` | 2026-12-14 14:39Z | jeffbolznv | author, 2 commits, +129/−68 | +64–72 % prefill @64K (gfx1152); PPL identical (test totals differ by backend) | patch deleted, manifest row removed; series was 8 → 7 at merge |

Benchmark deltas quoted elsewhere as "versus upstream" shrink by construction once upstream contains a given patch; those rows are listed in the column above.
