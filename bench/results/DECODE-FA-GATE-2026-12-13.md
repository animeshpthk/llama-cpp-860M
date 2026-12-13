# Decode collapsed on HIP because q8_0 KV fell back to dense attention

Question: why did `tg128` on HIP fall from 18.2 t/s at 8K to 8.6 at 64K while
Vulkan held 19-21? Answer: the sparse tile kernel is gated off for quantized
K/V when the GQA ratio is below 12, so a q8_0 decode ran the dense vector
kernel over all `n_kv` rows. On gfx1152 that gate is wrong; lowering it for
RDNA3.5 fixes the collapse (64K decode **8.58 → 18.32 t/s**).

Measured 2026-12-13, `gpu-first` profile, base `d6affb538` + 6 patches (head
`582c70551`), Qwen4-35B-A3B IQ4_XS, q8_0 KV, `bench/run.py`.

## What the traces show

`run.py p decprof <bin> <depth> --tg 16 --dev ROCm0` (kernel rows cut at the 10
indexer calls per graph, last 16 bins = the `tg` steps), and
`b abs ... --pp 0 --tg 16 --dev Vulkan0 --env GGML_VK_PERF_LOGGER=1` parsed by
`tools/vk_perf.py`.

| decode, 8K → 16K | FA kernel | us/call | calls/token | FA ms/token | token ms |
|---|---|---:|---:|---:|---:|
| HIP, q8_0 KV | `flash_attn_ext_vec<256,1,q8_0,q8_0>` | 767 → 1492 | 10 | 7.7 → 14.9 | 50.9 → 57.7 |
| Vulkan, q8_0 KV | `FLASH_ATTN_EXT` | 173 → 272 | 10 | 1.7 → 2.7 | 46.6 → 48.2 |
| HIP, **f16 KV** | `flash_attn_tile<256,256,1,8>` | 68.5 | 10 | 0.69 | 43.2 |

Every other kernel class is flat with depth (`matmul` 601 → 603 ms over 16
tokens, `gdn` 26 → 26). The whole 8K → 16K delta is attention: +116 of +130 ms.

The row that names the mechanism is the f16 one. With f16 KV the HIP decode
switches to the compact sparse tile, which reads only the selected rows, and
attention becomes 21x cheaper. With q8_0 KV it never gets that kernel.

## Why q8_0 takes the dense path

`ggml_cuda_get_best_fattn_kernel` asks the tile to convert the whole quantized
cache to f16, so before using it for a quantized decode it requires a large GQA
ratio (`#32741`'s `fattn.cu`):

```
(!quantized_kv || Q->ne[1] > 2 || (gqa_ratio >= 12 && fast_convert))
```

The threshold was tuned on gfx908, gfx1100 and gfx1201. This model is GQA 8
(16 query heads / 2 KV heads), so a one-token q8_0 decode stays on the vector
kernel. That kernel assigns one workgroup per query head (`K += s12*(head /
gqa_ratio)`), re-reading the shared K/V rows 8x, and its cost is linear in
`n_kv`: 767 us at 8K, 1492 at 16K, and ~6 ms extrapolated at 64K. The trace
geometry is `grid (32, 28, 16)` at both depths.

The whole-cache conversion the gate is avoiding is cheap here: 10 layers x
16K rows x 512 B is ~80 MB/token, about 1 ms against the ~14 ms the dense
kernel costs.

## The fix and the A/B

`hip-fa-decode-tile-rdna35.patch` (7th in the series) lowers the quantized
decode threshold to GQA 8 on RDNA3.5 only. `GGML_CUDA_FA_TILE_DECODE=<n>`
overrides the GQA threshold on that part, so both arms run in one binary
(`12` reproduces the old choice). `run.py b abs <tag> <bin> <depth> --pp 0
--tg 128 --dev ROCm0 --reps 5 --env GGML_CUDA_FA_TILE_DECODE=<n>`:

| `tg128` | control, vec (`=12`) | sparse tile (`=8`) | delta |
|---|---:|---:|---:|
| 8K | 18.22 ± 0.08 | **20.33 ± 0.22** | +11.6 % |
| 16K | 15.78 ± 0.12 | **20.03 ± 0.19** | +26.9 % |
| 64K | 8.58 ± 0.01 | **18.32 ± 0.06** | +113.5 % |

(Run tag `fatile`, binary `14c8f565c`.)

The 16K traces with the gate lowered (tag `dectile`) show `flash_attn_tile` at
71.6 us/call and 45.7 ms/token, against 1396 us/call and 58.0 ms/token for the
`flash_attn_ext_vec` control. Per-call trace times drift ~10 % between runs; the
kernel identity and the ratio are stable. The 64K number is now in the same
class as Vulkan's 19.2.

Prefill is untouched by construction (`Q->ne[1] <= 2` is the only branch
changed) and by measurement: `pp2048` 16K is 294.79 ± 0.16 (control) vs
295.68 ± 0.65 (tile), inside sd.

## Quality

The 512-token KLD gate runs prefill-shaped batches, so it cannot see a kernel
that is chosen only when `n_tokens == 1`. The decode path is gated instead by a
decode-shaped PPL: `run.py ppl <tag> <llama-perplexity> --ctx 12288 --chunks 1
--ub 1 --dev ROCm0 --env GGML_CUDA_FA_TILE_DECODE=<n>`, where `-ub 1` decodes
every token and the last 4096 tokens run with `n_kv >= 8192` (the tile is
active only above 8192).

| 12K decode PPL, `-ub 1` | control, vec | sparse tile |
|---|---:|---:|
| PPL | 4.7780 ± 0.1473 | **4.7672 ± 0.1467** |

The tile arm is 0.23 % lower, i.e. the more accurate of the two: it dequantizes
K/V to f16, while the vector kernel dots a q8_1 query against q8_0 keys. This
is not a regression to trade, and the same tile kernel already serves
long-context prefill with q8_0 KV.

## Remaining decode gap

After the fix HIP decode is within a consistent 4-5 % of Vulkan at every depth
(8K 20.33 vs 21.28, 16K 20.03 vs 20.92, 64K 18.32 vs 19.18), instead of 15 % at
8K and 55 % at 64K. The residual is the intrinsic vector-kernel gap and the
non-attention kernels, which is checklist section 3 work, not a depth defect.
