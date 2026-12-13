# FA backend gap at 64K — HIP vs Vulkan, and the KV-type probe

Measured 2026-12-12, stock config (`platform_profile=balanced`, `dpm=auto`),
`UM=0`, `llama-bench -p 512 -n 0 -r 1 -ngl 999 -fa on -ctk/-ctv as listed`,
`-lm mmap -lzm on -ot per_layer_token_embd=CPU`. Qwen4 IQ4_XS.

Arms: **HIP** = `src/llama-hip-iter7/build-test` (`47800484c`, iter6+iter7);
**VK** = `src/llama-latest` stock `a48159cd9` (no fork patches).

## 1. 64K prefill, q8_0 KV

| arm | flag | t/s |
|---|---|---:|
| HIP | — | **146.65** |
| VK | sparse gather on (default) | 172.37 |
| VK | `GGML_VK_FA_SPARSE_DISABLE=1` | **174.97** |

Vulkan is **+19.3 %** over HIP at 64K. Disabling upstream's sparse row-gather
makes Vulkan **1.5 % faster**, so the gather is a small loss here — consistent
with iter4's finding that a row-indexed q8_0 gather is instruction-bound.

**Correction to `BOTTLENECK-ANALYSIS §10` item 7:** the "+13.7 % @64K Vulkan
sparse" used there is the fork's **sparse-prefill layout patch** (issue #33836,
+14.8 % at 64K per `patches/manifest.tsv`), not upstream's `use_sparse` row
gather (PR **#28105**, merged and present in stock `a48159cd9`). `src/llama-latest`
contains no `sparse_prefill` (0 occurrences), so the B/C arms above measure
#28105 only. The two mechanisms must not be quoted interchangeably.

**Second correction (gate threshold).** `kv_f16` is derived from `k_type_eff`,
and `k_type_eff = F16` whenever `use_dequant_kv` is on — which it is for q8_0 KV
with `n_q >= 64` (`ggml-vulkan.cpp:9734-9751`, `:9797`). So the gather gate is
`max(4096, 2*n_kv_max) = 4102`, **not** `16*n_kv_max = 32816`: the gather was
active at 16K as well, and the 16K Vulkan number above (254.66) is **sparse-on**.
A 16K `GGML_VK_FA_SPARSE_DISABLE=1` arm is still missing.

**#33836 requires f16-effective KV** (`k_type_eff == v_type_eff == F16`), which
q8_0 satisfies only through `use_dequant_kv`; it is a host-side *layout* gate
(large batch takes the GQA layout, one token's heads per workgroup), not the
gather itself.

## 2. KV type on HIP: is the whole-cache f16 conversion the gap?

The HIP tile path sets `need_f16_K/V = true`, so every layer/ubatch converts
the whole q8_0 cache to an f16 copy. Per row that is read 272 B + write 512 B +
read 512 B versus 512 B for f16 KV — ~2.5× the traffic.

| depth | KV | HIP t/s | VK t/s |
|---|---|---:|---:|
| 64K | q8_0 | 146.65 | 174.97 |
| 64K | **f16** | **145.56** | — |
| 16K | q8_0 | 261.93 | 254.66 |
| 16K | **f16** | **268.18** | — |

**Hypothesis falsified — but narrower than first reported.** At 64K, removing
the conversion and the f16 scratch changes nothing (−0.7 %). At 16K it is worth
+2.4 %.

Correction to the first reading of this test: **it does not test the byte
hypothesis.** HIP's FA reads f16 rows in *both* arms (the q8_0 arm converts to a
f16 scratch first), so the test only proves the **conversion pass is free**
(fully hidden). It says nothing about whether the FA read of 512 B/row is the
limit. The decisive byte test is on Vulkan, where q8_0 is read in place
(272 B/row) vs f16 (512 B/row) at the same shape — see §5.

Consequences:

- The whole-cache f16 conversion is **not** a lever (it is hidden), for 64K or
  16K.
- Whether in-place q8_0 dequant would help HIP is **still open** until §5 lands.

## 3. Where the 19 % sits: entirely in FA

16K (same command, same ubatch):

| | total | FA | non-FA |
|---|---:|---:|---:|
| HIP | 1.955 s | 0.430 s (10 × 43.0 ms, 3.2 TF) | 1.525 s |
| Vulkan | 2.011 s | 0.389 s (10 × 38.9 ms, 3.65 TF) | 1.622 s |

64K:

| | total | FA | non-FA |
|---|---:|---:|---:|
| HIP | 3.492 s | 1.773 s (10 × 177.3 ms, 3.1 TF) | **1.719 s** |
| Vulkan | 2.926 s | 1.219 s (10 × 121.9 ms, **4.55 TF**) | **1.707 s** |

**The non-FA work is identical at 64K (1.719 vs 1.707 s).** The whole 19.3 %
gap is FA: +0.554 s, which is 18.9 % of HIP's 3.492 s.

Both backends use matrix cores. HIP's executed kernel is
`flash_attn_ext_f16<256,256,8,8,...>` = the **MMA/WMMA** kernel
(`fattn-mma-f16.cuh:1846`), not `flash_attn_tile`; Vulkan uses `FA_COOPMAT1`.
So this is not SIMD-vs-matrix.

The efficiency trend differs: Vulkan's FA **rises** with depth (3.65 TF at 16K →
4.55 TF at 64K), HIP's is **flat** (3.2 → 3.1 TF). HIP's 64K FA sits at 57 % of
the 5.47 TF peak and ~52 % of the measured bandwidth roof.

Vulkan's FA split-K only engages when the base workgroup count is below
`2 × shader_core_count` (`ggml-vulkan.cpp:10032-10039`), which prefill does not
hit, so split-K is not the explanation for this shape.

## 4. Decisive byte test: bytes are not the limit

Vulkan 64K, gather disabled in both arms, same shape, one variable:

| KV | row size | FA / call | FA | e2e |
|---|---:|---:|---:|---:|
| q8_0 | 272 B in place | 117.1 ms | **4.73 TF** | 175.59 t/s |
| f16 | 512 B | 120.2 ms | **4.61 TF** | 174.94 t/s |

Almost **doubling the row size costs 2.5 %**. Vulkan's FA is not byte-bound; it
runs at 4.6–4.7 TF (86 % of the 5.47 TF peak) either way.

Combined with §2 (HIP is invariant to KV type through the f16 scratch), **bytes
are ruled out on both backends at 64K**. The whole 1.52× FA gap is
instruction/occupancy/staging efficiency in HIP's MMA FA kernel.

## 5. Open decisions for iter8

1. **HIP FA long-KV efficiency** (analysis #1) — the whole 64K gap, and now the
   only live candidate with a measured target: HIP 3.1 TF vs Vulkan 4.73 TF at
   the same shape, bytes ruled out (§4). Closing it is worth ~+17.5 % e2e at
   64K and ~+6.5 % at 16K. Develop on the 16K per-call number (43.0 ms →
   ~29 ms).
2. **RDNA sparse gate** (analysis #7) — cuts *work* (~8× rows at 64K after the
   ncols1=1 reuse penalty). Unproven on RDNA; the gather's instruction cost is
   the risk (iter4). Note the fork's #33836 result: upstream's gather is
   useless for QSA in the dense layout because the per-tile union of 32 token
   lists covers the cache; the *layout* (one token per workgroup, ncols1=1) is
   what creates the skip. HIP's sparse launch already pins ncols1=1.
3. Byte-side work (in-place dequant, SoA) — **open**, pending §4. §2 does not
   rule it out.

Raw logs: `results/logs/hipvk-*`, `results/logs/hipkv-*`, `results/logs/vkkv-*`.

## Status (2026-12-13)

- **§5.3 byte-side work: CLOSED, superseded by §4.** The byte hypothesis was
  tested on both backends and ruled out (Vulkan: doubling the row size costs
  2.5 %, 4.73 -> 4.61 TF; HIP: invariant to KV type through the f16 scratch).
  The "open, pending §4" wording above predates that test. Do not reopen it
  without a new measurement that contradicts §4.
- **§5.1 HIP FA long-KV efficiency: addressed by iter9**, which is PR #32741's
  sparse tile kernel (+50.7 % at 64K). The 3.1 TF vs 4.73 TF comparison above is
  the *dense* HIP kernel; it is not the current kernel at 64K.
- **§5.2 RDNA sparse gate: shipped** (same patch).
- What is genuinely still open from this document: a per-call HIP-vs-Vulkan FA
  comparison on the *sparse* kernels at 16K and 64K. The e2e numbers moved in
  HIP's favour after the GDN port (HIP 250.8 vs Vulkan 241.8 at 64K), but FA
  itself has not been re-measured since #32741 landed.
