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
+14.8 % at 64K per `patches/manifest.tsv`), not the upstream `use_sparse`
gather. `src/llama-latest` contains no `sparse_prefill` (0 occurrences) and only
the gather, which measures −1.5 %. The two mechanisms must not be quoted
interchangeably.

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

**Hypothesis falsified.** At 64K, removing the conversion and the f16 scratch
changes nothing (−0.7 %). At 16K it is worth +2.4 %.

Reading: at 64K the FA kernel is **not byte-bound** — 2.5× the traffic at the
same time — so it is compute/occupancy-bound. At 16K, where FA is a small share,
it is partly byte-bound. Consequences:

- In-place dequant / "skip the f16 conversion" is **dead as a long-context
  lever**. It was already dead for the sparse gather (iter4); it is now also
  dead for the dense path at 64K. Keep it as a 16K-only idea (+2.4 %).
- Any 64K win must reduce **work or per-iteration overhead**, not bytes.

## 3. Where the 19 % sits

At 16K HIP is **+2.9 %** on Vulkan; at 64K it is −19.3 %. The only work that
scales with depth is attention (FA, the QSA indexer and the selection), so the
gap is in that block, and FA is ~50 % of the 64K pass.

Vulkan's own 8K profile (`results/logs/hip-perop/qwen-vk-8k.log`) reports
`FLASH_ATTN_EXT` prefill at **3.2–3.4 TF** for n_kv 6656…10240 with n_q=512.
HIP's FA over the 64K pass works out ≈1.9 TF by the same 4·D·n_kv·n_q·H
formula (177 318 µs, `§2` of the analysis) — **but with a different n_q**, so
this is an indication, not an attribution: fewer queries per K/V tile means
less reuse at equal bytes. A same-shape comparison (same n_q, same n_kv, one
profile each) is needed before calling the tile kernel inefficiency.

What is established: HIP's FA cost grows faster with n_kv than Vulkan's, and
the growth is not bytes (§2). No HIP split-K exists in `fattn*` (grep: none);
Vulkan has `pipeline_flash_attn_split_k_reduce` and a split-K heuristic. RDNA
tile config for DKQ=DV=256, 32 cols: 256 threads, occupancy 2, `nbatch_fa=32`,
`nbatch_K=64`.

## 4. Open decisions for iter8

1. **HIP FA long-KV efficiency** (analysis #1) — now has a measured floor:
   Vulkan 174.97 t/s at 64K, 3.9–4.1 TF in FA. Target: close 1.9 → 3.4 TF.
2. **RDNA sparse gate** (analysis #7) — still valid *because it cuts work*, not
   bytes: ~8× fewer rows at 64K after the ncols1=1 reuse penalty. Unproven on
   RDNA; the gather's instruction cost is the risk (iter4).
3. Byte-side work (in-place dequant, SoA gather) — **do not start for 64K**;
   §2 rules it out. Reconsider for 16K only.

Raw logs: `results/logs/hipvk-*`, `results/logs/hipkv-*`, `results/logs/vkkv-*`.
