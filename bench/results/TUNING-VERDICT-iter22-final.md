# TUNING-VERDICT — iter22 final (Gemma q8_0 decode regression / patch 8)

**Verdict: REJECT the Stage-3 split-TU fix; DROP patch 8
(`hip-fa-sparse-quant-kv.patch`) from the carried series.**

## Basis

- **Stage 1 full patch-8 revert (isolation):** Gemma HIP q8_0 `tg128 -r 5`
  matched upstream: 64K paired mean **−0.56 %**, 128K **0.00 %** (17.22/17.16
  vs 17.12/17.26). This is the clean accepted resolution of the regression.
- **Original patch 8:** Gemma q8_0 decode −3.96 % @64K and −9.07 % @128K vs
  upstream; f16 KV parity; shipped env gates off/on only ±0.5 %. Cause:
  enabling q8_0 `may_use_sparse` in tile dispatch changes dense q8_0 tile
  codegen/placement; dense loader source equality and host predicate were not
  the cause (Stage-2 fix still 6.45 % behind Stage-1; H1 isolating
  `may_use_sparse` restored 22.48 t/s).
- **Stage-3 split TU:** dense per-head-size TUs compile no sparse q8_0 kernel
  (reviewer symbol check), dense loader is upstream-exact; killed the 6.45 %
  loss at 64K (gate0 22.54, gate1 22.52/22.40 vs upstream 22.54/22.55);
  `FLASH_ATTN_EXT` 4560/4560 both gates; Qwen4 16K gate1 vs gate0
  **+3.38 % / +2.53 %** (mean +2.95 %). But Gemma 128K q8_0 order-reversed
  pairs failed acceptance: pair 1 A 16.67/17.52 vs B 17.51/17.60 (mean
  **+2.75 %** B), recheck A 17.10/17.10 vs B 17.21/17.51 (mean **+1.52 %**,
  order B **+2.40 %**). The pre-registered bar requires mean ≥ −2 % and no
  per-order >2 % deficit. Residual code-layout sensitivity persists at 128K
  where full attention dominates, so the extra TU complexity is not paid for.
- **Patch value:** patch 8 buys only ~1–3 % Qwen decode (measured +2.95 % at
  16K in this session) at the cost of 4–9 % Gemma dense HIP q8_0 decode in the
  shipped series; exactness/correctness do not offset a noncompliant speed arm.

## Next action

Remove patch 8 from `patches/series`, `patches/manifest.tsv`, `STACK.md`, and
the next `igpu` series/release; keep its measured evidence here and restore
the Stage-1 patch-8-reverted behavior for Gemma. Do not carry the split TU
experiment. Qwen 64K gate arms and final quality matrices were not run after
the decisive rejection. No upstream action.
