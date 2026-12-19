# TUNING-EVIDENCE — iter28 (GQA-grouped q8_0/q8_0 decode attention)

Status: **REJECTED at Tier 4 (e2e), no production patch.** Tier-1 correctness,
Tier-2 Stage-0 single-op perf, and Tier-3 numeric gate all passed; Tier-4
d16K same-binary order-reversed e2e regressed and the mechanism trace showed
the new GQA kernel slower than baseline. Stopped at d16K; no d64K/d128K e2e,
no prefill guard, no Tier-5 delivery. Probe worktree/branch deleted; raw runs
retained.

Worktree: `/var/home/fine/llama-swap/bench/direct/src/llama-iter28` (branch
`iter28-fa-vec-gqa-decode` from baseline `98ab422e0`, deleted after rejection;
diff archive `/tmp/opencode/iter28.diff`, status list
`/tmp/opencode/iter28-status.txt`). Candidate build `/tmp/opencode/iter28-build/bin`:
- `test-backend-ops` SHA256
  `8d7c13237f50746db696f4b60458ee4439f9f6ecff0fa854a3083e2376814253`
- `llama-bench` SHA256
  `8894aac9e17df5e2c501412925a6a0be7f5e3c2cd94a9a1f7bfb7f66b98795c7`
- `llama-perplexity` SHA256
  `b04f60c6d5c7b948c1798bd51186593f22b043a102b348ce297a994fba5a31de`
- Gate: default-off RDNA3.5 host env `GGML_CUDA_FA_GQA_VEC=0/1` in
  `fattn.cu`; new generic GQA-grouped vec kernel specialization
  `flash_attn_ext_vec_gqa<128,1,Q8_0,Q8_0,false,false,false>` in one new TU.
  All arms fixed shipped env `GGML_CUDA_MMVQ_FQ=2 LLAMA_IDX_K_RAW=1`; KV
  `q8_0/q8_0`.
- Tier-0: 173 HIP objects (172 existing unchanged + 1 new TU); existing device
  metadata/symbol/function sets equal; new kernel 125 VGPR / 56 SGPR, 0/0
  spills, 0 private, 23,808 B LDS, 3,214 instr, occupancy 5 matching baseline
  vec (190/89 VGPR/SGPR, 0 spills, 1,280 B LDS, 2,412 instr). Reviewer accepted
  after fixture-filter revision (`TUNING-VERDICT-iter28.md`).

## Tier 1 — correctness: PASS

- Full `FLASH_ATTN_EXT --test --dev ROCm0`: **4720/4720 passed**, 3/3 backends
  at gate 0 and gate 1, row sets/logical results identical; no trap/
  `NO_DEVICE_CODE`/fallback/warnings.
- Targeted GQA6 nb=1 q8_0/q8_0 + F16/F16 filter
  `hsk=128,hsv=128,nh=8,nr23=.6,1.,kv=512,nb=1`: **2/2 passed** at both gates.
- Eval sibling filter `nr23=[(2|4|6|8),1]`: **5/5 passed** at both gates.
- Prefill ineligible GQA4 q8_0 kv=1024/2048 nb=32/64: **4/4 passed** at both
  gates; invalid `GGML_CUDA_FA_GQA_VEC=2` warns once and stays off.
- Logs: `$BENCH_ROOT/results/runs/i28-t1-*`; scratch
  `/tmp/opencode/iter28-tester/`.

## Tier 2 — Stage-0 single-op perf: PASS

Fixture tags in `tests/test-backend-ops/attention.cpp` (test-only subclass,
removable): `iter28_tag=1` GQA6 q8_0 kv=16384; `=2` GQA6 q8_0 kv=65536;
`=3` GQA4 q8_0 kv=16384 control; `=4` GQA8 q8_0 kv=16384 control; `=5` GQA6
F16/F16 kv=16384 ineligible-type control. Command pattern:
`bench/run.py op i28-s0-tag{N}-r{R}-g{g} "$B/test-backend-ops" FLASH_ATTN_EXT
--dev ROCm0 --case iter28_tag={N} --env ... GGML_CUDA_FA_GQA_VEC={g}`;
gate order `0,1,1,0,0,1,1,0`; raw rows `$BENCH_ROOT/results/runs/i28-s0-*`,
scratch `stage0-raw.jsonl`, `stage0-analysis.txt`, `tier2-manifest.tsv`.

| tag / shape | gate0 mean us/run | gate1 mean us/run | speedup | paired 95% CI |
|---|---:|---:|---:|---|
| 1 GQA6 q8_0 kv=16384 | 1791.05 ± 22.86 | 1549.78 ± 22.43 | **1.1557×** | 1.1193–1.1925 |
| 2 GQA6 q8_0 kv=65536 | 11182.61 ± 76.37 | 6291.47 ± 8.50 | **1.7774×** | 1.7603–1.7945 |
| 3 GQA4 q8_0 kv=16384 control | 479.59 ± 8.41 | 482.78 ± 3.94 | 0.9934× | drift +0.665% |
| 4 GQA8 q8_0 kv=16384 control | 540.68 ± 7.18 | 541.74 ± 7.51 | 0.9981× | drift +0.195% |
| 5 GQA6 F16 kv=16384 control | 4060.70 ± 47.95 | 4092.38 ± 19.98 | 0.9923× | drift +0.780% |

Both decisive shapes and all directions >=1.08×; controls within 1% drift.
(One F16 control run had a recorded longer-duration/run-count anomaly; kept in
means, drift still within screen.)

## Tier 3 — numeric gate: PASS (same-binary control floor)

Commands in `$BENCH_ROOT/results/runs/i28-kld-*` and `i28-ppl-12k-*`; fixed
shipped env, KV q8_0/q8_0:

| test | gate0 vs gate1 result |
|---|---|
| decode-exercising KLD `--ctx 4096 --chunks 1 --batch 512 --ub 1` (`i28-kld-dec4096`) | mean `0.000000 ± 0.000000`, median 0, 99.0% `0.000037`, 99.9% `0.000050`, max `0.000059`, top-p 100.000%; PPL `51.920041` / `51.178522`; **byte-identical** to gate0-vs-gate0 null `i28-kld-null4096` |
| prefill off-path guard `--ctx 512 --chunks 4 --ub 512` (`i28-kld-prefill512`) | mean `0.000000`, median 0, 99.9%/max `0.000049`, top-p 100.000%, PPL `32.125175` / `31.623680` |
| decode PPL guard `--ctx 12288 --chunks 1 --ub 1` (`i28-ppl-12k-off/on`) | identical `[1]43.2350,` and `Final estimate: PPL = 43.2350 +/- 2.29650`; timestamp-stripped logs diff rc 0 |

No drift above same-binary control; no numeric rejection.

## Tier 4 — e2e and mechanism: FAIL at d16384

`b abs` tg128 `-r 5`, shared KV q8_0/q8_0, fixed env, GTT trace, order
`off1,on1,on2,off2`; tags `i28-e2e-d{0,16384}-r1..4-g{0,1}`:

| depth | gate0 mean t/s | gate1 mean t/s | paired deltas (both directions) | paired mean |
|---:|---:|---:|---|---:|
| 0 | 14.63 | 14.63 | `+0.96%`, `-0.95%` | +0.00% (non-regression ok) |
| 16384 | 7.30 | 7.21 | `-0.97%`, `-1.35%` | **-1.16%** |

- Required e2e bar at16K: paired mean >=+2% with both directions positive;
  actual -1.16% both negative → fail.
- GTT at16K base/peak/tail roughly `291.9/5575.9/5565.6` MiB gate0 vs
  `350.9/5576.4/5504.5` gate1; no regression.
- Mechanism trace at d16384 (both gates, `run.py p --no-bins`, decode-only
  last-128 marker intervals using `trace_bins.py --marker k_bin_bcast --decode
  --steps 128`; logs `i28-tr-d16384-g0/g1`):
  - Same 113,163 kernels / 128 bins / 5,588 attention calls and same
    `flash_attn_combine_results<128>` calls; gate1 launches the new
    `flash_attn_ext_vec_gqa<...>` symbol (not baseline vec), no new
    conversion/dequant/fallback kernels.
  - Attention decode time: gate0 `8593.8 ms` (67.14 ms/tok, 50.5% of kept) vs
    gate1 `9056.9 ms` (70.76 ms/tok, 51.5%) — **+5.39% slower** in the real
    model trace, opposite the Stage-0 microbenchmark.
  - Matvec time unchanged (`7969.8` vs `7967.1 ms`, -0.03%, both at weight
    roof); total kernel time `132.99 → 137.35 ms/tok` (+3.28%); elemwise/other
    ~1% each. Trace total differs from baseline diagnostic 129.38 ms/tok by
    +2.8%/+6.2% (<10% invariant).
- **Stop:** per plan, stop after trace shows regression; **not run**:
  d64K/d128K e2e (and 128K GTT headroom check), order-reversed prefill
  `pp2048@d16K` guard, Tier-5 patch/commit.

## Verdict / interpretation / next move

**Reject/no production patch.** The GQA-grouped vec kernel is bit-exact and
won the synthetic `FLASH_ATTN_EXT` microbenchmark at both 16K (1.156×) and
64K (1.777×), but **the Stage-0 microbenchmark did not transfer to the real
model decode trace**: on the actual Nanbeige d16K decode path the new kernel
was 5.39% slower, producing a -1.16% e2e regression. This is a direct
falsification of the grouped-vec hypothesis for this shape/model; do not retune
thresholds/config or switch to a tile/MMA path in this branch. Stage-0
single-op numbers are necessary but not sufficient for attention kernel
changes; Tier-4 trace/e2e remains mandatory.

- Worktree `llama-iter28` and branch `iter28-fa-vec-gqa-decode` deleted; raw
  runs `i28-*` and `/tmp/opencode/iter28.diff` retained; tester scratch
  `/tmp/opencode/iter28-tester/`.
- Checklist: close/remove `nanbeige-gqa6-decode-attn`. Given the owner's
  catalogue plan (Nanbeige/Groot likely deleted; fast tier Qwen4/Cascade
  watch; Glimmer/Gemma), do not reopen Nanbeige attention or ship iter28; also
  park `native-q5-1-fa-vec` and `groot-bf16-kv-decode-trace` unless those
  models are retained.
- Candidate watchlist (not part of iter28): Cascade-3 30B-A3B needs official
  GGUF/measurement; Muse Glimmer 1.5 needs actual GGUF/GTT benchmark; Mistral
  5 Nano 95B-A7B is impractical on 22 GiB GTT/30 GiB RAM.
