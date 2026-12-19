# TUNING-EVIDENCE — iter26 (Stage-0 D128 GQA6 FlashAttention width probe)

Status: **REJECTED at Tier 2 (Stage-0 decisive op)** — no production patch, no
KLD/PPL/e2e matrix, probe worktree/branch deleted, raw runs retained. Reviewer
accepted the probe diff for Stage-0 measurement only
(`bench/results/TUNING-VERDICT-iter26.md`; plan
`bench/results/TUNING-PLAN-iter26.md`).

Worktree reviewed/measured: `/var/home/fine/llama-swap/bench/direct/src/llama-iter26`
(branch `iter26-fa-d128-width` from `98ab422e0`, later removed).
Probe `test-backend-ops` SHA256
`53cecd3020cc97ff3c7d366aec696891f8edcfe27a52a16213554a77514931ea`;
`run.py` summary `sha` column records source commit `98ab422e0df4+dirty`.
Gate: generic host-only RDNA3.5 env `GGML_CUDA_FA_RDNA35_D128_CFG=0/1/2/3`
(0 default/off baseline; 1 = already-compiled `<128,128,16,2>` 32-col MMA;
2 = `<128,128,8,2>` 16-col MMA; 3 = dense tile fallback). No new kernels,
templates, config rows, or model constants. Off-path normalized static
comparison: 0 target-kernel instruction differences, no device symbol changes
(path-only `__hip_cuid`/`__FILE__` differences explained by controlled
`-fmacro-prefix-map` reproduction).

## Tier 1 — correctness (all pass)

Via `bench/run.py op ... FLASH_ATTN_EXT --test --dev ROCm0`, rc 0:

| tag | shape/filter | gates | result |
|---|---|---:|---:|
| iter26-full2-g0..3 | full `FLASH_ATTN_EXT` | 0,1,2,3 | **4717/4717 passed**, 3/3 backends each |
| iter26-fa-test-elig-g0..3 | `hsk=128,hsv=128,nh=8,nr23=.6,1.,kv=512,nb=32` (eligible GQA6; f16 + q8_0) | 0,1,2,3 | **2/2 passed** each |
| iter26-inelig2-g0..3 | indexed-bias / kv_rows / softcap / D256 max_bias | 0,1,2,3 | **4/4 passed** each |
| iter26-fa-test-invalid-999/abc | eligible fixture, invalid env values | — | **2/2 passed** each |

No `FAIL`/`ERROR`/trap/`NO_DEVICE_CODE`/fallback matches in any run log.
The earlier `nb=8` eval fixture was ineligible (`Q->ne[1] <= 32/ncols2=16`) and
was replaced with `nb=32` after review; logs listed here are the rerun on the
corrected binary above.

## Tier 2 — Stage-0 decisive op

Shape (exact printed row in every log, one row per run):
`FLASH_ATTN_EXT(hsk=128,hsv=128,nh=8,nr23=[6,1],kv=33280,nb=512,mask=1,sinks=0,max_bias=0.000000,logit_softcap=0.000000,prec=f32,type_K=q8_0,type_V=q8_0,permute=[0,1,2,3],kv_view=1,v_is_view_of_k=0,n_kv_max=0,q_head_padding=0,mask_heads=1,mask_padded=0)`
and the same with `type_K=f16,type_V=f16`. Both report `418.76 GFLOP/run`
(exact `4 * 48 * 512 * 33280 * 128 = 418,759,311,360` FLOP).

Interleaved order `0,1,2,3,3,2,1,0` twice (two blocks; block 2 added because
block-1 direction differences exceeded 1% on f16 g1/g3 and q8 g3, though no arm
was near the stop bar). All arms rc 0; logs under
`$BENCH_ROOT/results/runs/iter26-s0-{q8,f16}-a{1..16}-g*`; all 32 logs have one
target row and no warn/error/busy/trap/fatal/fail matches.

| KV | gate | mean us/run (n=4) | sd | effective TF | vs gate 0 |
|---|---:|---:|---:|---:|---:|
| q8_0 | 0 | **147,192.39** | 874.27 | 2.845 | 1.000 |
| q8_0 | 1 | 183,823.00 | 931.26 | 2.278 | **1.249× slower** |
| q8_0 | 2 | 330,188.75 | 1,203.21 | 1.268 | **2.243× slower** |
| q8_0 | 3 | 275,587.00 | 3,933.14 | 1.520 | **1.872× slower** |
| f16 | 0 | **139,591.50** | 544.08 | 3.000 | 1.000 |
| f16 | 1 | 176,042.00 | 1,723.66 | 2.379 | 1.261× slower |
| f16 | 2 | 319,834.12 | 897.02 | 1.309 | 2.291× slower |
| f16 | 3 | 261,882.69 | 1,109.91 | 1.599 | 1.876× slower |

Both-direction ratios (gate0/arm; >1 means arm faster): q8_0 g1
0.798–0.805 / 0.8007 mean; g2 0.444–0.448 / 0.4458; g3 0.522–0.547 / 0.5341.
F16 same ordering and magnitude (g1 0.793, g2 0.436, g3 0.533). Gate-0 drift
max/min: q8 **1.26%**, f16 **0.90%**; F16/q8 consistency confirms the
regression direction. `run.py op` does not record sclk (`sclk=""`);
supplementary sysfs sampling showed clocks spanning ~0.6–2.6 GHz and ramping
within short ~3 s arms (no busy/thermal warnings).

**Stop condition:** require one arm **>= 1.08× faster** than gate 0 in both
interleaved directions on the q8_0 sibling (with F16 consistent). Best arm
(gate 1) is **0.801×** (1.249× slower); gate 2 is 0.446×; gate 3 is 0.534×.
No arm meets the bar in either direction. Stop before Tier 3/4/5: no KLD/PPL,
no e2e, no patch/manifest/series update.

## Verdict / interpretation / next move

**Reject/no production patch.** Reducing `ncols1` to the already-compiled
13/8-spill (`16,2`) or 0-spill (`8,2`) MMA variants, or selecting the
spill-free tile sibling, is much slower on the D128 GQA6 prefill op. The
spill-removal hypothesis is falsified: the baseline 70/18-spill kernel's width
advantage/overhead balance dominates; narrower widths have 2×/4× blocks and
higher per-column instruction overhead, and tile uses scalar dot2/pk_fma
without WMMA. No below-bar exception applies (no bit-exact removed-work or
capacity return; tile Q8_0/Q8_0 scratch change is not on the mixed q8_0/q5_1
production path).

- Worktree `llama-iter26` and branch `iter26-fa-d128-width` discarded; raw runs
  retained under `$BENCH_ROOT/results/runs/iter26-*`.
- Raw tester evidence: `/tmp/opencode/iter26-stage0-raw.txt`,
  `iter26-stage0-sclk*.log`, `iter26-stage0-logcheck.txt`; correctness logs
  `iter26-full2-g0..3`, `iter26-fa-test-elig-g0..3`, `iter26-inelig2-g0..3`.
- Next candidate per Phase 3 ranking: **Nanbeige Q6_K forced-MMQ at ub512**
  (`Cijk` 62.9% d0 / ~40% d16k; `ggml_cuda_should_use_mmq` ne11<=256 at
  `mmq.cu:502`; ub256/128 slower; direct threshold probe needed). Inkling
  indexed-bias attention spill / NVFP4 MoE MMQ remain next after that.
