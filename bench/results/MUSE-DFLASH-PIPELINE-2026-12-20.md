# Muse Glimmer 1.5 DFlash2 pipeline profile — no pipeline/cache patch (2026-12-20)

Status: **profile complete; no-go for a production DFlash cache/pipeline
patch; slot save/restore is correct and fast; probe removed; baseline source
and binaries unchanged.** 384K was not measured and remains a projection.
Raw evidence: `bench/results/TUNING-PLAN-iter30.md`,
`TUNING-EVIDENCE-iter30.md`, `TUNING-VERDICT-iter30.md`, runs
`$BENCH_ROOT/results/runs/iter30-*`, probe diff
`/tmp/opencode/iter30.diff`.

## Question

Where does Muse Glimmer 1.5 DFlash2's 2.32× shallow real-chat decode gain
come from: target verify, draft-feature injection, draft-block decode,
`llama_get_embeddings_nextn` synchronize/readback, host lattice/selector walk,
or server acceptance/checkpoint work? Are the stages or the lattice/readback
material enough for an exact cache/pipeline patch at shallow or deep context,
and does a saved Muse slot restore target + draft/spec state correctly?

## Probe, harness and controls

- **Temporary host-only probe** in worktree
  `/var/home/fine/llama-swap/bench/direct/src/llama-iter30` (branch
  `iter30-dflash-profile`, based on baseline `d830ee1d3`), env
  `LLAMA_DFLASH_PROFILE` default off/0, invalid warns once and acts off. No
  kernel, shader, model, or ggml change.
- **Harness** (`bench/run.py`, `bench/tools/server_profile.py`,
  `bench/README.md`): `server --spec-profile` (probe + lv4 stats into
  `spec-profile-*.json`), `--slot-dir/--slot-cycle` (shallow two-cycle and
  deep post-measure replay protocols + bad-file rejection),
  `--depth-prompt/--prompt-source`, and `--trace` (container `rocprofv3` with
  shared-filesystem Unix socket + host TCP relay, shallow-only guard).
- **Static build proof:** canonical dual build rc0; 174/174 common objects
  equal; 164/164 device metadata/symbols equal; 82/164 raw device `.text`
  literal + 82/82 controlled macro-prefix-map match = combined 164/164 device
  `.text` equal; 174/174 outer `.text`; `non_path_disasm_diffs=0`.
  Candidate launcher `llama-server` `3baf8b80...`, impl
  `libllama-server-impl.so` `19d8797c...`, `libggml-hip.so.1.3.0`
  `ff78ab66...`; baseline `llama-server` `3e67cae6...`, `libggml-hip`
  `1db9ef3d...` unchanged.
- **Quality controls (Tier 0, tester via `run.py`, gates fixed):**
  - Gemma Q4_K_XL KLD (`-c 512 --chunks 4 --ub 512`, q8_0/q8_0,
    `MMVQ_FQ=2 IDX_K_RAW=1`): baseline vs candidate probe off and on, plus
    same-binary off vs on — all mean KLD **-0.000000**, max **0.000038**,
    99.9% **0.000038**, top-p **100%**, PPL **2409.2726** both arms; base
    logits 534,790,132 B. (Qwen4 full-vocab KLD OOMs host; documented in the
    plan amendment. 12K stock PPL OOMs host and was replaced by the safe
    E4B `--ctx 4096 --ub 1 --chunks 1` decode-path control: `45.9449 ±
    3.84970` on probe off and on.)
  - Greedy Muse chat (`-c 393216`, Q4 mmproj, DFlash15, np1, tg32, reps3):
    baseline/off/on identical message digest
    `dd7957fe...`, `predicted_n=32`, `draft_n=41`, accepted28, `cache_n=0`;
    steady decode off `8.957/8.954` vs on `8.927/8.922` t/s (~-0.35%,
    probe overhead within noise/control floor); GTT peak on/base
    `22,105.3 MiB`.
  - Invalid env `LLAMA_DFLASH_PROFILE=abc`: rc0, warning once, **0** emitted
    `DFLASH_PROFILE req=` lines, parser probe absent. Trace dry run rc0.

## Shallow results (real-chat prompt, ctx 393216)

Interleaved same-binary arms (`np1 -tg 64 -reps 3`, probe on,
`MMVQ_FQ=2 IDX_K_RAW=1`):
no-draft `4.56±0.07/4.56±0.09`, DFlash7 `9.30±0.77/9.38±0.76`, DFlash15
`10.50±1.19/10.27±1.57` t/s (order no,d7,d15,d15,d7,no); prompt ~13.4 vs
27.4/30.5 t/s. GTT peaks no-draft 19,868.9 MiB, DFlash 22,074-22,105 MiB
(~783-814 MiB headroom).

**Steady probe stage wall (4 steady requests per arm, req>=13, ms; shares are
of generation wall = decode phase + draft + residual):**

| stage (probe wall) | DFlash7 | share | DFlash15 | share |
|---|---:|---:|---:|---:|
| target verify (`srv_decode_target_ms`) | 3522.6 | 85.3% | 2779.5 | 84.2% |
| decode feature call host (`srv_decode_feat_ms`) | 4.7 | 0.1% | 4.8 | 0.2% |
| draft total (`build+submit+sync+walk`) | 537.1 | 13.0% | 455.4 | 13.8% |
| — draft submit | 20.1 | — | 20.5 | — |
| — draft sync bracket (`get_embeddings_nextn`) | 516.8 | — | 434.7 | — |
| — build + walk | 0.13 | — | 0.12 | — |
| residual (accept/sampling/checkpoint/host) | 65.8 | 1.6% | 60.8 | 1.8% |
| generation wall | 4130.2 | 100% | 3300.5 | 100% |
| prompt phase wall | 2427.4 | — | 2417.3 | — |
| request total | 6557.6 | — | 5717.8 | — |

D7/D15 acceptance counts differ by request (e.g. D15 steady `54/124`,
`54/101`; D7 `51/74`, `50/86`); prompt phase is fixed per request, so its
share of total request wall is ~37-42%. Whole-request draft share is ~8%.

### Trace reconciliation (shallow DFlash15 and no-draft; tg32, r1)

Trace raw `server_profile.py trace` evidence is factual; **attribution below
is the manual source/timer reconciliation required by the plan**:

- Kernel audit: DFlash15 trace 15,750 events, 4,477.5 ms kernel total; six
  `softcap_f32` markers (one per target logits graph) form seven windows.
  Startup/warmup windows 0-1 (401.7/357.8 ms) are **not request work**;
  request windows total ~3,718 ms while JSONL prompt+eval=4,471 ms
  (kernel active excludes host gaps). The no-draft control trace (47,949
  events, 34 markers) has 32 per-token windows of 1,266 kernels / **180.1 ms**
  plus a 2,395 ms prompt window; it confirms the target-only kernel sequence
  and shows the 1.056 `kernel_total/log_total` warning is startup/warmup +
  host-gap mismatch, not a target/draft attribution.
- **Async probe caveat (important):** `srv_prompt_feat_ms` / decode feat
  timers wrap `common_speculative_process()`, whose `llama_process(ctx_dft)`
  is async. Target prompt batches with no output are not synchronized in
  `decode()`, so the next draft-context call can block waiting for pending
  target GPU work and absorb it. Raw trace-request probe values were
  `prompt_target=649.7 ms` / `prompt_feat=2478.6 ms` (feat 79.2%), which
  reverses the real attribution: trace shows target prompt graphs (three
  checkpoint-split batches of 146/38/4 tokens) account for ~2.55 s of
  kernel-active prompt work, while the DFlash injection graphs are ~29 ms
  total (~1.1% of prompt kernel active / <1% of prompt wall). Raw
  `prompt_feat_ms` is therefore not injection time at shallow or deep; do
  not use it as a stage share.
- **Shallow decode composition per verify round** (three traced rounds;
  mean of round kernel active; trace timing itself is perturbed, use for
  composition):
  - target verify graph ~312.5 ms: 417 `mul_mat_q_few_wmma<Q4_K,false>`
    calls (target layers plus final output projection, ~14.6 ms for the
    output lm-head), 52 `flash_attn_ext_f16<128,128,8,8>` calls, target
    layer-input extraction (`k_set_rows`) and norms.
  - DFlash feature injection graph ~3.6 ms: 11 Q4_K matmuls (fc + 5×(wk,wv))
    plus norms/rope/copies; no attention.
  - DFlash draft block ~49 ms (median 49.2, trace range 47-56): 36
    `mul_mat_q_few_wmma<Q4_K,false>` calls = 35 draft-layer weights + the
    shared target lm-head (~14.6 ms, ~30% of draft block), 11 `mul_mat_f`
    conv/selector projections (~2.5-3 ms), 5 `flash_attn_ext_f16<128,128,16,4>`
    (~0.4 ms), selector top-k/gather (~1.5 ms), norms/copies.
  - Kernel-active shares: target ~85.5%, draft ~13.5%, injection ~1.0%,
    matching the probe wall split (target 84.2%, draft 13.8%, host
    residual 1.8%). Thus the probe's draft sync bracket is almost entirely
    **draft block GPU compute wait**, not readback.
- **Lattice readback/sync:** exactly **425,984 B/block** (9 blocks =
  3,833,856 B in a shallow D15 request); `spec_draft_walk_ms` total 0.046 ms
  and `spec_draft_build_ms` 0.074 ms over the request (~0.005-0.008 ms per
  round). Pure copy/readback latency is below timer resolution and inside the
  sync bracket; bytes are ~0.43 MB/round (no bandwidth lever).

## Deep arm: measured d64K (`iter30-s2-deep-d15`, rc0)

- Command as planned: `run.py server iter30-s2-deep-d15` with Muse Q4_K_XL +
  Q4 mmproj + DFlash15, `--np 1 --ctx 393216 --tg 64 --reps 1
  --depth-prompt 65504 --prompt-source bench/results/corpus-large.txt --chat
  --ignore-eos --gtt-trace --spec-profile --lv 3`, probe on, deep slot cycle.
  Runtime 03:53:31→04:07:42 (+05:30), sclk end 2938/3000 MHz.
- Prompt sizing: `target=65504 counted=65503`, band ±131, actual
  `prompt_n=65503`, `cache_n=0`, chars289236; `prompt_n+tg=65567 <=
  393216`. Prompt eval **804,957.45 ms / 65,503 tokens = 81.37 t/s**
  (13.4 min fill; not a traced run). This is one measured depth point; the
  request is 65.5K, **not 256K/384K**.
- Measured decode: `predicted_n=64`, `predicted_ms=11312.96` (JSONL
  `predicted_per_second=5.57`; server formula), `draft_n=321`,
  `draft_n_accepted=39`, acceptance **0.12150** (mean len 2.70), 23
  rounds/344 verify tokens. Acceptance is on the long corpus prompt and is
  not comparable to the shallow real-chat 43.5%; no paired no-draft deep run
  was performed (cross-run no-draft d64K anchor 5.00 t/s is a different
  run/prompt, not a paired speedup claim).
- Raw probe stages (ms): total816,281.97; prompt phase804,780.71 (raw host
  brackets target592,656.63 / feat212,124.08 — **async caveat above applies**;
  only one target prompt sync call, so feat absorbed pending target work.
  Source/trace-calibrated injection volume 65,848 tokens at the shallow
  ~0.16 ms/token kernel rate is ~10 s, ~1% of prompt wall; target prefill
  dominates ~99% of prompt, and the old prefill WMMA lever was rejected in
  iter29); decode phase9,555.51 (target9,531.49 + feat24.03); draft1,693.94
  (build0.20 + submit612.33 + sync1,081.29 + walk0.12); residual251.78.
  Initial request includes ~563 ms one-time draft graph setup in submit.
- **Steady deep slot replay (`req=63`, same request cached)** isolates steady
  state: prompt_n=5+cache_n=65,498=65,503, prompt_ms=657.07; decode phase
  9,464.57 (target9,444.16, feat20.41), draft1,175.80 (submit49.21, sync
  1,126.28), residual191.80; generation wall10,832.17 ms. Steady generation
  shares: target verify **87.2%**, draft **10.9%**, feeder host **0.2%**,
  residual **1.8%**; measured first-request shares target82.9%, draft14.7%,
  residual2.2% generation wall. Most of the request wall is prompt.
- **GTT:** base73.5 MiB, peak **22,845.4 MiB of 22,888.2 MiB** (headroom
  **42.7 MiB** at peak), tail21,109.1 MiB (headroom1,779.1 MiB); no OOM and
  no slot-cycle GTT growth. The 42.7 MiB peak transient headroom with
  vision+mmproj+DFlash at 64K prompt is a capacity caution, not a pipeline
  patch result; tail headroom is1.78 GiB.

## Slot save/erase/restore behaviour

- **Shallow DFlash15** (`iter30-t0-slot-d15`): validation **55/55**; two
  cycles files 55,697,836 / 66,421,036 B; save **16.0/17.8 ms**, erase
  **6.4/8.4 ms**, restore **21.8/25.1 ms**; replay `prompt_n=5`, `cache_n=257`
  vs live control cache_n183, same `prompt_n+cache_n=262`, identical
  digest/counters; missing/truncated/wrong-config restore rejected HTTP400
  with healthy server; GTT growth0 (peak22,074 MiB).
- **Shallow no-draft control** (`iter30-s1-slot-nodraft`): validation
  **55/55**; files 29,361,140 / 34,817,744 B; save **7.0/7.3 ms**, restore
  **9.9/12.2 ms**; replay cache_n257 vs live183, total262, identical
  digest/counters; bad files rejected; GTT growth0.
- **Deep d64K** (`iter30-s2-deep-d15`): validation **26/26**; slot file
  **727,942,416 B** (includes 3 checkpoints 168.781 MiB + draft state
  40.774 MiB); save **333.8 ms**, erase **94.7 ms**, restore **208.1 ms**;
  replay `prompt_n=5`, `cache_n=65,498`, `prompt_ms=657.071`
  (`0.000816×` measured full-fill `prompt_ms=804,957.45`, no refill);
  digest `2e2f13fc...` and counters (`predicted_n=64`, draft321/39)
  identical. Diagnostic: restored `cache_n=65,498` is 4 tokens below
  `total-1=65,502` (partial SWA/checkpoint reuse; hard gates all pass, not a
  slot correctness failure). Missing/truncated/wrong-header rejected400 with
  server healthy; GTT growth0.

## Materiality decision

Pre-registered bar: a follow-up cache/pipeline patch needs a stage with
**≥10% share** of DFlash decode wall (or prompt wall) where a source-identified
exact change removes **≥50%** of it (or ≥5% share with ≥40% removal), giving a
projected ≥3-5% e2e gain, with full exact gates. **No stage meets it:**

1. **Target verify dominates** (84-87% shallow/deep generation; target prompt
   ~99% at depth). It is the target model's normal work, not DFlash overhead;
   prefill attention width/tile was already rejected (iter29).
2. **Draft block is the only ≥10% stage** (13.0-13.8% shallow,10.9-14.7% deep
   steady/initial). Its largest identifiable sub-piece is the shared target
   lm-head output projection (~30%, ~14.6 ms of ~49 ms) required for selector
   top-k; remaining ~53% is the five draft layers' Q4_K weights. No
   source-identified generic exact change removes ≥50% (or ≥40%) of the
   draft block. Prior art #30196 (sync/output reuse) targets the readback/
   sync stage, which here is dominated by draft GPU compute rather than
   lattice copy (~0.43 MB/round, walk ~0.005 ms/round); #33379 sampler/
   checkpoint work sits in host residual (≤2.2% overall, <5% share);
   #34109 adaptive draft length is a separate draft-policy question (the
   deep corpus low acceptance 12.15% makes round cost worth recording as a
   possible separate follow-up, but it is not a cache/pipeline patch and was
   not tested); #33537 reserve/capacity is not evidenced as ≥100 MB return
   by this probe (draft shares parent compute buffers; feature device buffer
   is the faster #35226 path). #35226/#34208 device-feature fallback would
   regress; device buffer is active (`use_dev_features=1`, no host injection
   bytes).
3. **Injection** is ~1% prompt/decode kernel work (device features path), not
   material. **Readback/lattice walk** is not material.
4. **Slot restore is correct and fast** (two shallow cycles + deep post-fill
   replay, identical digests/counters, clean bad-file rejection, zero GTT
   growth); no bug/regression or ≥100 MB capacity return is shown.

**Verdict:** no production cache/pipeline patch in this iteration. Do not
reopen Muse DFlash kernel/cache work without a new mechanism and a measured
stage share that clears the bar. Record the deep 64K+vision+DFlash peak
headroom (42.7 MiB transient) as a serving-capacity caution; retain the
existing image@384K smoke and small ops items. Next target per plan:
**`q4-mulmat-ubatch`** (shallow Q4_K MMQ scheduling/L2, medium). 384K DFlash
is **unmeasured/projected** (dedicated ~2.5 h fill not run); quote only the
existing `MUSE-PROFILE-2026-12-19.md` projections as projections. Probe
worktree/branch deleted; baseline `d830ee1d3` and binaries untouched. Raw
runs retained under `$BENCH_ROOT/results/runs/iter30-*`.
