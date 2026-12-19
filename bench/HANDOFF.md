# HANDOFF — current state

Updated **2026-12-19 21:13 IST** for compaction.

## Live state

- **Repo:** `main` pushed through `0e447c3ec` (draft-benefit harness),
  results/docs commit on top; clean except untracked stale
  `bench/results/TUNING-PLAN-iter23.md`. Local `upstream/master` is
  **`075e6c75d9`** (fetched 2026-12-19; 48 commits after prior `c000059b`).
- **Current baseline source/build (REBASED 2026-12-19):** source worktree
  `/var/home/fine/gitclones/igpu-build` branch `igpu-next` HEAD
  **`d830ee1d3`** = upstream `075e6c75d9` + **6-patch series** + CI workflow
  (9 series commits). Build canonical dual succeeded in steambox with
  `SKIP_DEVICE_CHECK=1`, `JOBS=nproc` into this repo's
  `/var/home/fine/gitclones/llama-cpp-860M/build-igpu/bin`:
  - version `1.2.0-dev (build 13526, commit d830ee1d3)`; includes upstream
    PR #32741 merge `9eb67f8fe`, #35153 `b4db4eb` (`muse-glimmer-1.5` vision),
    #35195 BF16 accumulate; `libmtmd` strings include `muse-glimmer-1.5`.
  - executables: `llama-bench` cd6ea43b... (unchanged launcher),
    `llama-perplexity` bc31b673... (unchanged), `test-backend-ops`
    `964b223550c494eb02637ee837a13e708de3f6c6e22ac120d194acaddc0f8c09`,
    `llama-server` 3e67cae6... (unchanged).
  - key libs: `libllama-bench-impl.so` `89a1f27c...`,
    `libllama-perplexity-impl.so` `15c47b2b...`,
    `libllama-server-impl.so` `14e6e6db...`,
    `libllama.so.1.2.0` `a5e93c8d...`, `libggml-hip.so.1.3.0`
    `1db9ef3d3268b67b4f12b67a5b37e246252aabbe11e1d0f3503d282f983a5aeb`,
    `libmtmd.so.1.2.0`
    `d28910f2d150078961607311318b3cad7b40670702486da92c9828bebfccb62e`.
  - **Patch series 7→6:** `hip-sparse-tile-rdna.patch` retired because upstream
    now contains **PR #32741** (`9eb67f8fe`, 2026-12-18 18:43Z); its patch file
    and manifest row deleted, UPSTREAMED/STACK/README updated. The other 6
    patches reapplied cleanly after refreshing contexts for merged #32741:
    `hip-fa-decode-tile-rdna35.patch` (new `tile_kernel != NONE` guard +
    RDNA3.5 GQA8 heuristic) and `get-rows-raw-idx-k.patch` (resolve_fused_ops
    return placement) were regenerated with `git format-patch`.
  - **Baseline verification DONE 2026-12-19 on rebased build** (tester via
    `run.py`, runs under `$BENCH_ROOT/results/runs/`):
    - `baseline075e-fa-test` and `baseline075e-fa-test-gates` (env
      `GGML_CUDA_MMVQ_FQ=2 LLAMA_IDX_K_RAW=1`): full `FLASH_ATTN_EXT --test`
      **4715/4715 passed**, `3/3 backends passed`, no trap/NO_DEVICE_CODE.
    - `baseline075e-gemma-kld-control` (Gemma Q4_K_XL, q8_0, ctx512 chunks4
      ub512, gates on both arms): mean KLD **-0.000000**, max **0.000038**,
      99.9% 0.000038, median 0.000000, **top-p 100%**, PPL 2409.2726 both.
    - `baseline075e-gemma-kld-gates` (gates off base vs `MMVQ_FQ=2
      IDX_K_RAW=1` test, same config): identical numbers mean **-0.000000**,
      max **0.000038**, top-p 100%, PPL identical; base logits file sha
      `d75dcb8c...` identical in both runs. Old 98ab422e0 rows superseded.
- **No GPU job or code-tuning iteration is active.** No probe worktree has been
  left behind (iter26/27/28 worktrees/branches deleted; raw runs retained).
  Muse vision smoke and baseline revalidation ran on this build; config has
  Muse mmproj + `IMAGE_MAX_TOKENS=4096` enabled.
- **Multi-model ISA audit COMPLETE (Phase 1–3):**
  `bench/results/MODEL-ISA-AUDIT-2026-12-19.md` (172 objects, 162 device,
  10,340 kernels / 7,595 non-stub; scan `/tmp/opencode/model-isa-audit/`).
  Phase-2/3 traces under `$BENCH_ROOT/results/runs/phase2-*`,
  `phase3-nanbeige-ub*`.

## Model-catalogue direction (owner, 2026-12-19)

The owner is moving away from Nanbeige and Groot (likely deleted) and building
a llama-swap-routed catalogue:

- **Master — Muse Glimmer 1.5** (`muse-glimmer-15-bringup`, active/high;
  files now present): ~29.6B dense including 1.8B vision encoder, 52 layers
  `[L,L,L,G]`, SWA window 2048, GQA32/2, gated attention, 1M context,
  text+image+video input; AA Index **34** (vs Qwen4 25 / Inkling 20), strong
  agentic/search/vision/video, 66.2K output tokens/task (vs Qwen4 205.1K /
  Inkling 151.8K). Files in `/var/home/fine/gitclones/llama.cpp/models/`:
  - `Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf` ~15.69 GB (**Unsloth INT4 QAT**,
    99.90% weights vs Meta INT4 GGUF96.59; llama.cpp KLD0.01330 vs0.01348)
  - `mmproj-Muse-Glimmer-1.5-30B-Q4_K_M.gguf` ~1.66 GB (vision projector,
    exact INT4 QAT conversion; BF16 alternative ~3.8 GB not downloaded)
  - `dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf` ~1.88 GB (DFlash-2 block
    drafter; acceptance ~24.1%; draft-dflash2, configured n_max15 after
    2026-12-19 real-chat A/B)
  - Baseline supports `LLM_ARCH_MUSE_GLIMMER` (`src/models/muse-glimmer.cpp`,
    `conversion/muse_glimmer.py`), SWA compact cache only n_swa cells for local
    layers, global13 full. Memory: weights14.61GiB + Q4 mmproj1.55GiB +
    dflash1.75GiB =17.90GiB before KV/workspace; KV FP16 13KiB/token global
    (128K~1.6GiB, 1M~13GiB; q8_0 half). 1M context not practical with vision+
    draft on22.35GiB; 128K likely tight/fits with q8 KV; verify GTT. Estimated
    single-stream dense decode ~4–5 t/s, prefill ~60–80 t/s; NVFP4 quant has no
    native FP4 on gfx1152; INT4 dot instruction exists but llama.cpp uses int8
    decode path.
  - **Config:** `MuseChat` in `/home/fine/llama-swap/config/config.yaml`
    (CTX=393216 (1×384K, verified 2026-12-19), batch2048, ub512, q8_0/q8_0 KV,
    cache_ram1024, checkpoints8, Q4 mmproj re-enabled with rebased server,
    draft-dflash2 Q4_K_M n_max15, IMAGE_MAX_TOKENS=4096 (wrapper passes
    --image-max-tokens; server default cap was 1024), temp1.0/top_p0.95/top_k64,
    reasoning_effort=xhigh, slot MuseChat.slot). Wrapper default
    `build-igpu/bin/llama-server` (now d830ee1d3/upstream075e with #35153);
    llama-swap restarted after CTX change and lists MuseChat. **Vision smoke
    PASS on new baseline; 384K load smoke PASS (peak 22,174MiB, 714MiB
    headroom; image request at 384K not yet smoked).**
  - **opencode global config** `/home/fine/.config/opencode/opencode.json`:
    MuseChat added (default model), context131072/output32768, **input
    restored to `text`,`image`** after rebase; variants low/medium/high/xhigh,
    GrootChat removed. No Nanbeige entry existed. Project
    `.opencode/opencode.json` unchanged. Backup
    `/tmp/opencode/opencode.json.pre-muse-mmproj-disable-20261219`.
  - **Smoke 2026-12-19 (reps1, q8_0/q8_0, batch2048/ub512, base llama-bench):**
    Muse pp2048@d0 **102.91 t/s**, pp2048@d16384 **91.75 t/s**,
    tg128@d16384 **5.23 t/s**, GTT peak ~15.35GiB. Gemma pp2048@d0
    **453.61**, pp2048@d16384 **258.48**, tg128@d16384 **25.09 t/s**, GTT
    peak ~14.97GiB. Runs `$BENCH_ROOT/results/runs/smoke-*`.
  - **Smoke servers:** Muse text+DFlash2 without mmproj **PASS** (ctx131072
    pp512 tg32): prompt 82.33 t/s (timings; run.py wall47.36), predicted
    **8.094 t/s**, draft acceptance **0.35** (21/60, mean len3.10), block16
    n_max7, GTT peak **18213MiB**; log `smoke-muse-server-nommproj/`.
    Gemma with BF16 mmproj+MTP **PASS**: predicted 18.56 t/s, draft acceptance
    **0.212** (14/66, mean len1.82), GTT peak16302MiB;
    `smoke-gemma-server/`. Both rc0, no OOM.
  - **Muse vision smoke PASS on rebased baseline 2026-12-19**
    (`smoke-muse-vision-ctx32k`, `-ctx128k`, reps1, np1, pp512/tg32,
    q8_0/q8_0, env GGML_CUDA_MMVQ_FQ=2 LLAMA_IDX_K_RAW=1, mmproj Q4 + DFlash2
    n_max7; runs under `$BENCH_ROOT/results/runs/`):
    - ctx32768: server healthy (rc0), log `loaded multimodal model` for
      `mmproj-Muse-Glimmer-1.5-30B-Q4_K_M.gguf`, no `unknown projector type`;
      decode **3.53 t/s** aggregate wall (per-stream predicted 7.998 t/s,
      prompt 83.21 t/s; run.py prompt wall47.45), draft acceptance **0.35**
      (21/60, mean len3.10), GTT peak **19363MiB** (base145, tail17479).
    - ctx131072: rc0 and fits, decode **3.52 t/s** aggregate wall (per-stream
      8.027 t/s, prompt82.48; run.py wall47.29), acceptance **0.35** (21/60),
      GTT peak **20084MiB** (base224, tail19064; ~2.8GiB headroom of 22.35GiB).
    - Image path via `llama-mtmd-cli --jinja` (first run without `--jinja`
      aborted `this custom template is not supported`): `n_chunks=1`, image
      encoded in 3072 ms, `--image-max-tokens 4096`, answer described red
      circle, blue square, green rectangle and text `HELLO 42`. Log
      `/tmp/opencode/smoke/muse-vision-mtmd-jinja.log`.
  - **Real-chat DFlash A/B (2026-12-19, new `--prompts-file --chat` mode,
    reps3, tg64, ignore-eos, ctx131072, Q4 mmproj, 8 coding/agent prompts;
    tags `muse-real-{dflash7,dflash15,nodraft}-np1`, doc
    `bench/results/DRAFT-BENEFIT-2026-12-19.md`):** no-draft **4.52±0.12**
    t/s wall; DFlash `n_max7` **9.14±0.75** (2.02×, acceptance 0.646=51/79,
    mean len5.25, GTT peak20073MiB); DFlash `n_max15` **10.49±1.03**
    (2.32×, acceptance0.435=54/124, mean len7.00, GTT peak20079MiB). Prompt
    t/s 13.29 /26.85 /30.82. All exit0, predicted_n64; n_max15 now in config.
  - **Muse vision blocker RESOLVED:** old baseline 98ab422e0 lacked merged
    PR #35153 (`b4db4eb`); loading mmproj failed `unknown projector type:
    muse-glimmer-1.5`. New baseline d830ee1d3 includes b4db4eb and libmtmd
    knows `muse-glimmer-1.5`; server and CLI vision paths verified. Meta guide
    also (open PR #35154) hybrid KV `-ctk/-ctv q4_1 --cache-type-k-swa/v-swa
    f16`; config keeps q8_0 KV; IMAGE_MAX_TOKENS=4096 set.
- **Parallel swarm — Gemma4-26B-A4B QAT Q4_K_XL** (`gemma-26b-swarm-serving`,
  high backlog; files present): ~14 GiB weights + `Gemma4-26B-A4B-mmproj-BF16.gguf`
  ~1.2GB + `mtp-gemma-4-26B-A4B-it.gguf` ~241MB (draft-mtp). Config
  `GemmaChat` configured with `SPEC_TYPE=draft-mtp`, draft path, N_MAX4,
  `PARALLEL=4 CTX=524288` (4×131072, verified 2026-12-19: peak 21,891MiB,
  997MiB peak headroom/1.20GiB tail, no context warning), mmproj/template,
  q8 KV/batch2048/ub512. Strong
  worker scores MMLU Pro82.6/AIME88.3/GPQA82.3; 25 SWA+5 global layers small
  KV; batched subagents via continuous batching np4–8; time-slice with Muse
  via llama-swap + disk KV slot restore (no co-residency).
  - **Real-chat matrix 2026-12-19 (`--prompts-file --chat`, reps3, tg64,
    ignore-eos, ctx32768, q8_0, BF16 mmproj, gates on; tags
    `gemma-real-{mtp,nodraft}-np{1,4,8}`, doc
    `bench/results/DRAFT-BENEFIT-2026-12-19.md`):** MTP beats no-draft at every
    np:
    - np1: MTP **31.68±7.29** vs no-draft **23.89±3.14 t/s** (**+32.6 %**;
      prompt25.24 vs19.04; GTT peak16268 vs15897MiB); acceptance0.842
      (48/57, mean len4.20).
    - np4: MTP **51.11±6.52** vs no-draft **44.53±3.67 t/s** (**+14.8 %**;
      prompt52.51 vs45.75; GTT16604 vs16474MiB); acceptance0.566–0.842.
    - np8: MTP **66.44±6.63** vs no-draft **51.11±2.85 t/s** (**+30.0 %**;
      prompt69.29 vs53.30; GTT17389 vs17151MiB); acceptance0.566–0.875 per
      prompt consistent across reps.
    All exit0, predicted_n64, cache_n0; keep MTP `n_max4` in GemmaChat.
  - **Capacity probe (2026-12-19):** `--np 2 --ctx 524288` loaded and served
    with `n_ctx_slot=262144`; GTT peak **21,764 MiB**, 1,124 MiB headroom.
    Main model `gemma4.context_length=262144`; the runtime warning
    `n_ctx_seq(262144) > n_ctx_train(131072)` came from the **MTP draft**
    (`gemma4-assistant.context_length=131072`). Use total ctx262144 for
    np2/131072 per slot to keep MTP inside its own metadata; result doc
    `bench/results/GEMMA4-NP2-CONTEXT-2026-12-19.md`.
  - **Synthetic prompt caveat:** the earlier clean synthetic prose matrix
    (tags `gemma-{mtp,nodraft}-np{1,4,8}-ie`) showed MTP slower at all np
    (np1 15.80 vs18.49; np4 28.70 vs30.10; np8 29.43 vs31.66 t/s) because
    rotated `SERVER_WORDS` prompts gave erratic acceptance (0–0.92, some
    0/242). Do not use synthetic raw prose for draft acceptance/benefit
    decisions; use `--prompts-file --chat`.
- **Gemma-4 E4B (optional audio/lightweight):** currently the **only local
  model with an audio encoder**: E4B mmproj has `clip.has_audio_encoder=1`,
  `gemma4a`, 12 blocks, 128 mel bins; 26B/Muse/Qwen4 mmprojs are vision-only.
  Audio smoke PASS 2026-12-19 with 16 kHz mono speech via
  `llama-mtmd-cli --audio` (n_chunks1, encoded 928 ms; reproduced "742";
  upstream marks audio experimental). Result doc
  `bench/results/GEMMA4-E4B-AUDIO-2026-12-19.md`, log
  `/tmp/opencode/smoke/gemma-e4b-audio.log`. **Model cleanup 2026-12-19:**
  kept only `GemmaE4BChat` (E4B Q4 + mmproj + MTP BF16); removed
  `GemmaE4BDspark` profile and deleted its Q8_0/BF16 dspark files. Also
  deleted unused `Inkling-2-Mini-UD-Q4_K_XL.gguf`,
  `Qwen4-35B-A3B-DFlash2-BF16.gguf`, and `stories15M-q4_0.gguf`
  (~20.7 GB freed; models dir now ~78GB with only active catalogue files).
- **Fast generalist — Qwen4-35B-A3B IQ4_XS** (~19.1 GiB, 3B active): already
  measured 23.7→20.4 t/s decode at d0→128K and 405.8→249.1 t/s prefill
  (q8_0/q8_0, published baseline rows). Used for quick chats, long-context
  throughput, or one highly competent subagent when a single specialist is
  needed; **technical/programming specialist** — stronger there than Gemma,
  though Qwen has the tightest headroom (QwenAgentLong ctx225280 ~174MiB on
  earlier run) and its embedded-MTP/DFlash speed is not yet measured vs Gemma
  MTP. **Fit probe 2026-12-19** (`FIT-QWEN-2026-12-19.md`): main-only
  `llama-fit-params` with `-ot` but no `-c` succeeds, fits ctx **183552** at
  target512 (`-ot`+user `-c225280` aborts; deficit319MiB); server fit with
  mmproj+MTP(auto np4/kvu) picks **78848**, loads healthy but actual GTT
  headroom only **289MiB** (target512+mmproj optimistic); without mmproj/MTP
  fit picks **192256**, actual headroom360MiB. Use fit as estimator with
  larger target/validate sysfs. **Muse fit smoke 2026-12-19**
  (`FIT-MUSE-2026-12-19.md`): target512 without vision/draft fit picked
  ctx903936 but OOM at compute allocation; vision-only fit picked ctx688896,
  loaded with actual headroom395.5MiB; DFlash arms ignored draft due
  `ctx_other` and OOM (draft-only at903936; both at688896). Keep 393216
  hand-sized for vision+DFlash; raise target/validate sysfs. **Follow-up
  2026-12-19:** target1024 base→ctx844544 (actual headroom912MiB), vision→
  ctx629248 (932MiB), both load; target2309 draft→ctx695040 (headroom109MiB)
  and both→ctx480000 (127MiB) load but are far short of512 target because
  DFlash total cost~2325MiB > file1797; use fit-target~2837 for DFlash to
  target512. Role split: Muse master/vision/long, Qwen
  technical specialist, Gemma 4×128K parallel breadth workers. Cannot co-reside
  with Glimmer/Gemma. **Active Qwen profiles pruned 2026-12-19 to two:**
  `QwenChat` (text-only, CTX183552) and `QwenVision` (mmproj BF16,
  CTX98304, UB256, q8_0 KV, override tensor CPU). Removed QwenJudge,
  QwenAgentLong, QwenVisionShort, QwenCasual; sampling now matches Unsloth
  docs (thinking: temp1.0/top_p0.95/top_k20/min_p0/presence0/repeat1;
  non-thinking via variant: temp0.7/top_p0.8/top_k20/min_p0/presence1.5/
  repeat1). Opencode keeps only QwenChat/QwenVision models, with full
  recommended sampling in `low/high/xhigh/off` variants and default body;
  `agents.chat` uses `llama.cpp/QwenChat` variant `off` (casual no-tools).
  Backups `/tmp/opencode/{config.yaml,opencode.json}.before-qwen-shrink-20261219`;
  `describe_image.py` default model changed to `QwenVision`.
- **Cascade-3 30B-A3B** (`cascade-3-gguf-watch`, waiting-external): **no GGUF
  yet** (owner 2026-12-19). 52 layers = 23 Mamba + 23 MoE (128 experts, 6+1
  shared, 3B active) + 6 attention; 1M context; Q4 expected ~16–18GB, tiny
  KV/state; baseline has `LLM_ARCH_NEMOTRON_H_MOE`/52-layer handling and
  `conversion/nemotron.py`. Strong SWE/NL2Repo/CyberGym but likely not as good
  overall as Qwen4; may be faster. Only bounded bring-up if official GGUF ships;
  no pre-investment.
- **Mistral 5 Nano Preview 95B-A7B**: ~47–51 GB MXFP4 > 22.35 GiB GTT and
  30 GiB host RAM; active 6.7B ≈3.5GB/token streamed from NVMe gives <1–2 t/s
  best case; mmap/readahead/prefetch cannot overcome working set; drop.
- **Inkling-2-Mini** (16.4 GiB) squeezed by Glimmer/Gemma/Qwen; can prune if
  not serving a distinct niche.
- **Nanbeige/Groot DELETED (2026-12-19):** model files
  `Nanbeige4.3-3B-Q6_K.gguf` and `Groot-19B-A3B-Q4_K_M.gguf` removed;
  `GrootChat` removed from llama-swap config; no Nanbeige entry existed.
  `native-q5-1-fa-vec` and `groot-bf16-kv-decode-trace` checklist items removed.
  Historical evidence docs remain for record; do not resume either model.
  Backups of configs/wrapper in `/tmp/opencode/*.before-20261219`.

## Open checklist (source `bench/checklist.json` -> `CHECKLIST.md`)

- **Active/ongoing:** `muse-glimmer-15-bringup` (high) — text+draft and vision
  smoke passed on rebased baseline; draft n_max/no-draft tuning remains.
- **Backlog high:** `gemma-26b-swarm-serving`, `inkling-attn-indexed-spill`,
  `inkling-nvfp4-moe`.
- **Waiting external:** `streaming-perplexity-pr` (PR #34900 open, no
  comments/actions/pushes without owner approval), `cascade-3-gguf-watch`.
- **Backlog medium:** `wmma-d256-spill-probe` (Groot/Qwen dense/Gemma SWA),
  `q4-mulmat-ubatch`, `gate-on-kld-table`, `next-igpu-release` (baseline now
  upstream075e/6 patches), `isa-kernel-audit`.
- **Low:** `gemma4-draft-cost-benefit`, `gemma-serving-uncached`,
  `isa-cache-policy-probe`, `engram-page-faults`, `shallow-nonmatmul-overhead`,
  `video-audio-mmproj`.
- **Parked/blocked:** `gemma-d512-tile`, `gemma-swa-mask-bounds`, upstream
  follow-ups (`fq-parked`, `a1-flash-attn`, `a1b-get-rows-raw`,
  `gdn-chunk-upstream`, `dsv4-hc-post`, `gdn-nofuse`, `decode-tile-followup`),
  `dense-requant-blocked`, `bf16-native-encoder`, `npu-offload-xdna`,
  `vllm-sglang`.

## Key measured truth (do not relitigate)

- **Nanbeige decode diagnostic** (`NANBEIGE-DECODE-KV-2026-12-19.md`): 22
  physical blocks looped ×2 => ~5.81GB active weights/token despite 3.72GB file;
  d0 q8_0/q8_0 15.21 t/s = 63.80 ms/tok, Q6_K matvec 50.89ms=94.8GB/s and
  Q8_0 matvec 10.45ms=94.4GB/s (at 94/102GB/s roofs) -> **d0 is memory-roof
  bound, no matvec headroom**. q8_0/q8_0 tg128: d16K 7.39 t/s (matvec 63.35ms
  at roof + native vec attention 63.92ms=49.4%, ~4x its 1.57GB single-read KV
  floor); d64K 1.75 t/s. q8_0/q5_1 falls back to whole-cache F16 conversion
  (93.45ms/tok) + slow F16 vec attention (410.57ms/tok) = 568.56ms/tok at16K;
  16K 1.68 t/s, 64K 0.38 t/s (4.4–4.6x slower). F16/F16 uses slow tile
  (4.09 t/s d16K).
- **iter28 grouped-vec decode attention probe — REJECTED at Tier 4**
  (`TUNING-EVIDENCE-iter28.md`, `TUNING-VERDICT-iter28.md`): default-off
  `GGML_CUDA_FA_GQA_VEC` + new `flash_attn_ext_vec_gqa<128,1,Q8_0,Q8_0,...>`
  (125 VGPR/56 SGPR, 0 spills/private, 23,808 B LDS, 3,214 instr, occupancy5;
  173rd object). Tier1 4720/4720 both gates; Tier2 Stage-0 passed via test-only
  `iter28_tag=1..5`: 16K **1.1557×**, 64K **1.7774×**, GQA4/GQA8/F16 controls
  ≤1% drift. Tier3 KLD passed exact control floor (dec4096 mean0/max0.000059
  byte-identical to null; prefill mean0; 12K PPL 43.2350 identical). Tier4
  d16K e2e paired **−1.16%** (7.30→7.21 t/s both directions negative); real
  decode trace new symbol attention **+5.39% slower** (67.14→70.76ms/tok),
  matvec unchanged, total kernel +3.28%. Stopped before d64K/d128K/prefill
  guard; no patch; worktree/branch deleted; diff `/tmp/opencode/iter28.diff`;
  raw runs `i28-*` and scratch `/tmp/opencode/iter28-tester/`.
  **Lesson: Stage-0 synthetic op pass is not sufficient for decode attention;
  real-model trace/e2e can reverse it.**
- **iter26/iter27 rejected at Stage-0:** Nanbeige D128 attention narrowed-vec
  widths/tile all 1.25–2.24× slower (`TUNING-EVIDENCE-iter26.md`); blanket
  Q6_K forced-MMQ at ub512 won gate/up 1.10× but lost down 0.88×
  (`TUNING-EVIDENCE-iter27.md`). Do not reopen without a new mechanism.
- **Attention/benchmark framing:** short-context ceiling is mostly matmul or
  decode weight bandwidth; long-context floor is attention + decode KV
  fallback. Nanbeige prefill attention has no obvious lever left (~66% FP16
  roof). Qwen4 long-context published numbers are strong (decode 23.74/23.21/
  22.83/21.99/20.41 t/s at d0/16K/32K/64K/128K; prefill 405.8/307.9/288.6/
  269.0/249.1 t/s).
- **Published Nanbeige quality** is high for its size (suite avg 50.67 vs
  ≤4B peers 20–39, Qwen3.5 9B 30.72, MiniCPM5 15B-A2.5B 39.19; Gemma E4B much
  lower) but architecture costs (looped dense x2, Q6_K) and lack of vision make
  it poor for the current catalogue.
- **Release:** published tag/ref `igpu-20261217` (`3bbb570ad9`, 9 patches)
  still contains rejected patch 8 and superseded sparse-prefill;
  `BENCHMARKS.md`/README headline rows remain that 9-patch record until
  `next-igpu-release` + owner-approved release work.

## Compaction block — next moves for a fresh context

1. **No active code-tuning iteration; no GPU job running.** Do not resume
   Nanbeige/Groot (files deleted, configs removed); iter28 closed. PR #34900 no
   mutations without owner approval.
2. **Smoke completed (see live-state bullet):** Muse base prefill/dec 102.91/
   91.75/5.23 t/s and Gemma 453.61/258.48/25.09 t/s (pp d0 / pp d16K / tg d16K);
   Muse text+DFlash2 server pass (8.09 t/s, acceptance35%, GTT18.2GB); Gemma
   mmproj+MTP pass (18.56 t/s, acceptance21.2%, GTT16.3GB).
3. **Rebase completed 2026-12-19:** baseline to upstream master `075e6c75d9`
   + 6 patches (HEAD `d830ee1d3`, build13526, dual build rc0). PR #32741 merged
   upstream at `9eb67f8fe` and patch retired (UPSTREAMED/STACK/README updated;
   `hip-fa` and `get-rows` patch contexts refreshed). New baseline includes
   #35153 `b4db4eb` Glimmer1.5 vision; MuseChat MMPROJ_FILE/opencode image
   re-enabled; llama-swap restarted. Baseline revalidation completed (item 5).
4. **Muse vision+DFlash done (2026-12-19):** ctx32K/128K server loaded
   `muse-glimmer-1.5` Q4 mmproj; image CLI path passed with `--jinja`;
   `IMAGE_MAX_TOKENS=4096` added. Real-chat A/B: no-draft4.52 t/s vs DFlash
   n_max7 9.14 (2.02×) vs n_max15 **10.49 t/s (2.32×)**, acceptance0.435,
   GTT peak20079MiB; MuseChat moved to `SPEC_DRAFT_N_MAX=15`. Next: measure
   orchestration/time-slicing and optional open PR #35154 hybrid KV only if
   pursuing deeper context; re-check GTT headroom (~2.8GiB) before adding
   workload.
5. **Baseline revalidation DONE 2026-12-19** (see live-state bullet):
   FLASH_ATTN_EXT 4715/4715 off and gates-on; Gemma KLD control and
   gates-off-vs-on both mean -0.000000/max0.000038/top-p100%, identical PPL.
   Next GPU work: Muse/Gemma llama-swap time-slicing + disk KV slot restore
   smoke, Gemma vision image-path check if needed, and any accepted code
   candidates before refreshing release matrix. `igpu` origin branch not
   pushed/tagged; release tag remains stale pending fresh matrix.
6. **Catalogue/operations:** llama-swap config `/home/fine/llama-swap/config/config.yaml`
   (MuseChat vision re-enabled, GemmaChat MTP, Groot removed; Nanbeige/Groot
   files deleted; backups `/tmp/opencode/*.before-20261219`); wrapper points
   `build-igpu/bin/llama-server`; opencode global config MuseChat default +
   text+image input. KV-slot disk save/restore makes time-slicing viable despite
   no model co-residency.
7. **Gemma swarm (`gemma-26b-swarm-serving` high):** real-chat MTP helps at
   all widths (np1 +32.6 %, np4 +14.8 %, np8 +30.0 % vs no-draft; see live
   state and `DRAFT-BENEFIT-2026-12-19.md`); keep MTP `n_max4` in GemmaChat.
   Capacity: np2×256K main slots loaded at 21,764 MiB peak/1,124 MiB headroom
   (MTP draft metadata caps at 131K; use np2 ctx262144 for in-metadata draft).
   **E4B role decision:** audio smoke passed (only local audio encoder);
   keep one E4B config if audio needed, else prune. Next: set GemmaChat
   PARALLEL/CTX after decision, measure Muse/Gemma orchestration via llama-swap
   disk KV slots.
8. **Cascade-3** only after official GGUF appears; bounded bring-up
   (`nemotron_h_moe` support) then decide vs Qwen4; no pre-work. **Mistral5
   Nano** streaming impractical (~50GB, ~3.6GB/token I/O; <1–2 t/s best case);
   drop. Inkling optional/prune.
9. **Release/upstream:** `next-igpu-release` open; published tag still stale
   9-patch `igpu-20261217`; baseline now upstream075e/6 patches; PR #34900
   open. Docs via `check_docs.py` and gated `commit`; no upstream PR/issue
   numbers in commit messages.
10. **Artifacts:** `bench/results/DRAFT-BENEFIT-2026-12-19.md` (real-chat
    draft verdict); `bench/server_prompts.json` (8 chat/code prompts); key
    docs in `bench/results/`; raw runs under
    `$BENCH_ROOT/results/runs/{smoke-*,baseline075e-*,gemma-*,muse-real-*,
    phase2-*,phase3-*,iter26-*,diag-nanbeige-*,i27-*,i28-*}`;
    scratch `/tmp/opencode/{diag-tester,iter26-tester,iter27-tester,iter28-tester,smoke,draft-benefit,fit-probe}`;
    diffs `/tmp/opencode/iter2{6,7,8}.diff`, rebase log
    `/tmp/opencode/upstream-rebase-build3.log`; backups
    `/tmp/opencode/{config.yaml,llama-slot-wrapper.sh,opencode.json}.*`,
    `/tmp/opencode/config.yaml.before-muse-nmax15-20261219`.
    New models under `/var/home/fine/gitclones/llama.cpp/models/`.

## Trees

| tree | role |
|---|---|
| `/var/home/fine/gitclones/igpu-build` -> build in `/var/home/fine/gitclones/llama-cpp-860M/build-igpu/bin` | current baseline source/build: upstream `075e6c75d9` + **6 patches** + CI workflow (9 series commits), branch `igpu-next` HEAD `d830ee1d3`, build13526; dual Vulkan+HIP gfx1152; includes merged #32741 and #35153 |
| `$BENCH_SRC/llama-upstream-dual` | stock reference: clean detached `98c03e148c`, dual build 2026-12-16 |
| `$BENCH_SRC/llama-fork-dual` | prior `tools/kld-stream` worktree at `fca76e14b`; not the new baseline |
| `$BENCH_SRC/llama-igpu` | old release worktree at `igpu-20261217` (`3bbb570ad9`, 9 patches); do not use for new measurements |
| `$BENCH_SRC/llama-strix` | `halo-box/strix-llama.cpp` reference |
| `/var/home/fine/llama-swap/pr-worktrees/llama-pr-perplexity` | PR #34900 branch `pr/perplexity-stream` at `ef35ec7d8`; open, no comments/actions without owner approval |
| `/var/home/fine/llama-swap/pr-worktrees/llama-pr-mmvq-fq` | `_fq` fork branch `pr/mmvq-fq-rdna35` at `7d1bce3b3`; paused while PR #34900 is open |

## Traps worth carrying into a fresh context

- Never export sampling `TEMP` to llama-swap env (collides with standard temp
  dir; HIP OOM on model load). Use `SAMPLING_TEMP`.
- Never use `--fit` on ROCm here (serving passes `-ot`/tensor_buft_overrides`);
  size `-c` explicitly and read sysfs `mem_info_gtt_used` for headroom.
- `--fit` without `-ot`/`-c` is not representative; `hipMemGetInfo` is optimistic
  vs sysfs under load (`LLAMA-SWAP-FIT-2026-12-15.md`). Check GTT at 0.1 s
  samples; teardown frees lazily.
- `ppl --ub 1` on stock/upstream builds is not exempt from full-vocab logits
  reservation (16K OOM); streaming perplexity branch `tools/kld-stream`
  (`fca76e14b`) lifts the cap with identical PPL/logits at ub64.
- Perplexity width cap: keep perplexity at `-ub 512` (engram/PLE lazy mmap),
  no `-ub 2048` on 4-sequence batch (global OOM).
- A trace's per-token numbers must come from decode-only bins, not whole `tg`
  trace including depth fill. For non-indexer decode use
  `trace_bins.py --marker k_bin_bcast --decode --steps 128` and the last 128
  complete intervals; `--no-bins` alone includes fill.
- Default-off runtime `if (gate)` branches can change hot-kernel codegen even
  when off; check VGPR/scratch/codegen on both gates; prefer compile-time
  selection. Off-path existing device object metadata/disassembly must be
  compared with controlled path remap; path/no_device_code string differences
  are not codegen.
- `_fq` + `LLAMA_IDX_K_RAW=1` are the current shipped HIP suite env (old
  published `cfg1215r5`/`igpu-20261217` record had the since-dropped sparse-quant
  gate; do not reuse it as gate-on evidence).
- Free chat models are for mechanical work only, never measurements or
  defect-finding reviews.
- `bench/run.py` is the only measurement entry point; `tester` subagent is the
  only GPU owner; no build/CPU-heavy jobs during an arm. Use section numbers
  only for ISA references and no verbatim text in history/docs.
- `run.py op --case` passes the same string as a regex to `test-backend-ops -p`
  and as a literal substring to row selection; brackets/dots in shape fields
  can make that impossible. For perf-test selection add/use a bracket-free
  unique printed tag (iter28 used removable `iter28_tag=1..5`) and verify one
  row before timing. `run.py op` perf cases need an eval sibling for `--test`.
- **Stage-0 single-op microbench is not sufficient for attention decode
  kernels:** iter28 passed 1.16×/1.78× on synthetic `FLASH_ATTN_EXT` yet was
  +5.39% slower in the actual model decode trace and −1.16% e2e. Always run
  same-binary real-model trace/tg128 e2e before accepting, and stop on trace
  regression.
- Tier-4 loop-free traps already relevant: `run.py p` refuses depth >16384
  without `--allow-deep-trace` (64K trace previously crashed host; do not pass
  casually); `run.py k/ppl` do not record sclk, sample sysfs separately;
  `run.py k` with `--ub 1` exercises decode `Q=1`; `run.py server` GTT life
  cycle needs `--gtt-trace`.
