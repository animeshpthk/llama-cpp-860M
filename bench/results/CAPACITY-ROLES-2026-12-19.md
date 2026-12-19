# Production context capacity: Gemma 4×128K, Muse 1×384K — 2026-12-19

Question: do the proposed production profiles fit on 22.35 GiB GTT with
headroom — Gemma-4-26B 4 slots × 131072 and Muse Glimmer 1.5 1 slot × 393216?

## Method

- Rebased baseline source `d830ee1d3`; `llama-server` sha256 `3e67cae6...`;
  tests via `bench/run.py server` with `--prompts-file bench/server_prompts.json
  --chat --pp 512 --tg 8 --reps 1 --ignore-eos --env GGML_CUDA_MMVQ_FQ=2
  --env LLAMA_IDX_K_RAW=1 --gtt-trace`, q8_0/q8_0 KV, ROCm0, gpu-first.
- Gemma: Gemma4-26B-A4B-QAT-Q4_K_XL, BF16 mmproj, Gemma chat template, MTP
  `draft-mtp n_max4`, `--np 4 --ctx 524288`.
- Muse: Muse-Glimmer-1.5-30B-UD-Q4_K_XL, Q4 mmproj, DFlash2 `n_max15`,
  `--np 1 --ctx 393216`.
- Total GTT = 24,000,000,000 B (22.35 GiB / 22,888 MiB).

## Results

### Gemma 4×128K (`gemma-np4-128k-full`)
- Exit 0; log `n_slots = 4, n_ctx_slot = 131072, kv_unified = 'false'`.
- No context-overflow warning (MTP draft metadata is 131072, matching slot).
- GTT peak **22,954,242,048 B = 21,890.9 MiB** (95.64 %), peak headroom
  **1,045,757,952 B = 997.3 MiB (~0.97 GiB)**; tail median 22,717,263,872 B,
  tail headroom 1,282,736,128 B (~1.20 GiB).
- Per-stream predicted_n 8, prompt_n 51/50/95/67, draft_n 5/accepted 5 each,
  cache_n 0. sclk 1336/2814 MHz.
- Log: `/var/home/fine/llama-swap/bench/direct/results/runs/gemma-np4-128k-full/`.

### Muse 1×384K (`muse-ctx384k-full`)
- Exit 0; log `n_slots = 1, n_ctx_slot = 393216, kv_unified = 'false'`.
- No context-overflow warning; DFlash metadata supports 1M.
- GTT peak **23,251,152,896 B = 22,174.0 MiB** (96.88 %), peak headroom
  **748,847,104 B = 714.2 MiB (~0.70 GiB)**; tail median 23,126,147,072 B,
  tail headroom 873,852,928 B (~0.83 GiB).
- prompt_n 188, predicted_n 8, draft_n 9/accepted 5, cache_n 0. sclk
  1439/2614 MHz.
- Log: `/var/home/fine/llama-swap/bench/direct/results/runs/muse-ctx384k-full/`.

## Verdict and config

Both fit within the 512 MiB–1 GiB-ish target band:
- Gemma 4×128K leaves ~1.0 GiB at peak (~1.2 GiB at tail) and matched MTP
  draft context metadata; set `GemmaChat PARALLEL=4 CTX=524288` (per-slot
  131072).
- Muse 1×384K leaves ~0.70 GiB at peak (~0.83 GiB tail); set `MuseChat
  CTX=393216` (PARALLEL=1, DFlash `n_max15`, `IMAGE_MAX_TOKENS=4096`).
- Caveat: the Muse probe loaded mmproj but did not send an image at 384K; the
  4K-image-token path transient allocation has not been measured at this
  context and should be smoked before relying on large vision inputs.
- Role split: Muse master/vision/long; Qwen4 technical/programming specialist
  (tightest memory headroom, e.g. QwenAgentLong ctx225280 ~174 MiB on earlier
  run); Gemma 4×128K parallel breadth workers (fast, weaker technical depth
  than Qwen); E4B only for audio/lightweight use.

Configs updated 2026-12-19 in `/var/home/fine/llama-swap/config/config.yaml`
(backup `/tmp/opencode/config.yaml.before-capacity-roles-20261219`); llama-swap
restarted, both models listed, running empty.
