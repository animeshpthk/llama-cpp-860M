# Draft benefit on real chat prompts — 2026-12-19

Question: do Gemma MTP (`draft-mtp`) and Muse DFlash2 (`draft-dflash2`) pay for
their extra model/step cost on representative chat/code prompts, and how does
Muse DFlash `n_max7` compare with `n_max15`?

## Method

- Build: rebased baseline source `d830ee1d3` (upstream `075e6c75d9` + 6
  patches), `llama-server` sha256 `3e67cae6...`.
- Harness: `bench/run.py server` at commit `0e447c3ec`, new `--prompts-file
  bench/server_prompts.json --chat` mode: 8 prompts (Python implementation,
  Raft explanation, Go race fix, PostgreSQL query, code review, JSON tool
  object, Bash deploy script, DP knapsack) sent as user messages to
  `/v1/chat/completions` with `--jinja` and the real template (Gemma external
  template file; Muse embedded). Prompt strings are cycled across streams.
- Common flags: `pp 512` label (ignored for prompt file), `tg 64`, `reps 3`,
  `ignore_eos`, `q8_0/q8_0` KV, `GGML_CUDA_MMVQ_FQ=2 LLAMA_IDX_K_RAW=1`,
  `--gtt-trace`; ROCm0, gpu-first, no CPU-heavy jobs.
- Gemma: `Gemma4-26B-A4B-QAT-Q4_K_XL.gguf`, BF16 mmproj,
  `google-gemma-4-26B-it.jinja`, `ctx 32768`, MTP `n_max4` vs no draft at
  np1/np4/np8 (`gemma-real-{mtp,nodraft}-np{1,4,8}`).
- Muse: `Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf`, Q4 mmproj, `ctx 131072`, np1,
  no draft vs DFlash2 `n_max7` and `n_max15`
  (`muse-real-{dflash7,dflash15,nodraft}-np1`).
- Raw runs: `/var/home/fine/llama-swap/bench/direct/results/runs/<TAG>/`
  (summary.tsv, server log/jsonl, gtt trace); scratch logs
  `/tmp/opencode/draft-benefit/<TAG>.log`.

## Results

Gemma (wall aggregate decode t/s, mean ± sd of 3 reps):

| np | no draft | MTP `n_max4` | MTP delta | MTP prompt t/s vs no draft | GTT peak MTP / no draft |
|---:|---:|---:|---:|---|---|
| 1 | 23.89 ± 3.14 | **31.68 ± 7.29** | **+32.6 %** | 25.24 vs 19.04 | 16268 / 15897 MiB |
| 4 | 44.53 ± 3.67 | **51.11 ± 6.52** | **+14.8 %** | 52.51 vs 45.75 | 16604 / 16474 MiB |
| 8 | 51.11 ± 2.85 | **66.44 ± 6.63** | **+30.0 %** | 69.29 vs 53.30 | 17389 / 17151 MiB |

Gemma MTP acceptance by prompt was consistently high and repeatable across reps
(per-stream examples 0.566–0.842; `draft_n` 56–76, accepted 43–49); np1 prompt
0 was 0.842 (48/57, mean len 4.20). All arms exited 0, every stream predicted
64 tokens, `cache_n=0`.

Muse (np1, ctx131072, 3 reps):

| arm | decode t/s wall | delta vs no draft | prompt t/s | draft acceptance | mean len | GTT peak |
|---|---:|---:|---:|---:|---:|---:|
| no draft | 4.52 ± 0.12 | — | 13.29 | — | — | 17755 MiB |
| DFlash2 `n_max7` | 9.14 ± 0.75 | **2.02×** | 26.85 | 0.646 (51/79; rep3 50/86) | 5.25 | 20073 MiB |
| DFlash2 `n_max15` | **10.49 ± 1.03** | **2.32×** | 30.82 | 0.435 (54/124) | 7.00 | 20079 MiB |

Muse prompt_n at np1 was 188 (chat template included); every stream predicted
64 tokens, `cache_n=0`, all exit 0. `n_max15` beat `n_max7` by ~+14.8 % at
essentially identical GTT peak (~20.08 GiB) and same 8-slot-free headroom
(~2.8 GiB of 22.35 GiB).

## Verdict

- **Gemma MTP helps on real chat/code prompts at all measured widths** (+15 %
  to +33 % aggregate decode) for ~0.2–0.4 GiB GTT. Keep `draft-mtp n_max4`
  in GemmaChat.
- **Muse DFlash2 clearly helps** (~2.0–2.3× decode vs no draft) and `n_max15`
  is better than `n_max7`; update MuseChat `SPEC_DRAFT_N_MAX=7 -> 15`
  (kept q8_0 KV and `IMAGE_MAX_TOKENS=4096`).
- Caveat: the earlier synthetic `SERVER_WORDS` matrix reversed the Gemma
  conclusion (MTP slower at all np, acceptance 0–0.92 by rotation), so the
  synthetic server prompt must not be used for draft-acceptance decisions.
  Muse was measured at np1 on one prompt stream rotation; Gemma covers 8
  distinct prompts at np8. Vision/audio and very long agent histories remain
  unmeasured for draft benefit.
