# llama-swap long-context HIP smoke — near-200K prompt + decode (2026-12-15)

Status: **passed**. All three long-context profiles load and serve a cold
near-200K (or 128K control) prompt with 8 decode tokens on HIP, under
`MemoryMax=27G`, with no ROCm errors or OOM. This closes the remaining
long-context item of Task 1.

## Setup

- Binary: `llama-fork-dual` `89504443d`,
  `/var/home/fine/llama-swap/bench/direct/src/llama-fork-dual/build/bin/llama-server`,
  sha256 `e10b28fcbf3a8600d3ab3d9507bfb4ccd9f5502bd9f8a7e0ab96b9851eaae096`.
- Host: `gpu-first`, `platform_profile=performance`; baseline GTT
  `111,267,840 B` (106.1 MiB) / total `24,000,000,000 B`; VRAM baseline
  `285,798,400 B`; no other model/fit job running.
- Every run: direct `llama-server` with the **exact profile flags** inside
  `systemd-run --user --scope -p MemoryMax=27G`, minimal env without `TEMP`,
  fresh empty slot dirs under `/tmp/opencode/longctx-smoke2/cache{A,B,C}` (no
  stale-slot restore). GTT/VRAM sampled at 1 Hz during load and request.
- Prompt: deterministic prefix of `bench/results/corpus-large.txt` plus
  `\n\nReply with the single word OK.`, sized with `/tokenize` to ~199,500 raw
  tokens (near 200K) for QwenAgentLong/GrootChat and ~125,500 for QwenChat
  control. Request: `POST /v1/chat/completions`, `max_tokens=8`,
  `temperature=0`, non-streaming, HTTP timeout 3600 s. Smoke only — no timing
  matrix, no repeated rounds.

## Results

| profile | flags summary | raw / prompt tokens | load s | request s | prefill tok/s | decode 8 tok | GTT peak | headroom | VmHWM |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A QwenAgentLong | `-c 225280 -ub 256`, q8_0 KV, `--cache-ram 0`, `-ot per_layer_token_embd=CPU`, `-lm mmap -lzm on`, gates on | 199,493 / **199,515** | 16.19 | 827.77 | 241.20 | 382.1 ms / 18.32 tok/s | 22,713.87 MiB (22.182 GiB) | **174.31 MiB** | 19,685,876 kB |
| B GrootChat | `-ctx 262144`, bf16 KV, `-np 2 --kv-unified`, `draft-mtp,ngram-mod`, `--spec-draft-n-max 2` | 199,493 / **199,503** | 7.07 | 1542.77 | 129.40 | 762.6 ms / 9.18 tok/s | 18,170.45 MiB (17.745 GiB) | **4,717.73 MiB** | 1,727,200 kB |
| C QwenChat 128K | `-c 131072 -ub 512`, q8_0 KV, `--cache-ram 1024`, `-ot per_layer_token_embd=CPU`, `-lm mmap -lzm on`, gates on | 125,502 / **125,524** | 19.10 | 454.15 | 276.68 | 349.9 ms / 20.01 tok/s | 21,415.02 MiB (20.913 GiB) | **1,473.16 MiB** | 19,671,020 kB |

All three: HTTP 200, `/health` 200, `finish_reason=length` (`max_tokens=8`
spent in non-empty `reasoning_content`, so decode ran), `cached_tokens=0`,
`cache_n=0` (cold prompt), `prompt_n` equals usage `prompt_tokens`; zero
`ROCm error` / `out of memory` / `abort` log hits; SIGTERM returncode 0 and
GTT returned to baseline after each run.

Exact log lines:

```
A: 0.15.287.449 I srv load_model: initializing, n_slots = 1, n_ctx_slot = 225280
A: 14.04.513.037 I slot print_timing: id 0 | task 0 | prompt eval time = 827192.59 ms / 199515 tokens (241.20 tokens per second)
B: 0.06.599.652 I srv load_model: initializing, n_slots = 2, n_ctx_slot = 262144, kv_unified = 'true'
B: 25.50.818.837 I slot print_timing: id 0 | task 0 | prompt eval time = 1541715.88 ms / 199503 tokens (129.40 tokens per second)
C: 0.18.261.738 I srv load_model: initializing, n_slots = 1, n_ctx_slot = 131072
C: 7.53.585.003 I slot print_timing: id 0 | task 0 | prompt eval time = 453673.74 ms / 125524 tokens (276.68 tokens per second)
```

## GTT / memory notes

- **QwenAgentLong (`-c 225280`) is viable but tight.** Its peak during the
  199.5K prompt was `23,817,220,096 B = 22,713.87 MiB`, leaving **174.31 MiB**
  of the 24 GB GTT pool at the 111 MB desktop baseline; VmHWM was 19.69 GB
  under the 27G host cap. Loaded GTT was 23,714,267,136 B; prompt processing
  added ~103 MB. In a separate fit run with a 366 MB desktop baseline, load
  alone peaked at 23,996,116,992 B (3.7 MiB headroom), so 225,280 is the
  configured maximum and works here, but leaves little tolerance for extra
  desktop GTT use.
- GrootChat (`-c 262144`) has 4.61 GiB GTT headroom; QwenChat (`-c 131072`)
  has 1.44 GiB. Both processed cold prompts and decoded without issue.
- The ~241 t/s QwenAgentLong and ~129 t/s GrootChat prefill rates at 200K are
  observations of this smoke, not headline numbers.

## Verdict

Long context works on HIP for the configured llama-swap profiles. Maximum
viable contexts recorded for the tested flags: **225,280** (QwenAgentLong,
174.3 MiB headroom at 111 MB baseline), **262,144** (GrootChat, 4,718 MiB
headroom), and **131,072** (QwenChat 128K control, 1,473 MiB headroom).
Task 1 (llama-swap HIP bring-up, multimodality, long context, fit RCA) is
complete.

Raw artifacts: `/tmp/opencode/longctx-smoke2/` (ephemeral: `A_*`, `B_*`, `C_*`
result JSON/log/GTT CSV/response JSON, configs, driver).
