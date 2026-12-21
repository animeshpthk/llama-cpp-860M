# TUNING-EVIDENCE — iter34

Raw evidence for `muse-adaptive-draft-length`. Tester is the only GPU owner;
all GPU rows use `bench/run.py` under `gpu-first` / `performance` with no
build or CPU-heavy job concurrent. This file records the pre-GPU Tier-0 proof
and the reviewer-required controlled-equivalence exception before Stage 1.

## Stage 0 baseline probes (no source change, base `d830ee1d3`)

Host preconditions verified: `tuned-adm active` = `gpu-first`,
`/sys/firmware/acpi/platform_profile` = `performance`, no busy GPU jobs,
`BENCH_ALLOW_BUSY` unset. Binary:
`/var/home/fine/gitclones/llama-cpp-860M/build-igpu/bin/llama-server`
sha256 `3e67cae615cb7b991331d6967e2ebeb102845087ef7eacfa517b98651758f145`.

| tag | prompt_n | prompt_ms | predicted_ms | predicted t/s | draft_n / accepted | mean len | acc/pos | digest sha256 | GTT peak / headroom |
|---|---:|---:|---:|---:|---:|---:|---|---|---|
| `iter34-s0-fixed15-d16k` | 16389 | 173198.041 | 9113.95 | 6.91248 | 306 / 40 | 2.82 | 0.818,0.455,0.318,0.136,0.091 | `2e2f13fc...cb722f` | 22188.7 / 699.5 MiB |
| `iter34-s0-fixed5-d16k` | 16389 | 180617.794 | 8107.57 | 7.77052 | 108 / 40 | 2.82 | 0.818,0.455,0.318,0.136,0.091 | `2e2f13fc...cb722f` | 22886.1 / 2.1 MiB |
| `iter34-s0-fixed15-d64k` | 65503 | 779814.10 | 10500.728 | 5.99958 | 306 / 40 | 2.82 | 0.818,0.455,0.364,0.182,0... | `2e2f13fc...cb722f` | 22798.2 / 89.9 MiB |
| `iter34-s0-fixed5-d64k` | 65503 | 778594.073 | 10528.832 | 5.98357 | 128 / 36 | 2.38 | 0.692,0.346,0.269,0.038,0.038 | `2e2f13fc...cb722f` | 22092.2 / 796.0 MiB |

Digests identical across all four arms. d16K fixed5 decode +12.4 %; d64K
fixed5 −0.27 % (within noise). Full logs/JSONL/profile/GTT under
`$BENCH_ROOT/results/runs/iter34-s0-{fixed15,fixed5}-{d16k,d64k}/`.
Raw checkpoint logs `/tmp/opencode/iter34/s0b-fixed15.log` and
`s0b-fixed5.log`.

## Tier-0 build/static proof and controlled-equivalence exception (before Stage 1 GPU)

Candidate worktree `/var/home/fine/llama-swap/bench/direct/src/llama-iter34`
branch `iter34-muse-adaptive-draft` at `d830ee1d3`; host/common diff only
(`common/common.h`, `common/arg.cpp`, `common/speculative.cpp`), diff
`/tmp/opencode/iter34.diff` sha256
`6f8abf1159b7a419b50e582a1f8072ef7b4b86bca811f0d95a0b1aafae618953`
(3 files, +135/−5); no `ggml/`, model, shader, CMake, harness or config change.
Build canonical dual Vulkan+HIP in `steambox`, rc0; candidate
`llama-server` sha256
`3308e57ef1098e9792b338fd4bd8d4c4a7b63987d66433e4a4093aa7985295e7`.
Static proof `/tmp/opencode/iter34-objcmp.txt`: object set 174/174, outer
`.text` 174/174 equal, device metadata 164/164 equal, controlled device symbol
sets 164/164 equal, device `.text` 164/164 equal (82 raw + 80 exact
`-fmacro-prefix-map` recompiles with `fails=0` in
`/tmp/opencode/iter34-remap-run.log`, + 2 `CONTROLLED_PASS_CUID_LAYOUT`; no
failures).

**Reviewer-required controlled equivalence exception:** the plan's literal
"sentence `libggml-hip.so` SHA unchanged" is not met (baseline
`1db9ef3d3268b67b4f12b67a5b37e246252aabbe11e1d0f3503d282f983a5aeb`; candidate
`3c5d43ca1088d4738dade68283275fef33eff930a8c55604832176702f52a3b9`). The
difference is only embedded worktree absolute path/compiler CUID metadata
(candidate path 20 bytes longer; `/tmp/opencode/iter34-libggml-hip.txt`);
174/174 object proof establishes unchanged device code/metadata/symbols/text
(`/tmp/opencode/iter34-remap/fail-explanation.txt` for the 2 controlled CUID
layout objects). Accepted as controlled Tier-0 equivalence for Stage 1; no
source change.

## Stage 1 — candidate screens (candidate `llama-server` sha256 `3308e57e...`)

Host preconditions verified each session (`gpu-first`, `performance`, no busy
jobs, `BENCH_ALLOW_BUSY` unset). All four arms exited 0; no OOM/abort.

### Stage 1a shallow real-chat (off-a, on-a, on-b, off-b)

`--chat --prompts-file bench/server_prompts.json --ignore-eos --tg 64 --reps 3
--np 1 --ctx 393216 --kv q8_0 --lv 4 --spec-profile --gtt-trace`, env gates
`GGML_CUDA_MMVQ_FQ=2 LLAMA_IDX_K_RAW=1 LLAMA_ARG_SPEC_DRAFT_ADAPTIVE=<0|1>`;
tags `iter34-s1-shallow-{off-a,on-a,on-b,off-b}`; ~3 min wall.

- summary `value`: off `10.56/10.51`, on `10.57/10.72`; paired means
  **10.535 → 10.645 t/s (+1.04 %)**.
- JSONL `predicted_per_second` arm means off `18.450/18.493`, on
  `18.536/18.656`; paired mean **+0.68 %**, both directions positive
  (per-rep JSONL off/on tables in raw logs).
- `message_sha256` identical for every prompt/rep in all four arms
  (`ddcd4fff...` rep1/rep3, `1345decc...` rep2), matching iter30 baseline
  shallow digests.
- lv4 identical all arms: `gen_tokens=326`, `gen_drafts=27` → mean drafted
  tokens/round **12.074**; `acc_tokens=162`, acceptance **0.49693**
  (`162/326`); `mean_acc_len=7.0`; all `acc_rate_per_pos` tails min `0.222`
  > floor `0.10`, so policy stayed at width 15 (inactive shallow guard).
- Adaptive INFO line only on env=1 arms (`init: adaptive draft length:
  per-position EMA alpha=0.25 floor=0.10 probe=0.25 n_max=15`, line 396).
- Graph reuse 5/10/14, reallocs `0/0` all arms. GTT steady p90 ~22,050-22,114
  MiB; one single-0.1 s transient sample on on-a peaked 22,819.8 MiB (host
  noise; no OOM); baseline 45.8-47.9 MiB. Full traces/logs under
  `$BENCH_ROOT/results/runs/iter34-s1-shallow-*/`.

### Stage 1b d16K screen (off-a, on-a, on-b, off-b)

`--chat --ignore-eos --tg 64 --reps 1 --depth-prompt 16384 --prompt-source
bench/results/corpus-large.txt --np 1 --ctx 393216 --kv q8_0 --lv 4
--spec-profile --gtt-trace`, same env arms; tags
`iter34-s1-d16k-{off-a,on-a,on-b,off-b}`; prompt_n 16389 all; wall ~181 s each.

| tag | prompt_ms | predicted_ms | pps | draft_n | accepted | gen_tokens/gen_drafts | digest |
|---|---:|---:|---:|---:|---:|---:|---|
| off-a | 171511.232 | 9650.096 | 6.52843 | 306 | 40 | 13.909 (306/22) | `2e2f13fc...` |
| on-a | 171516.167 | 9212.428 | 6.83859 | 187 | 40 | 8.500 (187/22) | `2e2f13fc...` |
| on-b | 171832.785 | 9236.840 | 6.82051 | 187 | 40 | 8.500 (187/22) | `2e2f13fc...` |
| off-b | 171743.276 | 9275.889 | 6.79180 | 306 | 40 | 13.909 (306/22) | `2e2f13fc...` |

- Decode paired mean **6.6601 → 6.8296 t/s (+2.544 %)**, both directions
  positive (+4.75 % off-a→on-a, +0.423 % off-b→on-b).
- Prompt guard mean `prompt_ms` **+0.0275 %** (171627.3 → 171674.5 ms; within
  0.5 %).
- Policy active only on arms: INFO line line 396; `gen_tokens/gen_drafts`
  13.909 → 8.500; `acc_rate_per_pos` on `[0.818,0.455,0.364,0.136,0.045]`
  vs off `[0.818,0.455,0.318,0.136,0.091]`; accepted 40 both; mean len 2.82
  both; digests identical all four arms.
- Graph reuse 17 off / 18 on, reallocs `0/0` all; GTT p90 ~22,114 MiB all
  (single-sample ~22,884 MiB transients on off-a/on-b/off-b; no OOM);
  logs under `$BENCH_ROOT/results/runs/iter34-s1-d16k-*/`.

## Tier 0 — correctness/numerics (candidate `llama-perplexity` sha256 `495f1078...`)

- Gemma Q4_K_XL generic KLD (`ctx512 chunks4 ub512 q8_0`, gates
  `GGML_CUDA_MMVQ_FQ=2 LLAMA_IDX_K_RAW=1`), baseline vs candidate-off,
  baseline vs candidate-on (reused base logits), candidate same-binary off
  vs on: all three identical — **Mean KLD -0.000000**, **Max KLD 0.000038**,
  **99.9% 0.000038**, **top-p 100.000 %**, **PPL 2409.272613**.
  Tags `iter34-t0-gemma-kld-{base-off,base-on,samebin}`; logs under
  `$BENCH_ROOT/results/runs/iter34-t0-gemma-kld-*/`.
- E4B safe decode PPL (`ctx4096 ub1 chunks1 q8_0`), candidate off vs on:
  both **45.9449 ± 3.84970**. Tags `iter34-t0-e4b-ppl-{off,on}`.
  No 12K PPL run.

## Stage 2/Tier 1 — deep d64K paired block (first block; no second block)

`--chat --ignore-eos --tg 64 --reps 1 --depth-prompt 65504 --prompt-source
bench/results/corpus-large.txt --np 1 --ctx 393216 --kv q8_0 --lv 4
--spec-profile --gtt-trace`, env arms; tags
`iter34-t1-deep-{off-a,on-a,on-b,off-b}`; prompt_n 65503 all; wall
814/794/797/810 s (~53.6 min total).

| tag | prompt_ms | predicted_ms | pps | draft_n | accepted | gen_tokens/gen_drafts | digest |
|---|---:|---:|---:|---:|---:|---:|---|
| off-a | 803470.121 | 10836.101 | 5.81390 | 306 | 40 | 13.909 (306/22) | `2e2f13fc...` |
| on-a | 782870.122 | 11401.271 | 5.52570 | 194 | 37 | 7.760 (194/25) | `2e2f13fc...` |
| on-b | 785134.462 | 11436.317 | 5.50877 | 194 | 37 | 7.760 (194/25) | `2e2f13fc...` |
| off-b | 798982.214 | 10828.709 | 5.81787 | 306 | 40 | 13.909 (306/22) | `2e2f13fc...` |

- **Decode paired mean 5.81588 → 5.51723 t/s (−5.135 %)**; both directions
  negative (−4.957 % off-a→on-a, −5.313 % off-b→on-b); predicted_ms mean
  10832.4 → 11418.8 ms (+5.413 %). Per-round time 492.4 → 456.8 ms, but
  calls/rounds increased 22 → 25 while accepted tokens fell 40 → 37.
- Prompt median-ish: `prompt_ms` mean 801226 → 784002 ms (−2.15 %, on faster;
  no guard regression).
- lv4 on `acc_rate_per_pos` `[0.720,0.440,0.280,0.040]` vs off
  `[0.818,0.455,0.364,0.182]`; accepted 40 → 37; mean acc len 2.82 → 2.48;
  draft acceptance 0.1307 → 0.1907 (per draft token); `dur_draft_ms` 1656/1689
  off vs 2132/2200 on; adaptive INFO only on arms; all digests identical
  `2e2f13fc45c4be4bee74d4842962da4c664086f3dd112c88bfb4c65f03cb722f`.
- Graph reuse 16 off vs 18 on; reallocs `0/0` all. GTT: peaks 22884.6/22472.5/
  22886.5/22883.8 MiB (off-a/on-a/on-b/off-b), all under no-OOM; on-a had a
  sustained (~17.8 s) 22472.5 MiB peak, others single-sample load spikes;
  p90 off-a/off-b 22114.5/22395.0, on-a/on-b 22295.4/22413.6 MiB.
- Logs under `$BENCH_ROOT/results/runs/iter34-t1-deep-*/`; checkpoints
  `/tmp/opencode/iter34/t1-{off-a,on-a,on-b,off-b}.log`.

## Outcome

Acceptance criteria not met: Path 1 requires deep paired mean ≥ +5 % and both
directions positive (observed −5.135 %, both negative); Path 2 requires ≥
+0.5 % both directions positive (also failed). No second block needed
(not near the +0.5 % threshold). **Reject/no production patch**; do not tune
alpha/floor/probe; record result and re-rank.
