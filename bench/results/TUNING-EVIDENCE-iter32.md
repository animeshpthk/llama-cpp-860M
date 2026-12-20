# TUNING-EVIDENCE — iter32 (Tier-0 GPU matrix)

Raw evidence only; no verdict or interpretation.

## Environment / preconditions

- Date: 2026-12-20 (IST +0530).
- GPU owner: tester subagent alone; all runs sequential (`bench/run.py` only), `BENCH_ALLOW_BUSY` never set.
- Pre-run checks:
  - `pgrep -af "[l]lama-bench|[l]lama-perplexity|[l]lama-server|[l]lama-mtmd-cli|[r]ocprofv3"` → empty.
  - `tuned-adm active` → `Current active profile: gpu-first`.
  - `/sys/firmware/acpi/platform_profile` → `performance`.
  - Busy-hog check (`ninja|cc1plus|hipcc|llama-quantize|xz|zstd`) → none.
- Post-run checks (after last run):
  - same llama/rocprofv3 pgrep → empty.
  - `tuned-adm active` → `gpu-first`; `/sys/firmware/acpi/platform_profile` → `performance`.
  - busy-hog check → none.
- ROCm runtime: `run.py` default bundle (`/var/home/fine/llama-swap/bench/direct/dist/rocm`); host runs via `distrobox steambox` (`run.py host` hardcodes `RUNTIME_CONTAINER`).
- Memory guard: `run.py` default (`MemoryMax=27G` / `MemorySwapMax=0`).
- `BENCH_MODEL` default for host, server, `b`, and invalid-env runs: `/var/home/fine/gitclones/llama.cpp/models/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf` (from `.env`).
- Plan item 1 (build proof / static object comparison) was not rerun here by instruction; implementer artifacts remain at `/tmp/opencode/iter32-build-revise.log`, `/tmp/opencode/iter32-objcmp.txt`, `/tmp/opencode/iter32-remap/`.

### Candidate binaries

`BIN=/var/home/fine/llama-swap/bench/direct/src/llama-iter32/build/bin`

`sha256sum`:

```
2c78704688e73bf474f725edd0a689e82538bb3ec3437ebc3b7b3a2ade5d8a38  /var/home/fine/llama-swap/bench/direct/src/llama-iter32/build/bin/llama-bench
e6792b57a2f156a0733516ba5da65326ad06dd1546e11253113da82641678fef  /var/home/fine/llama-swap/bench/direct/src/llama-iter32/build/bin/llama-perplexity
232918b68d078a72df42321f802dedc7f9f3f1e0e40a9f7fc49473d92266eaa4  /var/home/fine/llama-swap/bench/direct/src/llama-iter32/build/bin/llama-server
2a6fb1bed9d82c09e32a60ae69e3c1247968f369b5df398811a585fed57ab472  /var/home/fine/llama-swap/bench/direct/src/llama-iter32/build/bin/test-backend-ops
```

- Logs report `build: d830ee1d3 (13526)`; `run.py` `summary.tsv` `sha` column reads `d830ee1d37c6+dirty` for every run below.
- `libllama.so.1.2.0` exists at `$BIN/libllama.so.1.2.0` (6,550,120 bytes, mtime Dec 20 13:18).

Fixed env on all Qwen4 arms: `GGML_CUDA_MMVQ_FQ=2 LLAMA_IDX_K_RAW=1`; arm `LLAMA_PLE_ADVISE=1` (control), `=2` (candidate), `=0` (diagnostic).

## Exit status summary

All commands below returned `EXIT_RC=0`: 1 KLD, 2 PPL, 2 server, 2 op-test, 1 invalid-env abs, 10 host captures, 4 quick `b abs` = 22/22 runs rc0.

---

## Item 2 — Gemma 26B Q4_K_XL same-binary KLD control

Command:

```bash
BIN=/var/home/fine/llama-swap/bench/direct/src/llama-iter32/build/bin
BENCH_MODEL=/var/home/fine/gitclones/llama.cpp/models/Gemma4-26B-A4B-QAT-Q4_K_XL.gguf \
bench/run.py k iter32-t0-gemma-kld "$BIN/llama-perplexity" "$BIN/llama-perplexity" \
  --ctx 512 --chunks 4 --ub 512 --kv q8_0 --dev ROCm0 \
  --env-base GGML_CUDA_MMVQ_FQ=2 --env-base LLAMA_IDX_K_RAW=1 --env-base LLAMA_PLE_ADVISE=1 \
  --env-test GGML_CUDA_MMVQ_FQ=2 --env-test LLAMA_IDX_K_RAW=1 --env-test LLAMA_PLE_ADVISE=2
```

- Exit status: `0`.
- Tag: `iter32-t0-gemma-kld`.
- Logs: `/var/home/fine/llama-swap/bench/direct/results/runs/iter32-t0-gemma-kld/kld-base.log`, `.../kld-test.log`, `.../summary.tsv`.
- Saved base logits: `/var/home/fine/llama-swap/bench/direct/results/kld-base-iter32-t0-gemma-kld.kld` (534,790,132 bytes).
- `summary.tsv` row: kind `kld`, shape `ctx512-chunks4`, reps 4, value `-0.000000`, sd `0.000038`, bin `llama-perplexity/llama-perplexity`, sha `d830ee1d37c6+dirty`, sclk `` (blank), note `base=GGML_CUDA_MMVQ_FQ=2,LLAMA_IDX_K_RAW=1,LLAMA_PLE_ADVISE=1 test=GGML_CUDA_MMVQ_FQ=2,LLAMA_IDX_K_RAW=1,LLAMA_PLE_ADVISE=2`.
- Base log (`kld-base.log`): `Final estimate: PPL = 2409.2726 +/- 434.07668`; per-chunk `[1]1101.6039,[2]1427.4582,[3]2054.5619,[4]2409.2726,`.
- Test log (`kld-test.log`) KLD/PPL lines:
  - `Mean PPL(Q)                   : 2409.272613 ± 434.076677`
  - `Mean PPL(base)                : 1922.802761 ± 317.015953`
  - `Mean PPL(Q)/PPL(base)         :   1.253000 ±   0.046531`
  - `Mean PPL(Q)-PPL(base)         : 486.469852 ± 137.868464`
  - `Mean    KLD:  -0.000000 ±   0.000000`
  - `Maximum KLD:   0.000038`
  - `99.9%   KLD:   0.000038`
  - `99.0%   KLD:   0.000030`
  - `Median  KLD:   0.000000`
  - `Same top p: 100.000 ± 0.000 %`
- sclk: not recorded by `run.py` for `kld` (summary column blank).

## Item 3 — E4B safe decode-path PPL controls

Commands:

```bash
BENCH_MODEL=/var/home/fine/gitclones/llama.cpp/models/gemma-4-E4B-it-qat-UD-Q4_K_XL.gguf \
bench/run.py ppl iter32-t0-e4b-adv1 "$BIN/llama-perplexity" --ctx 4096 --ub 1 --chunks 1 --kv q8_0 --dev ROCm0 \
  --env GGML_CUDA_MMVQ_FQ=2 --env LLAMA_IDX_K_RAW=1 --env LLAMA_PLE_ADVISE=1
BENCH_MODEL=/var/home/fine/gitclones/llama.cpp/models/gemma-4-E4B-it-qat-UD-Q4_K_XL.gguf \
bench/run.py ppl iter32-t0-e4b-adv2 "$BIN/llama-perplexity" --ctx 4096 --ub 1 --chunks 1 --kv q8_0 --dev ROCm0 \
  --env GGML_CUDA_MMVQ_FQ=2 --env LLAMA_IDX_K_RAW=1 --env LLAMA_PLE_ADVISE=2
```

| tag | env `LLAMA_PLE_ADVISE` | exit | value (PPL) | sd | sclk | log |
|---|---:|---:|---:|---:|---|---|
| `iter32-t0-e4b-adv1` | 1 | 0 | 45.9449 | 3.84970 | (blank) | `/var/home/fine/llama-swap/bench/direct/results/runs/iter32-t0-e4b-adv1/ppl-ctx4096-ub1-chunks1.log` |
| `iter32-t0-e4b-adv2` | 2 | 0 | 45.9449 | 3.84970 | (blank) | `/var/home/fine/llama-swap/bench/direct/results/runs/iter32-t0-e4b-adv2/ppl-ctx4096-ub1-chunks1.log` |

- Both logs report `Final estimate: PPL = 45.9449 +/- 3.84970`.
- `summary.tsv`: both kind `ppl`, shape `ctx4096-ub1-chunks1`, reps 1, bin `llama-perplexity`, sha `d830ee1d37c6+dirty`, sclk blank; note records `env=GGML_CUDA_MMVQ_FQ=2,LLAMA_IDX_K_RAW=1,LLAMA_PLE_ADVISE=1` / `=2`.

## Item 4 — Qwen4 greedy server exactness

Commands:

```bash
bench/run.py server iter32-t0-qwen-greedy-adv1 "$BIN/llama-server" --np 1 --ctx 4096 --pp 512 --tg 64 --reps 1 --dev ROCm0 --gtt-trace \
  --env GGML_CUDA_MMVQ_FQ=2 --env LLAMA_IDX_K_RAW=1 --env LLAMA_PLE_ADVISE=1
bench/run.py server iter32-t0-qwen-greedy-adv2 "$BIN/llama-server" --np 1 --ctx 4096 --pp 512 --tg 64 --reps 1 --dev ROCm0 --gtt-trace \
  --env GGML_CUDA_MMVQ_FQ=2 --env LLAMA_IDX_K_RAW=1 --env LLAMA_PLE_ADVISE=2
```

- `iter32-t0-qwen-greedy-adv1` (exit 0): decode 11.08 ± 0.00 t/s, prompt 73.21 t/s, sclk `1916/2938MHz`, `gtt_base=276.8MiB gtt_peak=19394.4MiB gtt_tail=19394.4MiB`.
  - JSONL: `.../iter32-t0-qwen-greedy-adv1/server-np1-kvu0-cr0-distinct-ctx4096-pp512-tg64-20261220-133425.jsonl`
  - Log: `.../iter32-t0-qwen-greedy-adv1/server-np1-kvu0-cr0-distinct-ctx4096-pp512-tg64-20261220-133425.log`
  - GTT trace: `.../iter32-t0-qwen-greedy-adv1/gtt-trace-np1-kvu0-cr0-distinct-ctx4096-pp512-tg64.json`
  - JSONL: `stream=0 wall_s=5.7573 prompt_n=423 predicted_n=64 cache_n=0 predicted_per_second=22.061496245693633 round_agg_decode_tps=11.076 round_agg_prompt_tps=73.206 round_latency_mean_s=5.7573 round_latency_max_s=5.7573`
- `iter32-t0-qwen-greedy-adv2` (exit 0): decode 11.22 ± 0.00 t/s, prompt 74.14 t/s, sclk `1951/2929MHz`, `gtt_base=228.5MiB gtt_peak=19451.8MiB gtt_tail=19451.8MiB`.
  - JSONL: `.../iter32-t0-qwen-greedy-adv2/server-np1-kvu0-cr0-distinct-ctx4096-pp512-tg64-20261220-133505.jsonl`
  - Log: `.../iter32-t0-qwen-greedy-adv2/server-np1-kvu0-cr0-distinct-ctx4096-pp512-tg64-20261220-133505.log`
  - GTT trace: `.../iter32-t0-qwen-greedy-adv2/gtt-trace-np1-kvu0-cr0-distinct-ctx4096-pp512-tg64.json`
  - JSONL: `stream=0 wall_s=5.686 prompt_n=423 predicted_n=64 cache_n=0 predicted_per_second=21.862436690027085 round_agg_decode_tps=11.218 round_agg_prompt_tps=74.144 round_latency_mean_s=5.686 round_latency_max_s=5.686`
- Digest comparison (both arms identical):
  - `content_sha256`: `04eca1238ca89c3e7f63cb5893d04203b0adfe8f90f01aef912e9314fbc24c1c`
  - `content_len`: `340`
  - `predicted_n`: `64`
  - `tokens_sha256`: `4f53cda18c2baa0c0354bb5f9a3ecbe5ed12ab4d8e11ba873c2f11161202b945`
- `summary.tsv` shape `np1-kvu0-cr0-distinct-ctx4096-pp512-tg64`, reps 1, device `ROCm0`, bin `llama-server`, sha `d830ee1d37c6+dirty`.

## Item 5 — `test-backend-ops` GET_ROWS correctness

Commands:

```bash
bench/run.py op iter32-t0-getrows-adv1 "$BIN/test-backend-ops" GET_ROWS --test --dev ROCm0 \
  --env GGML_CUDA_MMVQ_FQ=2 --env LLAMA_IDX_K_RAW=1 --env LLAMA_PLE_ADVISE=1
bench/run.py op iter32-t0-getrows-adv2 "$BIN/test-backend-ops" GET_ROWS --test --dev ROCm0 \
  --env GGML_CUDA_MMVQ_FQ=2 --env LLAMA_IDX_K_RAW=1 --env LLAMA_PLE_ADVISE=2
```

| tag | exit | result | sclk (summary) | log |
|---|---:|---|---|---|
| `iter32-t0-getrows-adv1` | 0 | `258/258 tests passed`; `Backend ROCm0: OK`; `3/3 backends passed` | `sclk 990/1966MHz` | `/var/home/fine/llama-swap/bench/direct/results/runs/iter32-t0-getrows-adv1/op-GET_ROWS.log` |
| `iter32-t0-getrows-adv2` | 0 | `258/258 tests passed`; `Backend ROCm0: OK`; `3/3 backends passed` | `sclk 936/1851MHz` | `/var/home/fine/llama-swap/bench/direct/results/runs/iter32-t0-getrows-adv2/op-GET_ROWS.log` |

- `summary.tsv`: kind `op-test`, shape `GET_ROWS`, reps 1, value `258/258`, sd `passed`, bin `test-backend-ops`, sha `d830ee1d37c6+dirty`.

## Item 6 — Invalid `LLAMA_PLE_ADVISE=abc`

Command:

```bash
bench/run.py b abs iter32-t0-invalid-adv "$BIN/llama-bench" 0 --pp 0 --tg 8 --reps 1 --dev ROCm0 \
  --env GGML_CUDA_MMVQ_FQ=2 --env LLAMA_IDX_K_RAW=1 --env LLAMA_PLE_ADVISE=abc
```

- Exit status: `0`.
- Tag: `iter32-t0-invalid-adv`.
- `summary.tsv`: kind `abs`, shape `pp0-tg8@d0`, reps 1, value `19.33`, sd `0.00`, bin `llama-bench`, sha `d830ee1d37c6+dirty`, sclk `1498/2948MHz`, note blank.
- Log: `/var/home/fine/llama-swap/bench/direct/results/runs/iter32-t0-invalid-adv/abs-pp0-tg8@d0-1.log` (1,131 bytes; full log contains init/backend lines, the qwen4exp table row `tg8 | 19.33 ± 0.00`, and `build: d830ee1d3 (13526)`).
- Warning lines observed in log: **0** (`grep -ci "warning"` → 0; `grep -in "invalid\|ple\|advise"` → no match in log). Raw log has no `LLAMA_PLE_ADVISE` warning line.

---

## Item 7 — Stage-0 host captures at d0

Qwen4 default model, `--reps 2 --dev ROCm0 --sample-interval 0.05`, fixed env `GGML_CUDA_MMVQ_FQ=2 LLAMA_IDX_K_RAW=1 LLAMA_PLE_ADVISE=<arm>`. All 10 exit status `0`.

Commands (pattern; all 10 tags listed below with mode/arm):

```bash
bench/run.py host iter32-s0-pp2048-kern-adv1 "$BIN/llama-bench" 0 --pp 2048 --reps 2 --dev ROCm0 --sample-interval 0.05 --trace-mode kernel \
  --env GGML_CUDA_MMVQ_FQ=2 --env LLAMA_IDX_K_RAW=1 --env LLAMA_PLE_ADVISE=1
bench/run.py host iter32-s0-pp2048-kern-adv2 ... --env LLAMA_PLE_ADVISE=2
bench/run.py host iter32-s0-pp2048-kern-adv0 ... --env LLAMA_PLE_ADVISE=0
bench/run.py host iter32-s0-pp2048-rt-adv1 ... --trace-mode runtime --env LLAMA_PLE_ADVISE=1
bench/run.py host iter32-s0-pp2048-rt-adv2 ... --trace-mode runtime --env LLAMA_PLE_ADVISE=2
bench/run.py host iter32-s0-tg64-kern-adv0 "$BIN/llama-bench" 0 --pp 0 --tg 64 --reps 2 --dev ROCm0 --sample-interval 0.05 --trace-mode kernel \
  --env GGML_CUDA_MMVQ_FQ=2 --env LLAMA_IDX_K_RAW=1 --env LLAMA_PLE_ADVISE=0
bench/run.py host iter32-s0-tg64-kern-adv1 ... --env LLAMA_PLE_ADVISE=1
bench/run.py host iter32-s0-tg64-kern-adv2 ... --env LLAMA_PLE_ADVISE=2
bench/run.py host iter32-s0-tg64-rt-adv1 ... --trace-mode runtime --env LLAMA_PLE_ADVISE=1
bench/run.py host iter32-s0-tg64-rt-adv2 ... --trace-mode runtime --env LLAMA_PLE_ADVISE=2
```

Each run directory under `/var/home/fine/llama-swap/bench/direct/results/runs/<TAG>/` contains `host-bins-<shape>.tsv`, `host-report-<shape>.json`, `host-<shape>.txt`, `host-<shape>.log`, `host-sampler-<shape>.json`, trace CSVs, and `summary.tsv`. Shape is `pp2048@d0` (prefill) or `tg64@d0` (decode).

### Prefill `pp2048@d0` (7 complete 512-token measured bins; 8 kept; 12 total)

| tag | mode / arm | exit | wall ms mean (median, range) | host_gap ms mean (median, max) | host_gap % | idle_api / idle_host ms | sampler window s | read_bytes MiB (per 7 bins) | minflt total (per 7 bins) | majflt | sampler sclk n / mean / median / min / max MHz | summary sclk |
|---|---|---|---:|---|---:|---|---:|---:|---:|---:|---|---|
| `iter32-s0-pp2048-kern-adv0` | kernel / 0 | 0 | 1336.87 (1277.40, 1251.26–1522.38) | 28.88 (10.60, 133.33) | 2.16% | 0.00 / 28.88 | 9.358 | 199.65 MiB (28.52/bin) | 5,848 (835.4/bin) | 51,068 | 166 / 2926.8 / 2943.5 / 2757 / 2993 | `sclk 2310/2993MHz` |
| `iter32-s0-pp2048-kern-adv1` | kernel / 1 | 0 | 1245.86 (1229.49, 1208.43–1385.78) | 26.69 (10.32, 120.08) | 2.14% | 0.00 / 26.69 | 8.721 | 200.34 MiB (28.62/bin) | 62,013 (8859.0/bin) | 17 | 157 / 2939.9 / 2966.0 / 2751 / 2993 | `sclk 2115/2995MHz` |
| `iter32-s0-pp2048-kern-adv2` | kernel / 2 | 0 | 1248.35 (1228.52, 1208.73–1353.21) | 27.13 (10.40, 121.82) | 2.17% | 0.00 / 27.13 | 8.739 | 224.21 MiB (32.03/bin) | 55,837 (7976.7/bin) | 5,946 | 158 / 2941.4 / 2969.0 / 2756 / 2996 | `sclk 2190/2998MHz` |
| `iter32-s0-pp2048-rt-adv1` | runtime / 1 | 0 | 1246.71 (1214.51, 1208.33–1359.00) | 30.32 (11.55, 133.36) | 2.43% | 10.71 / 19.61 | 8.727 | 206.51 MiB (29.50/bin) | 63,409 (9058.4/bin) | 0 | 154 / 2931.8 / 2954.0 / 2731 / 2995 | `sclk 2013/2995MHz` |
| `iter32-s0-pp2048-rt-adv2` | runtime / 2 | 0 | 1285.13 (1248.19, 1246.47–1406.68) | 31.28 (11.54, 136.58) | 2.43% | 11.04 / 20.25 | 8.996 | 207.62 MiB (29.66/bin) | 63,303 (9043.3/bin) | 303 | 160 / 2935.4 / 2968.0 / 2725 / 2995 | `sclk 2243/2998MHz` |

Per-bin prompt-boundary max `host_gap` values from reports: kern adv0 133.33 ms (bin 3); kern adv1 120.08 ms; kern adv2 121.82 ms; rt adv1 133.36 ms; rt adv2 136.58 ms (see each `host-report-pp2048@d0.json` `bins[]` for all 12 bins).

- Sampler IO/faults raw per tag:
  - `iter32-s0-pp2048-kern-adv0`: read_bytes 209,352,301 B; minflt 5,848; majflt 51,068; window_s 9.3581.
  - `iter32-s0-pp2048-kern-adv1`: read_bytes 210,069,990 B; minflt 62,013; majflt 17; window_s 8.721.
  - `iter32-s0-pp2048-kern-adv2`: read_bytes 235,103,787 B; minflt 55,837; majflt 5,946; window_s 8.7385.
  - `iter32-s0-pp2048-rt-adv1`: read_bytes 216,537,086 B; minflt 63,409; majflt 0; window_s 8.727; rchar 1,864; syscr 55.
  - `iter32-s0-pp2048-rt-adv2`: read_bytes 217,706,724 B; minflt 63,303; majflt 303; window_s 8.9959; rchar 49; syscr 1.

### Decode `tg64@d0` (127 complete token bins; 128 kept; 129 total)

| tag | mode / arm | exit | wall ms mean (median, range) | host_gap ms mean (median, max) | host_gap % | idle_api / idle_host ms | sampler window s | read_bytes MiB (per 127 tokens) | minflt total (per 127 tokens) | majflt | sampler sclk n / mean / median / min / max MHz | summary sclk |
|---|---:|---:|---|---:|---|---:|---:|---:|---:|---:|---|---|
| `iter32-s0-tg64-kern-adv0` | kernel / 0 | 0 | 47.89 (46.58, 42.98–82.95) | 8.32 (7.45, 15.10) | 17.37% | 0.00 / 8.32 | 6.082 | 292.17 MiB (2.30 MiB/tok) | 7,075 (55.7/tok) | 2,138 | 113 / 2713.8 / 2813.0 / 1948 / 2922 | `sclk 1891/2939MHz` |
| `iter32-s0-tg64-kern-adv1` | kernel / 1 | 0 | 48.44 (45.46, 41.59–173.61) | 7.55 (6.41, 22.25) | 15.58% | 0.00 / 7.55 | 6.152 | 294.63 MiB (2.32 MiB/tok) | 9,100 (71.7/tok) | 42 | 114 / 2722.9 / 2765.5 / 1926 / 2971 | `sclk 2150/2973MHz` |
| `iter32-s0-tg64-kern-adv2` | kernel / 2 | 0 | 48.01 (46.88, 43.93–119.94) | 8.54 (7.66, 21.68) | 17.79% | 0.00 / 8.54 | 6.097 | 301.43 MiB (2.37 MiB/tok) | 7,262 (57.2/tok) | 2,137 | 114 / 2725.4 / 2809.5 / 2085 / 2921 | `sclk 1860/2958MHz` |
| `iter32-s0-tg64-rt-adv1` | runtime / 1 | 0 | 46.75 (45.29, 41.96–139.54) | 7.81 (6.56, 57.08) | 16.71% | 5.14 / 2.68 | 5.938 | 294.40 MiB (2.32 MiB/tok) | 8,310 (65.4/tok) | 42 | 108 / 2720.4 / 2837.0 / 1921 / 2963 | `sclk 2055/2971MHz` |
| `iter32-s0-tg64-rt-adv2` | runtime / 2 | 0 | 48.38 (47.68, 43.79–79.34) | 8.72 (8.01, 17.11) | 18.02% | 4.80 / 3.92 | 6.145 | 287.03 MiB (2.26 MiB/tok) | 7,035 (55.4/tok) | 2,151 | 113 / 2718.9 / 2799.0 / 2054 / 2915 | `sclk 2176/2940MHz` |

- Sampler IO/faults raw per tag:
  - `iter32-s0-tg64-kern-adv0`: read_bytes 306,357,542 B; minflt 7,075; majflt 2,138; window_s 6.0824; syscw 3.
  - `iter32-s0-tg64-kern-adv1`: read_bytes 308,946,603 B; minflt 9,100; majflt 42; window_s 6.1517; syscw 3.
  - `iter32-s0-tg64-kern-adv2`: read_bytes 316,068,112 B; minflt 7,262; majflt 2,137; window_s 6.0966; syscw 3.
  - `iter32-s0-tg64-rt-adv1`: read_bytes 308,697,987 B; minflt 8,310; majflt 42; window_s 5.9378; rchar 1,980; syscr 50; syscw 4.
  - `iter32-s0-tg64-rt-adv2`: read_bytes 300,970,447 B; minflt 7,035; majflt 2,151; window_s 6.1448; rchar 971; syscr 19; syscw 4.

Host report/bin paths per tag (`<shape>` = `pp2048@d0` or `tg64@d0`):

- `/var/home/fine/llama-swap/bench/direct/results/runs/iter32-s0-pp2048-kern-adv0/host-report-pp2048@d0.json`, `host-bins-pp2048@d0.tsv`, `host-pp2048@d0.txt`, `host-pp2048@d0.log`
- `/var/home/fine/llama-swap/bench/direct/results/runs/iter32-s0-pp2048-kern-adv1/host-report-pp2048@d0.json`, `host-bins-pp2048@d0.tsv`, `host-pp2048@d0.txt`, `host-pp2048@d0.log`
- `/var/home/fine/llama-swap/bench/direct/results/runs/iter32-s0-pp2048-kern-adv2/host-report-pp2048@d0.json`, `host-bins-pp2048@d0.tsv`, `host-pp2048@d0.txt`, `host-pp2048@d0.log`
- `/var/home/fine/llama-swap/bench/direct/results/runs/iter32-s0-pp2048-rt-adv1/host-report-pp2048@d0.json`, `host-bins-pp2048@d0.tsv`, `host-pp2048@d0.txt`, `host-pp2048@d0.log`
- `/var/home/fine/llama-swap/bench/direct/results/runs/iter32-s0-pp2048-rt-adv2/host-report-pp2048@d0.json`, `host-bins-pp2048@d0.tsv`, `host-pp2048@d0.txt`, `host-pp2048@d0.log`
- `/var/home/fine/llama-swap/bench/direct/results/runs/iter32-s0-tg64-kern-adv0/host-report-tg64@d0.json`, `host-bins-tg64@d0.tsv`, `host-tg64@d0.txt`, `host-tg64@d0.log`
- `/var/home/fine/llama-swap/bench/direct/results/runs/iter32-s0-tg64-kern-adv1/host-report-tg64@d0.json`, `host-bins-tg64@d0.tsv`, `host-tg64@d0.txt`, `host-tg64@d0.log`
- `/var/home/fine/llama-swap/bench/direct/results/runs/iter32-s0-tg64-kern-adv2/host-report-tg64@d0.json`, `host-bins-tg64@d0.tsv`, `host-tg64@d0.txt`, `host-tg64@d0.log`
- `/var/home/fine/llama-swap/bench/direct/results/runs/iter32-s0-tg64-rt-adv1/host-report-tg64@d0.json`, `host-bins-tg64@d0.tsv`, `host-tg64@d0.txt`, `host-tg64@d0.log`
- `/var/home/fine/llama-swap/bench/direct/results/runs/iter32-s0-tg64-rt-adv2/host-report-tg64@d0.json`, `host-bins-tg64@d0.tsv`, `host-tg64@d0.txt`, `host-tg64@d0.log`

## Item 8 — Quick same-binary untraced r3 `tg128@d0` order-reversed block

Order run: A=1 (`r1`), B=2 (`r1`), B=2 (`r2`), A=1 (`r2`).

Command pattern:

```bash
bench/run.py b abs <tag> "$BIN/llama-bench" 0 --pp 0 --tg 128 --reps 3 --dev ROCm0 --gtt-trace \
  --env GGML_CUDA_MMVQ_FQ=2 --env LLAMA_IDX_K_RAW=1 --env LLAMA_PLE_ADVISE=<1|2>
```

| order | tag | arm | exit | value t/s | sd | sclk | gtt_base / gtt_peak / gtt_tail (MiB) | log | gtt-trace |
|---:|---|---:|---:|---:|---:|---|---|---|---|
| 1 | `iter32-s0-tg128-adv1-r1` | 1 | 0 | 23.31 | 0.89 | `sclk 2098/3000MHz` | 300.1 / 19255.8 / 19176.2 | `.../iter32-s0-tg128-adv1-r1/abs-pp0-tg128@d0-1.log` | `.../iter32-s0-tg128-adv1-r1/gtt-trace-abs-pp0-tg128@d0-1.json` |
| 2 | `iter32-s0-tg128-adv2-r1` | 2 | 0 | 22.65 | 0.64 | `sclk 2326/2959MHz` | 169.9 / 19209.4 / 19209.4 | `.../iter32-s0-tg128-adv2-r1/abs-pp0-tg128@d0-1.log` | `.../iter32-s0-tg128-adv2-r1/gtt-trace-abs-pp0-tg128@d0-1.json` |
| 3 | `iter32-s0-tg128-adv2-r2` | 2 | 0 | 22.47 | 0.71 | `sclk 2269/2962MHz` | 169.9 / 19209.4 / 19209.4 | `.../iter32-s0-tg128-adv2-r2/abs-pp0-tg128@d0-1.log` | `.../iter32-s0-tg128-adv2-r2/gtt-trace-abs-pp0-tg128@d0-1.json` |
| 4 | `iter32-s0-tg128-adv1-r2` | 1 | 0 | 23.40 | 0.79 | `sclk 2145/2999MHz` | 169.9 / 19209.4 / 19209.4 | `.../iter32-s0-tg128-adv1-r2/abs-pp0-tg128@d0-1.log` | `.../iter32-s0-tg128-adv1-r2/gtt-trace-abs-pp0-tg128@d0-1.json` |

(`...` prefix = `/var/home/fine/llama-swap/bench/direct/results/runs/`; each tag also has `summary.tsv`.)

## Raw `summary.tsv` rows

```
tag	date	tag	kind	shape	device	reps	value	sd	bin	sha	sclk	note
iter32-t0-gemma-kld	2026-12-20T13:30:29+0530	iter32-t0-gemma-kld	kld	ctx512-chunks4	GPU	4	-0.000000	0.000038	llama-perplexity/llama-perplexity	d830ee1d37c6+dirty		base=GGML_CUDA_MMVQ_FQ=2,LLAMA_IDX_K_RAW=1,LLAMA_PLE_ADVISE=1 test=GGML_CUDA_MMVQ_FQ=2,LLAMA_IDX_K_RAW=1,LLAMA_PLE_ADVISE=2
iter32-t0-e4b-adv1	2026-12-20T13:32:27+0530	iter32-t0-e4b-adv1	ppl	ctx4096-ub1-chunks1	ROCm0	1	45.9449	3.84970	llama-perplexity	d830ee1d37c6+dirty		env=GGML_CUDA_MMVQ_FQ=2,LLAMA_IDX_K_RAW=1,LLAMA_PLE_ADVISE=1
iter32-t0-e4b-adv2	2026-12-20T13:34:22+0530	iter32-t0-e4b-adv2	ppl	ctx4096-ub1-chunks1	ROCm0	1	45.9449	3.84970	llama-perplexity	d830ee1d37c6+dirty		env=GGML_CUDA_MMVQ_FQ=2,LLAMA_IDX_K_RAW=1,LLAMA_PLE_ADVISE=2
iter32-t0-qwen-greedy-adv1	2026-12-20T13:35:02+0530	iter32-t0-qwen-greedy-adv1	server	np1-kvu0-cr0-distinct-ctx4096-pp512-tg64	ROCm0	1	11.08	0.00	llama-server	d830ee1d37c6+dirty	sclk 1916/2938MHz	prompt_tps=73.21 kvu=0 cache_reuse=0 cache_prompt=0 ignore_eos=0 prefix=distinct kv=q8_0 env=GGML_CUDA_MMVQ_FQ=2,LLAMA_IDX_K_RAW=1,LLAMA_PLE_ADVISE=1 log=/var/home/fine/llama-swap/bench/direct/results/runs/iter32-t0-qwen-greedy-adv1/server-np1-kvu0-cr0-distinct-ctx4096-pp512-tg64-20261220-133425.log gtt_base=276.8MiB gtt_peak=19394.4MiB gtt_tail=19394.4MiB
iter32-t0-qwen-greedy-adv2	2026-12-20T13:35:41+0530	iter32-t0-qwen-greedy-adv2	server	np1-kvu0-cr0-distinct-ctx4096-pp512-tg64	ROCm0	1	11.22	0.00	llama-server	d830ee1d37c6+dirty	sclk 1951/2929MHz	prompt_tps=74.14 kvu=0 cache_reuse=0 cache_prompt=0 ignore_eos=0 prefix=distinct kv=q8_0 env=GGML_CUDA_MMVQ_FQ=2,LLAMA_IDX_K_RAW=1,LLAMA_PLE_ADVISE=2 log=/var/home/fine/llama-swap/bench/direct/results/runs/iter32-t0-qwen-greedy-adv2/server-np1-kvu0-cr0-distinct-ctx4096-pp512-tg64-20261220-133505.log gtt_base=228.5MiB gtt_peak=19451.8MiB gtt_tail=19451.8MiB
iter32-t0-getrows-adv1	2026-12-20T13:36:04+0530	iter32-t0-getrows-adv1	op-test	GET_ROWS	ROCm0	1	258/258	passed	test-backend-ops	d830ee1d37c6+dirty	sclk 990/1966MHz	env=GGML_CUDA_MMVQ_FQ=2,LLAMA_IDX_K_RAW=1,LLAMA_PLE_ADVISE=1
iter32-t0-getrows-adv2	2026-12-20T13:36:27+0530	iter32-t0-getrows-adv2	op-test	GET_ROWS	ROCm0	1	258/258	passed	test-backend-ops	d830ee1d37c6+dirty	sclk 936/1851MHz	env=GGML_CUDA_MMVQ_FQ=2,LLAMA_IDX_K_RAW=1,LLAMA_PLE_ADVISE=2
iter32-t0-invalid-adv	2026-12-20T13:36:51+0530	iter32-t0-invalid-adv	abs	pp0-tg8@d0	ROCm0	1	19.33	0.00	llama-bench	d830ee1d37c6+dirty	sclk 1498/2948MHz	
iter32-s0-pp2048-kern-adv1	2026-12-20T13:37:35+0530	iter32-s0-pp2048-kern-adv1	host	pp2048@d0	ROCm0	2	host-pp2048@d0.txt		llama-bench	d830ee1d37c6+dirty	sclk 2115/2995MHz	model=Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf kv=q8_0/q8_0 sampler=host-sampler-pp2048@d0.json
iter32-s0-pp2048-kern-adv2	2026-12-20T13:38:16+0530	iter32-s0-pp2048-kern-adv2	host	pp2048@d0	ROCm0	2	host-pp2048@d0.txt		llama-bench	d830ee1d37c6+dirty	sclk 2190/2998MHz	model=Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf kv=q8_0/q8_0 sampler=host-sampler-pp2048@d0.json
iter32-s0-pp2048-kern-adv0	2026-12-20T13:39:00+0530	iter32-s0-pp2048-kern-adv0	host	pp2048@d0	ROCm0	2	host-pp2048@d0.txt		llama-bench	d830ee1d37c6+dirty	sclk 2310/2993MHz	model=Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf kv=q8_0/q8_0 sampler=host-sampler-pp2048@d0.json
iter32-s0-pp2048-rt-adv1	2026-12-20T13:39:42+0530	iter32-s0-pp2048-rt-adv1	host	pp2048@d0	ROCm0	2	host-pp2048@d0.txt		llama-bench	d830ee1d37c6+dirty	sclk 2013/2995MHz	model=Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf kv=q8_0/q8_0 sampler=host-sampler-pp2048@d0.json
iter32-s0-pp2048-rt-adv2	2026-12-20T13:40:24+0530	iter32-s0-pp2048-rt-adv2	host	pp2048@d0	ROCm0	2	host-pp2048@d0.txt		llama-bench	d830ee1d37c6+dirty	sclk 2243/2998MHz	model=Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf kv=q8_0/q8_0 sampler=host-sampler-pp2048@d0.json
iter32-s0-tg64-kern-adv0	2026-12-20T13:41:01+0530	iter32-s0-tg64-kern-adv0	host	tg64@d0	ROCm0	2	host-tg64@d0.txt		llama-bench	d830ee1d37c6+dirty	sclk 1891/2939MHz	model=Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf kv=q8_0/q8_0 sampler=host-sampler-tg64@d0.json
iter32-s0-tg64-kern-adv1	2026-12-20T13:41:38+0530	iter32-s0-tg64-kern-adv1	host	tg64@d0	ROCm0	2	host-tg64@d0.txt		llama-bench	d830ee1d37c6+dirty	sclk 2150/2973MHz	model=Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf kv=q8_0/q8_0 sampler=host-sampler-tg64@d0.json
iter32-s0-tg64-kern-adv2	2026-12-20T13:42:12+0530	iter32-s0-tg64-kern-adv2	host	tg64@d0	ROCm0	2	host-tg64@d0.txt		llama-bench	d830ee1d37c6+dirty	sclk 1860/2958MHz	model=Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf kv=q8_0/q8_0 sampler=host-sampler-tg64@d0.json
iter32-s0-tg64-rt-adv1	2026-12-20T13:42:49+0530	iter32-s0-tg64-rt-adv1	host	tg64@d0	ROCm0	2	host-tg64@d0.txt		llama-bench	d830ee1d37c6+dirty	sclk 2055/2971MHz	model=Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf kv=q8_0/q8_0 sampler=host-sampler-tg64@d0.json
iter32-s0-tg64-rt-adv2	2026-12-20T13:43:28+0530	iter32-s0-tg64-rt-adv2	host	tg64@d0	ROCm0	2	host-tg64@d0.txt		llama-bench	d830ee1d37c6+dirty	sclk 2176/2940MHz	model=Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf kv=q8_0/q8_0 sampler=host-sampler-tg64@d0.json
iter32-s0-tg128-adv1-r1	2026-12-20T13:44:12+0530	iter32-s0-tg128-adv1-r1	abs	pp0-tg128@d0	ROCm0	3	23.31	0.89	llama-bench	d830ee1d37c6+dirty	sclk 2098/3000MHz	 gtt_base=300.1MiB gtt_peak=19255.8MiB gtt_tail=19176.2MiB
iter32-s0-tg128-adv2-r1	2026-12-20T13:44:56+0530	iter32-s0-tg128-adv2-r1	abs	pp0-tg128@d0	ROCm0	3	22.65	0.64	llama-bench	d830ee1d37c6+dirty	sclk 2326/2959MHz	 gtt_base=169.9MiB gtt_peak=19209.4MiB gtt_tail=19209.4MiB
iter32-s0-tg128-adv2-r2	2026-12-20T13:45:38+0530	iter32-s0-tg128-adv2-r2	abs	pp0-tg128@d0	ROCm0	3	22.47	0.71	llama-bench	d830ee1d37c6+dirty	sclk 2269/2962MHz	 gtt_base=169.9MiB gtt_peak=19209.4MiB gtt_tail=19209.4MiB
iter32-s0-tg128-adv1-r2	2026-12-20T13:46:20+0530	iter32-s0-tg128-adv1-r2	abs	pp0-tg128@d0	ROCm0	3	23.40	0.79	llama-bench	d830ee1d37c6+dirty	sclk 2145/2999MHz	 gtt_base=169.9MiB gtt_peak=19209.4MiB gtt_tail=19209.4MiB
```

## Run failures / precondition events

- None of the 22 commands exited nonzero.
- Preconditions held at start and end.
- Raw observation on item 6 (invalid env): expected one warning per plan; the raw `llama-bench` log contains 0 matching warning lines (see Item 6).
