# Qwen4 PLE adaptive host-advice probe — rejected at Stage-0

Question: is the measured Qwen4 PLE host-path read volume / decode gap caused by
the per-row `madvise(MADV_WILLNEED)` prefetch policy, and does a default-off
adaptive advice gate (`LLAMA_PLE_ADVISE=2`, strix `fd9dde00` idea) remove it
enough to carry?

**Verdict: rejected at Stage-0, no production patch.** Skipping the per-row
advice (`=0`) or applying the adaptive warm-skip policy (`=2`) does **not**
reduce sampled read bytes, does not reduce the host gap, increases major page
faults, and slows untraced `tg128@d0` by **3.4 %**. The advice attribution is
falsified; Tier-1 depths (d16K/d64K) were not run.

## Setup

- Plan `bench/results/TUNING-PLAN-iter32.md`; reviewer accept
  `bench/results/TUNING-VERDICT-iter32.md`; raw evidence
  `bench/results/TUNING-EVIDENCE-iter32.md`.
- Probe: host-only default-off `LLAMA_PLE_ADVISE` in
  `src/llama-impl.cpp::llama_prefetch_rows` (`1`/unset = current unconditional
  per-row advice; `0` = no advice; `2` = skip advice for `<256`-row gathers and
  skip when a 64-row Linux `mincore` sample is ≥94 % resident). Worktree
  `llama-iter32` branch `iter32-ple-advise` at baseline `d830ee1d3`; candidate
  binaries under `/var/home/fine/llama-swap/bench/direct/src/llama-iter32/build/bin`.
  Build rc0; 174/174 common objects, 164/164 HIP metadata/symbols/outer `.text`
  unchanged, 10,890 device functions with 0 non-path disasm diffs.
- Tester ran 22 `bench/run.py` Tier-0 runs, all rc0, gpu-first + `MemoryMax=27G`.
  Raw runs under `$BENCH_ROOT/results/runs/iter32-*`.

## Evidence

### Stage-0 d0 host captures (`Qwen4`, fixed env `GGML_CUDA_MMVQ_FQ=2
LLAMA_IDX_K_RAW=1`, `--reps 2`, `--sample-interval 0.05`)

Prefill `pp2048@d0` (7 complete 512-token bins):

| arm / mode | wall mean ms | host gap mean (median, max) ms | read_bytes (MiB, per bin) | minflt | majflt |
|---|---:|---:|---|---:|---:|
| `=1` kernel | 1245.86 | 26.69 (10.32, 120.08) | 200.34 (28.62/bin) | 62,013 | 17 |
| `=2` kernel | 1248.35 | 27.13 (10.40, 121.82) | 224.21 (32.03/bin) | 55,837 | 5,946 |
| `=0` kernel | 1336.87 | 28.88 (10.60, 133.33) | 199.65 (28.52/bin) | 5,848 | 51,068 |
| `=1` runtime | 1246.71 | 30.32 (11.55, 133.36; api 10.71 / host 19.61) | 206.51 (29.50/bin) | 63,409 | 0 |
| `=2` runtime | 1285.13 | 31.28 (11.54, 136.58; api 11.04 / host 20.25) | 207.62 (29.66/bin) | 63,303 | 303 |

Decode `tg64@d0` (127 complete token bins):

| arm / mode | wall mean ms | host gap mean (median, max) ms | read_bytes (MiB, per token) | minflt | majflt |
|---|---:|---:|---|---:|---:|
| `=1` kernel | 48.44 | 7.55 (6.41, 22.25) | 294.63 (2.32/tok) | 9,100 | 42 |
| `=2` kernel | 48.01 | 8.54 (7.66, 21.68) | 301.43 (2.37/tok) | 7,262 | 2,137 |
| `=0` kernel | 47.89 | 8.32 (7.45, 15.10) | 292.17 (2.30/tok) | 7,075 | 2,138 |
| `=1` runtime | 46.75 | 7.81 (6.56, 57.08; api 5.14 / host 2.68) | 294.40 (2.32/tok) | 8,310 | 42 |
| `=2` runtime | 48.38 | 8.72 (8.01, 17.11; api 4.80 / host 3.92) | 287.03 (2.26/tok) | 7,035 | 2,151 |

### Quick same-binary untraced `tg128@d0` order-reversed block (`r3`, A=1,B=2,B=2,A=1)

| arm | r1 t/s | r2 t/s | mean t/s | GTT peak MiB |
|---|---:|---:|---:|---:|
| `=1` control | 23.31 ± 0.89 | 23.40 ± 0.79 | 23.355 | 19255.8 / 19209.4 |
| `=2` adaptive | 22.65 ± 0.64 | 22.47 ± 0.71 | 22.56 | 19209.4 / 19209.4 |

Both paired directions regress: **−3.4 % e2e**, above the 1 % stop threshold.
No GTT capacity return.

### Gates

- Gemma 26B Q4_K_XL same-binary KLD (`ctx512 chunks4 ub512 q8_0`): mean
  `-0.000000`, max `0.000038`, 99.9 % `0.000038`, median `0.000000`, top-p
  `100.000 %`, PPL `2409.272613` both arms at control floor.
- E4B decode-path safe PPL (`ctx4096 ub1 chunks1 q8_0`): `45.9449 ± 3.84970`
  both arms, identical printed value.
- Qwen4 greedy server (`pp512 tg64`, ctx4096): identical `content_sha256`
  `04eca123...`, `content_len=340`, `predicted_n=64`, `tokens_sha256`
  `4f53cda1...`; adv1 11.08 t/s decode / 73.21 t/s prompt; adv2 11.22 / 74.14
  (single reps, not the acceptance pair). GTT peak 19394.4 vs 19451.8 MiB.
- `GET_ROWS --test` both arms: `258/258` passed, 3/3 backends.
- Invalid env (`LLAMA_PLE_ADVISE=abc`): run rc0, but **0 warning lines** were
  observed in the log (expected one warning; recorded anomaly in the evidence).
- No `LLAMA_PLE_ADVISE=2` numeric differences: advice changes paging only,
  gates sit at the exact control floor.

## Why the hypothesis is falsified

1. The pre-registered Stage-0 continue rule required decode `read_bytes/token`
   reduced **≥2×**. It did not move: `=2` is **2.37 MiB/tok** vs `=1` 2.32
   (kernel, +2.3 %) and **2.26** vs 2.32 (runtime, −2.5 %). `=0` (no advice at
   all) is also 2.30 MiB/tok, so the ~2.32 MiB/token read volume is **not**
   caused by per-row `MADV_WILLNEED`; the 19× readahead guess was wrong.
2. Kernel-only decode host gap did **not** drop: `=2` 8.54 ms vs `=1` 7.55 ms
   (**+0.99 ms / +13 %**); runtime `=2` 8.72 vs 7.81 ms (+11.6 %). Prefill gap
   is also not improved (`=2` 27.13 vs 26.69 ms kernel, 31.28 vs 30.32 runtime).
3. Skipping advice replaces readahead with serial major faults: kernel decode
   major faults `42 → 2,137` (`=2`), `42 → 2,138` (`=0`); prefill `17 → 5,946`
   (`=2`), `17 → 51,068` (`=0`). That is the source of the e2e regression.
4. Untraced `tg128@d0` r3 order-reversed pair regresses **−3.4 %**, failing
   the "no measured e2e regression >1 %" stop rule; the gain bar is not close.

Per the plan's Stage-0 stop rule: stop before Tier-1 (no d16K/d64K matrix, no
KLD/PPL/e2e expansion), no production patch carried.

## Disposition / follow-up

- Probe worktree `llama-iter32` and branch `iter32-ple-advise` deleted; diff
  retained only in `/tmp/opencode/iter32.diff`; raw runs retained under
  `$BENCH_ROOT/results/runs/iter32-*`.
- Baseline source `/var/home/fine/gitclones/igpu-build` (d830ee1d3) and
  `/var/home/fine/gitclones/llama-cpp-860M/build-igpu/bin` unchanged; no
  patches/manifest/BENCHMARKS/README changes.
- Do **not** reopen per-row `MADV_WILLNEED`/adaptive advice without a new
  mechanism. The remaining PLE-host candidates from the info sweep (strix async
  ring `ace2e7b8`, upstream PR #33976 hot-row cache) were not part of this
  patch and are not supported by this failed attribution; any attempt needs a
  phase-timed PLE measurement and its own plan before implementation.
- Re-ranked next high target: `qwen4-decode-smallweight-prefetch` (strix
  side-stream Qwen4 small-weight L2 prefetch; prior +7.9 % `tg128` gfx1151);
  then `muse-adaptive-draft-length`.
