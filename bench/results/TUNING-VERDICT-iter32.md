# TUNING-VERDICT — iter32

**Verdict: accept**

Plan: `bench/results/TUNING-PLAN-iter32.md` (default-off `LLAMA_PLE_ADVISE` host row-prefetch advice policy in `llama_prefetch_rows`).
Worktree: `/var/home/fine/llama-swap/bench/direct/src/llama-iter32`, branch `iter32-ple-advise` based on `d830ee1d3`, uncommitted `M src/llama-impl.cpp` (`/tmp/opencode/iter32.diff`, +112/−1).

The prior review's three revise items are all resolved, and no new blocking defect was found.

## Findings

### Blocking
None.

### Resolved from prior review
1. **Row-bounds validation in modes 0/2 — verified.** `src/llama-impl.cpp:97-99` hoists the full `GGML_ASSERT(rows[i] >= 0 && rows[i] < tensor->ne[1])` loop after `GGML_ASSERT(ggml_is_matrix(tensor))`, and the duplicate assert was removed from the range-build loop (`src/llama-impl.cpp:142-148`; diff `/tmp/opencode/iter32.diff:94-96` and `:141-144`). The assert now runs for every mode. For the off path (`unset`/`1`), the validation and range construction cover the same rows in the same order; the only difference is loop splitting, with no semantic change. Non-negative/upper-bound semantics are correct for all callers (`qwen4exp.cpp:1722`, `gemma4.cpp:534,541`, `deepseek41.cpp:376`, `hy-v4-flash.cpp:427`).
2. **Non-Linux mode-2 fallback — verified.** `src/llama-impl.cpp:121-132`: `advise` starts `true`; the entire mode-2 adaptive decision (including the `<256` small-gather skip) is inside `#if defined(__linux__)`. On non-Linux, mode `2` therefore keeps unconditional advice for all sizes, matching the plan. Mode `0` returns early (`:116-119`) and mode `1` is unchanged on all platforms. Linux includes are guarded (`:17-20`) and the `mincore` helper is Linux-only (`:55-88`).
3. **Static proof remap anomaly — verified adequate.** The two residual objects are controlled passes, not unexplained diffs:
   - `/tmp/opencode/iter32-objcmp.txt:2-12`: 174/174 common objects; 164/164 device per-kernel metadata unchanged; 164/164 device symbols equal; 164/164 outer `.text` equal; 10/10 no-fatbin outer `.text` equal; 10,890 device functions compared with 0 non-path disassembly diffs (2,836 path/immediate-only diffs).
   - `/tmp/opencode/iter32-remap/results.tsv:2,13,74,86-92`: 80/82 raw device `.text` byte-equal after path remap; 2 `CONTROLLED_PASS_CUID_LAYOUT`; `fail=0`.
   - `/tmp/opencode/iter32-remap/fail-explanation.txt:1-26`: same symbol sets, same function instruction sequences except pc-relative `s_add_u32` immediates; the cause is a 1-byte `.dynstr` size change from the generated `__hip_cuid_*` symbol (15 vs 16 hex chars), shifting section offsets (`.rodata`/`.eh_frame` +0x40, `q2_k` `.text` +0x100); no kernel instruction or metadata change.
   This suffices to establish device code is unchanged. Build evidence: `/tmp/opencode/iter32-build-revise.log:37,52-176,182-184` shows a completed HIP+Vulkan build and packaging, version `1.2.0-dev build 13526 commit d830ee1d3`.

### Non-blocking / informational
- **Off path is semantically, not literally, textually identical.** `src/llama-impl.cpp:97-103` adds the shared bounds loop plus two cached env lookups (`llama_ple_advise_mode()`, `llama_ple_stats_enabled()`) before the unchanged range-build/`llama_prefetch` body. This is the mechanism required by prior review item 1; each lookup is a one-time static latch plus a guard check per call, negligible host cost, and no numerics/bytes change. Plan wording "textually identical" is satisfied in substance.
- **Defensive redundancy.** `src/llama-impl.cpp:72-74` re-checks sampled row bounds even though `:97-99` already validated all rows; harmless, and with asserts disabled it safely returns `false` (keep advice). `mincore` failure or `sysconf` failure also returns `false` and keeps advice (`:59-60,78-80`), matching the plan's safe-decline requirement.
- **Sampling correctness.** `src/llama-impl.cpp:62-85`: up to 64 evenly spaced row indices including first/last, guarded by `n_s <= n_rows` and `n_s>1`; address is `base + row*nb[1]`, page-aligned by modulo (`:75-76`), one `unsigned char` `vec` for one page, resident bit `vec & 1` (`:82`); threshold `n_resident >= n_sampled - n_sampled/16` for `n_rows >= 256` (`:124-129`), matching the plan/strix formula. Multi-sequence and all row types are covered by the same generic stride/bounds logic; no persistent state or replay/snapshot surface.
- **Candidate binary sha not in reviewed artifacts.** The build log and proof artifacts report object equality but no explicit `bin_sha`; `bench/run.py` records it in each run's `summary.tsv`. No action needed before GPU.
- **Warning timing (minor).** Invalid `LLAMA_PLE_ADVISE` logs once on first `llama_prefetch_rows` call rather than at startup (`src/llama-impl.cpp:29-45`); meets the plan's "warns once and behaves as 1" requirement.

## Contract checks
- **Plan conformance:** exactly one host mechanism in `src/llama-impl.cpp`; modes `unset`/`0`/`1`/`2`, invalid-value warning-once→`1`, optional default-off `LLAMA_PLE_STATS`; no device/`.cu`/shader or harness changes; `src/llama-impl.cpp` is the only changed file in `/tmp/opencode/iter32.diff`.
- **Genericity:** no model/layer/expert/shape hardcoding. The helper is shared by all host row-prefetch callers (`qwen4exp.cpp`, `gemma4.cpp`, `deepseek41.cpp`, `hy-v4-flash.cpp`); `256` is the plan's gather-size threshold, not a model shape.
- **Off path / safety:** unset/`1` runs the existing validation + range build + `llama_prefetch`; mode `2` declines safely to advice on `mincore`/`sysconf` failure and on non-Linux; no unwritten buffer is ever read (bounds are asserted before any mode branch, and sampling uses only validated rows in the host tensor).
- **Numerics:** advice changes paging only; no arithmetic or data-path change; device objects proven unchanged.
- **Measurement contract:** Tier-0 covers Gemma same-binary KLD at control floor (`-c 512 --chunks 4 --ub 512`, exercising the `n_rows >= 256` sample path), E4B `ppl --ub 1` decode-path PPL (exercising `n_rows < 256`), Qwen4 greedy server `pp512`/`tg64` on the direct lazy-PLE path, `GET_ROWS --test` both gates, invalid env, and d0 Stage-0 host capture/ablation with pre-registered stop/continue rules. Tier-1 has order-reversed same-session `A,B,B,A` interleaved `pp2048`/`tg128` at d0/d16K/d64K (`-r 5`, `--gtt-trace`) plus d0 server guard; no 384K. Accept criteria match the project rule (`>=+2.0 % e2e` decode headline with no >1 % cell regression and directional consistency, or the fully pre-registered A1b/iter16 exception with bit-exactness, >=2× read-byte work removal, no regression, no capacity claim). `bench/run.py` supports every planned flag/subcommand (`k/ppl/server/op/host/b abs`).
- **Next target:** `qwen4-decode-smallweight-prefetch` matches the high-priority queued checklist item; fail path says stop/no-ship and delete probe worktree after preserving diff/runs, leaving baseline `d830ee1d3`/`build-igpu/bin` untouched.

## First action for the tester (Tier-0, exact plan order)

`BIN=/var/home/fine/llama-swap/bench/direct/src/llama-iter32/build/bin`

Tier-0 item 1 (build proof) is already produced by the implementer (`/tmp/opencode/iter32-build-revise.log`, `/tmp/opencode/iter32-objcmp.txt`, `/tmp/opencode/iter32-remap/*`). The tester runs the remaining Tier-0 GPU items in plan order, with `gpu-first` verified, `MemoryMax=27G`, busy guard idle:

1. **Gemma 26B Q4_K_XL same-binary KLD control** (first GPU run):
```bash
BENCH_MODEL=/var/home/fine/gitclones/llama.cpp/models/Gemma4-26B-A4B-QAT-Q4_K_XL.gguf \
bench/run.py k iter32-t0-gemma-kld "$BIN/llama-perplexity" "$BIN/llama-perplexity" \
  --ctx 512 --chunks 4 --ub 512 --kv q8_0 --dev ROCm0 \
  --env-base GGML_CUDA_MMVQ_FQ=2 --env-base LLAMA_IDX_K_RAW=1 --env-base LLAMA_PLE_ADVISE=1 \
  --env-test GGML_CUDA_MMVQ_FQ=2 --env-test LLAMA_IDX_K_RAW=1 --env-test LLAMA_PLE_ADVISE=2
```
Require mean KLD 0.000000, max ≤4.3e-5, 99.9 % at floor, top-p 100 %, PPL identical.

2. **E4B safe decode-path PPL control**:
```bash
BENCH_MODEL=/var/home/fine/gitclones/llama.cpp/models/gemma-4-E4B-it-qat-UD-Q4_K_XL.gguf \
bench/run.py ppl iter32-t0-e4b-adv1 "$BIN/llama-perplexity" \
  --ctx 4096 --ub 1 --chunks 1 --kv q8_0 --dev ROCm0 \
  --env GGML_CUDA_MMVQ_FQ=2 --env LLAMA_IDX_K_RAW=1 --env LLAMA_PLE_ADVISE=1
BENCH_MODEL=/var/home/fine/gitclones/llama.cpp/models/gemma-4-E4B-it-qat-UD-Q4_K_XL.gguf \
bench/run.py ppl iter32-t0-e4b-adv2 "$BIN/llama-perplexity" \
  --ctx 4096 --ub 1 --chunks 1 --kv q8_0 --dev ROCm0 \
  --env GGML_CUDA_MMVQ_FQ=2 --env LLAMA_IDX_K_RAW=1 --env LLAMA_PLE_ADVISE=2
```
Require identical printed PPL (full digits), rc0.

3. **Qwen4 path exactness (greedy server digest)**:
```bash
bench/run.py server iter32-t0-qwen-greedy-adv1 "$BIN/llama-server" \
  --np 1 --ctx 4096 --pp 512 --tg 64 --reps 1 --dev ROCm0 --gtt-trace \
  --env GGML_CUDA_MMVQ_FQ=2 --env LLAMA_IDX_K_RAW=1 --env LLAMA_PLE_ADVISE=1
bench/run.py server iter32-t0-qwen-greedy-adv2 "$BIN/llama-server" \
  --np 1 --ctx 4096 --pp 512 --tg 64 --reps 1 --dev ROCm0 --gtt-trace \
  --env GGML_CUDA_MMVQ_FQ=2 --env LLAMA_IDX_K_RAW=1 --env LLAMA_PLE_ADVISE=2
```
Require identical `content_sha256`/`content_len`/predicted_n=64/tokens_sha256.

4. **`test-backend-ops` GET_ROWS correctness both gates**:
```bash
bench/run.py op iter32-t0-getrows-adv1 "$BIN/test-backend-ops" GET_ROWS \
  --test --dev ROCm0 --env GGML_CUDA_MMVQ_FQ=2 --env LLAMA_IDX_K_RAW=1 --env LLAMA_PLE_ADVISE=1
bench/run.py op iter32-t0-getrows-adv2 "$BIN/test-backend-ops" GET_ROWS \
  --test --dev ROCm0 --env GGML_CUDA_MMVQ_FQ=2 --env LLAMA_IDX_K_RAW=1 --env LLAMA_PLE_ADVISE=2
```
Require equal pass counts, zero failures, rc0.

5. **Invalid env**:
```bash
bench/run.py b abs iter32-t0-invalid-adv "$BIN/llama-bench" 0 \
  --pp 0 --tg 8 --reps 1 --dev ROCm0 \
  --env GGML_CUDA_MMVQ_FQ=2 --env LLAMA_IDX_K_RAW=1 --env LLAMA_PLE_ADVISE=abc
```
Require rc0, one warning, behaves as off/`1`.

6. **Stage-0 host capture/ablation (d0)** via `run.py host`, Qwen4, `--reps 2`, `--sample-interval 0.05`, fixed env, arms `1`, `2`, diagnostic `0`:
```bash
# prefill pp2048@d0, kernel mode for adv1/adv2/adv0, runtime mode for adv1/adv2
bench/run.py host iter32-s0-pp2048-kern-adv1 "$BIN/llama-bench" 0 \
  --pp 2048 --reps 2 --dev ROCm0 --sample-interval 0.05 --trace-mode kernel \
  --env GGML_CUDA_MMVQ_FQ=2 --env LLAMA_IDX_K_RAW=1 --env LLAMA_PLE_ADVISE=1
# (repeat for adv2, adv0; runtime adv1/adv2)
# decode tg64@d0: --pp 0 --tg 64 --reps 2, kernel mode adv0/1/2 and runtime adv1/2
```
Apply the plan's pre-registered Stage-0 stop/continue rules (`TUNING-PLAN-iter32.md:387-403`): continue only if decode `read_bytes/token` drops ≥2× and no >1 % e2e regression; stop with no patch otherwise.
