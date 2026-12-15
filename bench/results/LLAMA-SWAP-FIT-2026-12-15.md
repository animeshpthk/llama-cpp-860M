# llama-swap — `--fit` smoke, review and decision (2026-12-15)

Status: closed. Decision: **keep the wrapper forcing `--fit off` on ROCm and
keep the hand-sized `-c` values**; no fit-pass code change for llama-swap.
Evidence was collected on the `llama-fork-dual` build
(`89504443d`, `llama-server` sha256 `e10b28fc…`, `llama-fit-params` sha256
`f66fb738…`), `gpu-first`/`performance`, under
`systemd-run --user --scope -p MemoryMax=27G`, with the three shipped env
gates and no `TEMP`. Raw artifacts are in `/tmp/opencode/fit-smoke/` and
`/tmp/opencode/fit-smoke2/` (ephemeral; the tables below are the durable
record).

## 1. Fit as-is without `-ot` or `-c` (`-lm mmap -lzm on`)

Question: does fit work at all on this APU when allowed to choose the context,
and does it under- or overshoot?

`llama-fit-params --fit on --fit-target 512 -m Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf --device ROCm0 -fa on -ctk q8_0 -ctv q8_0 -b 2048 -ub 256 -t 7 -tb 7 -np 1 -lm mmap -lzm on -v`
(server-only `--cache-ram`/`--ctx-checkpoints` are not accepted by
`llama-fit-params`, so they were omitted here and kept on the server load):

- exit 0, wall 2.31 s; fitted args on stdout: **`-c 207872 -ngl -1`**, no
  `-ot` generated.
- `n_ctx_train = 1048576`; fit reduced context `1048576 -> 207872` ("need
  13144 MiB less in total", "entire model can be fit by reducing context").
- initial projection: `35372 = 18655 model + 13668 context + 3048 compute`
  MiB vs `22741 MiB` free; resulting projection **`22228 MiB` use / `513 MiB`
  free** (target `512 MiB`). Host breakdown: `21085 model + 153 compute` MiB.
- fit's `using device ... free` was `22884 MiB` initially, `22741 MiB` in the
  breakdown; sysfs baseline free was `22,760.77 MiB` (fit process peak GTT
  was 274.56 MiB during its own measurement). At the decision sample sysfs
  free was `22,613.62 MiB`, i.e. fit was optimistic by 126.4 MiB at that
  instant because its own measurement context was live.

Actual `llama-server --fit off` load using the printed `-c 207872 -ngl -1`
(plus the profile's `--cache-ram 0 --ctx-checkpoints 8`):

| metric | value |
|---|---:|
| load wall / health / applied ctx | 21.1 s / 200 / `n_ctx_slot = 207872` |
| baseline GTT | 133,607,424 B = 127.42 MiB |
| peak GTT | 23,447,191,552 B = 22,360.98 MiB |
| incremental over baseline | 22,233.57 MiB |
| actual incremental − fit projection | **+5.57 MiB (+0.025 %)** |
| peak total − fit projection (includes baseline) | +132.98 MiB |
| sysfs headroom (24,000,000,000 − peak) | 552,808,448 B = **527.20 MiB** |
| fit predicted free / target | 513 MiB / 512 MiB |
| VmHWM | 19,775.3 MiB |

Verdict: fit's device projection is accurate on this model (**+5.6 MiB
incremental overshoot**, less than a percent of the 512 MiB target); the
total GTT peak exceeds the projection only by the pre-existing ~127 MiB
baseline, and actual headroom is 15 MiB better than predicted. Fit is not
intrinsically broken here.

## 2. `-ot` (`tensor_buft_overrides`) abort is real, and is a no-op on server

`llama-fit-params` with the QwenAgentLong flags plus `-ot
per_layer_token_embd=CPU -c 225280`:

- exit 1, stdout empty, wall 1.61 s.
- projected `22328 MiB` vs `22741 MiB` free (deficit 99 MiB); context already
  user-set so unchanged; then:
  `W common_fit_params: failed to fit params to free device memory:
  model_params::tensor_buft_overrides already set by user, abort`.
- Cause in source: `common_model_params_to_llama()` points
  `mparams.tensor_buft_overrides` at the user's `-ot` vector
  (`common/common.cpp:1720`), and fit rejects it at `common/fit.cpp:571`; the
  same array is also used as fit's output scratch (`arg.cpp:971`), so it
  cannot preserve user entries and append fit entries.

Direct `llama-server --fit on` with the exact QwenAgentLong profile flags
(including `-ot`, `-c 225280`, `--ub 256`, `--cache-ram 0`):

- logs the same abort warning; fit produces no projected-use lines.
- server continues with the original hand-sized params: load 23.1 s, health
  200, `n_ctx_slot = 225280`, `-ot` still active.
- baseline GTT `366,174,208 B`; peak `23,996,116,992 B = 22,884.48 MiB =
  22.348 GiB`; **headroom 3,883,008 B = 3.70 MiB**. No ROCm error with an
  idle prompt, but this profile is effectively at the GTT ceiling even with a
  366 MB desktop baseline (an earlier smoke with 133 MB baseline showed
  211 MB headroom). This is a flag-sizing fact, not something fit can fix.

## 3. UMA memory reporting: old "reports full 22.35 GiB free" claim not reproduced

Two occupancies were tested by loading a server first, then running a tiny
`llama-fit-params` (`stories15M-q4_0.gguf`, `-c 512`) while it was resident:

| occupancy | sysfs GTT used / free | fit `using device` free | fit breakdown free | fit − sysfs (initial / breakdown) | tiny fit result |
|---|---|---|---|---|---|
| GrootChat ctx 4096 | 11,770,642,432 B / 11,662.82 MiB | 11,884 MiB | 11,741 MiB | +221.18 / +78.18 MiB | rc 0, no changes, peak delta 4.0 MiB |
| QwenChat ctx 131072 | 22,392,213,504 B / 1,533.30 MiB | 1,724 MiB | 1,581 MiB | +190.70 / +47.70 MiB | rc 0, no changes, peak delta 0 sampled |

At >21 GiB GTT in use, `hipMemGetInfo` clearly sees the occupancy (it reported
~1.6–1.7 GiB free, not 22.35 GiB), and the tiny fit correctly returned "no
changes needed" instead of trying to allocate a fresh stack. The discrepancy
versus sysfs is small and optimistic: **~48–221 MiB**, consistent with
non-HIP system/driver reservations not being counted by `hipMemGetInfo` plus
fit's own probe allocations. Source context: the non-HIP UMA `/proc/meminfo`
fallback is compile-disabled on HIP
(`ggml/src/ggml-cuda/ggml-cuda.cu:3376`, `!defined(GGML_USE_HIP)`), but the
raw `hipMemGetInfo` path is not blind on this APU in these tests. The 512 MiB
default fit-target covers the observed discrepancy; sysfs
`mem_info_gtt_used` remains the ground truth for headroom checks.

This supersedes the blanket notes in older logs that `hipMemGetInfo` "reports
the full 22.35 GiB free while in use" — under cross-process GTT occupancy we
measured ~0.05–0.22 GiB optimistic, not full-free.

## 4. mmproj and speculative-draft accounting (verbose fit logs)

### GemmaE4BChat (`mmproj` + external MTP draft model, `--fit on -v`)

- mmproj worst-case estimate `1101.80 MiB`; server adds `1091.41 MiB` to
  `fit_params_target` for ROCm0 and `10.40 MiB` for CPU (sum `1101.81 MiB`).
- logged margin `>= 2115 MiB` = base target `1024` + `1091.41` ROCm0 mmproj.
- projected `2970 = 2493 model + 334 context + 142 compute` MiB vs free
  `22740 MiB`; `will leave 19769 >= 2115 MiB`, no changes, success.
- **External draft measurement failed and fell back**:
  `Gemma4Assistant requires ctx_other to be set (this warning is normal
  during memory fitting)`, then
  `failed to measure the memory of the extra model, fitting without it:
  failed to create llama_context from model`, yet fit still logged success.
  The draft model (`mtp-gemma-4-E4B-it.gguf`) did load later.
- actual load: health 200, wall 8.06 s, baseline 260.7 MB, peak
  `4,861,104,128 B = 4635.91 MiB`, incremental `4387.29 MiB` vs projected
  `2970 MiB`: the extra ~1417 MiB is the mmproj (~1102 MiB estimate) plus
  draft/runtime; the mmproj target reservation works, the draft fallback is
  under-counted (not fatal here because 18 GiB headroom remained).

### GrootChat (`draft-mtp,ngram-mod`, `--fit on -v`)

- main projection `16909 = 10834 model + 5255 context + 820 compute` MiB.
- extra MTP context measured at `n_ctx = 262144`: breakdown
  `11646 = 10834 model + 512 context + 300 compute`; because MTP
  `shares_model`, the model term is dropped and **`812 MiB` context+compute**
  is added -> total projection **`17721 MiB`** vs free `22741 MiB`;
  `will leave 5019 >= 1024 MiB`, no changes, success.
- actual load: health 200, wall 7.05 s, baseline 232.4 MiB, peak
  `19,051,560,960 B = 18,168.98 MiB`, incremental `17,936.59 MiB` vs
  projected `17,721 MiB` (**+215.6 MiB, +1.2 %**), headroom `4,719.2 MiB`.
- shared-model MTP extra-context accounting works as designed.

## Decision

- **llama-swap: keep `--fit off` on ROCm and keep explicit `-c` values.** The
  serving profiles set `-ot per_layer_token_embd=CPU`; fit aborts there and the
  server silently continues without fitting, so `--fit on` is a warning-only
  no-op for those profiles. The wrapper's forced-off setting is honest and
  avoids the probe cost/warning; hand-sized `-c` plus sysfs headroom checks
  stay the serving policy. `llama-fit-params`/`--fit` can be used manually
  when testing a profile without `-ot` and without `-c`, where its projection
  is accurate (~6 MiB incremental error on Qwen4, 207872 context chosen).
- **Optional future fit fixes (not needed for llama-swap, upstreamable):**
  preserve user `-ot` patterns and append fit-generated overrides instead of
  aborting; fix external draft model measurement (`Gemma4Assistant`
  `ctx_other`) instead of falling back without draft; optionally read sysfs
  GTT used/total on HIP UMA to remove the ~0.05–0.22 GiB optimism.
- **Headroom flag:** QwenAgentLong's `-c 225280` leaves only 3.7 MiB GTT
  headroom at a 366 MB desktop baseline (211 MiB at 133 MB baseline). Any
  long-context prompt/decode smoke at 225280 is at the edge; record the max
  viable context and consider a lower hand-sized `-c` if it OOMs.
