# Method

Stable method, hardware facts and references. Current state is
`bench/HANDOFF.md`; project history is `bench/docs/HISTORY.md`; the role
contract is `bench/docs/TUNING-ROLES.md`.

## Goal

Make the HIP and Vulkan kernels faster for all models. Start with Qwen4-35B-A3B
IQ4_XS on gfx1152 because that is what we can profile, but every change must be
a generic tiling/occupancy/dispatch improvement, not a shape hack for one GGUF.
If the ops get faster, every model using them gets faster.

Quality is not negotiable: every numeric change goes through
`llama-perplexity --kl-divergence`; the patched build must match the same-binary
control or stay at the measured re-batching floor.

## Model

Qwen4-35B-A3B IQ4_XS. `block_count = 41`, `nextn_predict_layers = 1`: block 40
is MTP and is not executed. The used model is 40 layers: 10 full-attention
(indices 3, 7, 11, ... 39) and 30 recurrent GDN (1:3). Full attention has
16 q heads, 2 KV heads and head_dim 256; `indexer_top_k = 2048`;
`indexer.head_count = 4`, `indexer.key_length = 128`.

The model is a two-part split GGUF: backbone
`Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf` and engram
`-00002-of-00002.gguf`. Load both by passing part 1; `--ple` is not needed.

## Hardware

Radeon 860M (gfx1152, RDNA3.5): 8 CUs (4 WGPs), 2 SIMD/CU, wave32 native,
subgroup 64 reported by RADV, UMA 22.35 GiB GTT, 128 KiB LDS per WGP, 128 KiB
register file per SIMD, 1 MiB L2, no Infinity Cache, `KHR_coopmat` yes,
coopmat2 no, int8 dot yes, FP16 dot2 yes.

Host: secureblue Fedora 45, kernel 7.3.6, RADV Mesa 26.2.8, 30 GiB RAM.

## Roofline rules

- Vendor/third-party peaks: FP32 6.14 TF, FP16 12.29 TF, int8 12.29 TOPS,
  int4 24.58 TOPS, DRAM 128 GB/s (TechPowerUp; AMD 8 CU / 512 SP / 3.0 GHz).
  The earlier 24.6 int8 was 2x too high; the 3.072 FP32 / 6.144 FP16 set was
  2x too low and is disproven by the measured f32 GEMM (3.23 TF at 2.9 GHz).
- Measured ggml practical peaks (8 s burn, ~2.9 GHz): f32 3.2–3.6 TF,
  f16 4.3 TF, q8_0 MMQ 5.4 TF, DRAM add 102 GB/s. These are achieved fractions
  (52–59% FP32, 35% FP16, 44% int8-class), not the vendor peaks. Use the
  measured value as the practical roofline and the vendor value as the bound.
- Compute-bound (GEMM, MMQ, FA): use the FP16/int8/FP32 peak for the kernel's
  actual arithmetic.
- Matvec/MoE (`n` small): bandwidth-bound. Achieved fraction is against
  `128 GB/s * intensity`, not the int8 TOPS. A 4-column matvec has intensity
  ~10 FLOP/byte, ceiling ~1.25 TFLOPS.
- Rank by deficit = `time * (roofline - achieved)`, using the correct roofline
  for the shape. The largest absolute deficit wins; a single class cannot give
  2x end-to-end because of Amdahl.

## Attribution

`GGML_VK_PERF_LOGGER=1` on a `llama-bench` prefill arm, then
`bench/tools/vk_perf.py <log> --steps N` (per-op timing from the logged steps;
the last block is the health step, not prefill). `bench/parse_vk_perf.py` is the
legacy result-log parser; do not use `--last` as a prefill measurement.
The logger reports GFLOPS from the op's nominal shape. For sparse FA that is
**dense-equivalent**: the kernel gathers `n_sel` rows, not the whole KV, so the
reported TFLOPS is an overcount. Use gather bytes and `n_sel` for sparse FA,
not the dense GFLOPS.

## Host-stage profiling

Kernel-only traces miss CPU work between GPU dispatches (notably Qwen4 PLE
hash/prefetch/CPU `get_rows` on the lazy 20.27 GiB engram table), input copies,
graph splits and HIP API waits. `bench/run.py host` is the diagnostic for that
gap: it runs `llama-bench` under `rocprofv3 --runtime-trace` (default), a
lighter `--kernel-trace` floor, or `--sys-trace`, and concurrently samples only
the target process from `/proc` (per-thread CPU, faults, I/O, RSS per GGUF
mapping from `smaps`, and in-band sclk). `bench/tools/host_profile.py` cuts bins at graph anchors (`qsa` indexer
starts or a marker kernel) and reports, per prefill ubatch or decode token:

- period `wall` = start of anchor *i* to start of anchor *i+1*;
- `gpu_busy` = union of kernels + memory copies clipped to the period;
- `host_gap = wall - gpu_busy`, split into GPU-idle time inside any HIP API
  interval (`idle_api`) and GPU-idle host time outside HIP API (`idle_host`);
- the sampler window over the complete measured bins: CPU seconds by thread,
  minor/major faults, block reads, GGUF mapping RSS, sclk, and the 0.5 s sysfs
  diagnostics (`mclk`/`fclk`/`socclk`/`dcefclk`, amdgpu edge temp/PPT,
  k10temp, CPU scaling frequency). GGUF `Rss` is mapped resident PTEs, not the
  whole page cache: `MADV_WILLNEED`/readahead can raise `read_bytes` without
  raising `gguf_rss`, so read both.

Timed `b`/`trace`/`server`/`op` runs write the same diagnostic series to
`sys-*.json` in the run directory (`summary` + `samples`, with `t` relative to
sampler start for those files; `host` keeps monotonic `t` aligned to its trace).
Sampling is read-only sysfs and does not change the work; the series is for
diagnosing between-run drift (clocks, temperature, PPT, CPU frequency), never
for normalizing or quoting throughput as e2e evidence. A compact `sys=mean/max`
summary is appended to the `summary.tsv` `note`; the `sclk` column keeps the
historical `sclk mean/max` field for compatibility.

Use `-r >= 2` and take the last `reps` prompt/decode runs (`host` computes
`--keep-last`); the final anchor bin has no next boundary and is excluded from
wall/gap means. The trace clock and Python `time.monotonic()` both read the
host monotonic clock in ns, so the sampler window is aligned; if it does not
overlap, host stats are skipped rather than misattributed. The sampler is
read-only and diagnostic: tracing/sampling perturb timings, so never quote
host-trace throughput as e2e evidence. **Tracer perturbation is part of the
host gap**: `--runtime-trace` instruments every HIP API call (hundreds to
thousands per token/ubatch on this build) and can make the traced host gap and
CPU time much larger than the untraced path; compare `--trace-mode kernel`
(same kernel/copy union, no HIP API callbacks) and an untraced same-binary
e2e arm before attributing a host gap. Page-fault counts, per-GGUF RSS and
disk-read bytes are real observations (subject to the tracing changing overlap),
not tracer CPU. `idle_host` is host CPU time outside HIP API, not a named
function; it can contain PLE/CPU-backend gather, input prep/hash/copies and
scheduler work. To attribute a specific stage, compare shapes/phases and, if
needed, add a default-off source phase timer rather than guessing from the
aggregate. `run.py op` records in-band sclk over the target process's lifetime
in the `sclk` column; a short op can still start on the clock ramp and its mean
includes init, so use sclk to detect/reject low-clock samples, not convert
mean-clock deltas into performance.

**Server async brackets** (`--spec-profile` `srv_*`/`spec_*`) wrap async draft/
target calls and can absorb pending GPU work; do not treat a raw bracket as a
synchronous stage cost. Reconcile them with `--trace` or a host-stage timeline
(source-timestamp / GPU timeline) before attributing injection, draft or host
cost. The server trace report calls `set_rows` as the feature-extraction path
but target-vs-draft attribution remains manual.

## DRAM PMU byte profiling

`amd_df` exposes four general counters for the four DRAM channels, so read
data beats (umask `0xffe`) and write data beats (umask `0xfff`) are two
separate runs, never multiplexed; each beat is 64 B and the four channel
events are summed. The uncore PMU needs `CAP_PERFMON`: run
`bench/run.py b abs TAG BIN DEPTH ... --dram read` (or `write`); when the
current process lacks the capability, `run.py` re-execs itself under
`BENCH_PERF_PYTHON` (the capability copy, `.env`). Without it the command
fails with the `dram_counters.py --probe` hint. `BENCH_PERF_PYTHON` is a local
machine path, not a gate knob.

What it does: truncates the run log, starts a watcher on it, enables the PMU
group immediately before `execute`, passes `--progress` to `llama-bench`, and
reads the live channel counts at each progress marker (reading while enabled
does not reset the counters). The markers split launch (process/runtime
startup), `load+init`, warmup, depth fill (including cached-state markers on
later reps) and each timed prompt/generation rep; after the target exits the
counters are disabled and read. A `--dram-idle` baseline (default 2 s; 0
disables, recorded as `idle.combined_gbps = null`) is sampled before and after
the target with no workload; `net` values subtract that average rate over each
interval. The artifact `dram-<label>-<shape>-<run>-<group>.json` records every
phase (`raw_bytes`, `net_bytes`, `raw_gbps`, `net_gbps`, `seconds`, `timed`,
`ends_process`) plus:

- `timed`: all prompt/generation phases (tokens = pp/tg per phase);
- `timed_marker_bounded`: the same excluding the final phase that runs to
  process exit, so process teardown bytes do not leak into the timed total;
- `process`: whole target-process window;
- `idle.before`/`idle.after` raw samples and `idle.combined_gbps`.

`--dram` is a diagnostic byte account, not an accept gate. It counts all DRAM
reads/writes in the package/system window (GPU, CPU, page cache, desktop
background) and cannot split GPU from host traffic; the idle baseline is an
estimate and background varies by ~1–3 GB/s on this desktop, so quote raw and
net, the shape, model, KV, exact command and base/peak clocks, and use it
together with traces/op timings. `run.py host --dram` and `run.py server
--dram` use `DramTimeline` (same `PmuGroup`, cumulative samples every
`--dram-interval`, 2 s idle before/after) and write `dram-timeline-*.json` /
`dram-server-*.json`; `host_profile.py --dram-timeline` integrates samples
linearly onto anchor bins and splits net bytes between GPU-busy and host-gap
time (per-bin `dram_*` columns in `host-bins-*.tsv`). The timeline is
platform-wide; during host gaps it can contain CPU/PLE/copy/background traffic
and 0.5 ms sampling still smooths sub-ms edges, so use it to size the gap-time
share, not to assign a specific function. Server artifacts store request rep
windows and slot-action hooks (`_slot_action` timestamps) so spec-decode,
concurrency, multimodal and checkpoint-restore bytes can be integrated from the
same timeline. Multimodal request accounting: `--image` / `--audio` add typed
chat content; compare the request window against a same-prompt text control
(the window includes projector weight reads/encode and extra prompt tokens, not
server load which happens before the timeline starts). To calibrate ceilings
with the same counters, `peak_ops` now has `dram_add` (2r:1w), `dram_read`
(`ggml_sum_rows` 256 MiB), `dram_write` (`ggml_fill_inplace` 256 MiB), and
quantized weight-stream `dram_matvec_{q4k,q4_0,iq4xs}` (32768×4096 weights,
n=1); use `--counters`/`--group` selection as appropriate and subtract a
1-rep control from a 2000/4000-rep target with idle baselines. Because the
CAP_PERFMON interpreter runs in secure-exec mode, glibc strips an outer
`LD_LIBRARY_PATH`; pass `env LD_LIBRARY_PATH=<rocm>/lib
PEAK_CASE=<case> GGML_CUDA_ENABLE_UNIFIED_MEMORY=0 <peak_ops_hip> ...` as the
child command after `--`. Actual model traffic is not 2:1: prefill is
2.3–11:1 read:write raw and decode is ≥15:1 (pure read), so use the pure-read
ceiling for decode and directional ceilings for prefill. Marker boundaries are
polled every 5 ms, so each phase boundary carries only that window's tiny
traffic drift; phase totals for multi-second phases are well below 1 %. When
`-d > 0` and `-r > 1`, the cached-depth restore between reps is included in
the preceding timed phase interval (llama-bench emits the next marker after
the timed call returns), so for a clean depth-phase account use `-r 1` or read
`depth run`/`load+init` phases separately. The first run to use it was
calibration against the `peak_ops` proxy in
`bench/results/MEMORY-BW-SOURCES-2026-12-13.md`; current workload captures live
under `$BENCH_ROOT/results/runs/<tag>/`. Rootless `VK_KHR_performance_query`
is implemented separately in `tools/vk_perf_query.cpp` (RADV exposes 16
counters; single counter per query avoids a multi-pass stall); it is a GPU-only
microbench tool, not yet wired into llama.cpp Vulkan dispatches.

## KLD gate and context cap

**Stock/upstream tool (and any worktree without the streaming patch):** the tool
buffers `n_ctx * n_vocab * 4` f32 logits when `num_batches > 1`. On this
host/model the practical full-vocab cap is ~4K:

| ctx | f32 logits |
|---:|---:|
| 512 | 0.47 GiB |
| 4096 | 4.1 GiB |
| 8192 | 8.1 GiB (borderline) |
| 16384 | 15.2 GiB (OOM with the 19 GiB backbone) |

The cap is `(RAM - model - KV) / (n_vocab * 4)` tokens, not a fixed context.
`--chunks` are separate `n_ctx` windows, not a continuous KV.

**`ppl --ub 1` is NOT exempt from the cap on stock builds** (corrected
2026-12-14). `perplexity.cpp` does `logits.reserve(size_t(n_ctx) * n_vocab)`
whenever `num_batches > 1`, which is exactly the `--ub 1` case: capacity is
`n_ctx * n_vocab * 4` (11.4 GiB at 12,288) and only the last half of the rows is
written (~5.7 GiB). Measured on the iter14 run: `--ctx 12288` reserved
**11.4 GiB** on top of the 18 GiB GTT, bringing a 30.6 GiB box to 30 GiB used
with 1.5 GiB swapped. It still completes at 12K; at 16K it would OOM on a stock
build.

**Streaming tool patch (streaming log-softmax per batch, branch `tools/kld-stream`,
commit `fca76e14b`, in `llama-fork-dual`):** processes each batch's rows as they
finish, removing both `logits.reserve` and the full-chunk uint16 `log_probs`
buffers in the PPL/save-logits and KLD paths. Verified 2026-12-16: PPL identical
at `-c 512 --chunks 4 --ub 512`, `--chunks 2 --ub 64`, `--chunks 1 --ub 1`;
`--save-all-logits` output byte-identical at ub64 chunks2; KLD reads old-format
base at ub64. Use this build for a true 12K decode-path full-vocab KLD; note
`bench/run.py k`/`logits` `--ub N` controls the ubatch. Evidence:
`bench/results/TOOL-PERFLEXITY-STREAM-2026-12-16.md`.

**What the gate compares.** The same configuration on both sides, **including
the KV quant**: our build vs the reference at `q4_0` vs `q4_0`, `q8_0` vs
`q8_0`, same `-c`, `--chunks` and `-ub`. A `q8_0 → q4_0` number is context, not a
gate — q4_0 being worse than q8_0 is an upstream tradeoff the user opts into, so
the only question is whether our q4_0 path is worse than upstream's q4_0. The
same principle applies to any other config axis (flash-attn on, KV unified,
sparse ratio): hold it fixed, or the comparison measures the config.

**Cross-backend comparisons (owner, 2026-12-15).** The 0.000000 / top-p 100 %
"same-binary control" gate above is for patches within one backend/binary.
Backend changes inherently shift numerics — Vulkan vs HIP has nonzero KLD at the
same config, and so will an out-of-tree NPU backend. Compare a backend change
against the same-config baseline of the *other* backend, report mean/median/
99.9/max KLD and top-p, and read it next to the known cross-backend drift; do
not demand bit-identity across backends. The KV quant rule still holds.

The sparse gate is `KV >= max(4096, ratio*n_kv_max)`. Qwen4 needs 12,306 at the
default ratio 6, so 512/4K/8K never fire it. The production 16K sparse path is
covered by 16K PPL equality plus the sparse `FLASH_ATTN_EXT` cases. For a forced
sparse full-vocab KLD use `GGML_VK_FA_SPARSE_PREFILL_RATIO=1 --ctx 4096
--chunks 1` on both arms; label it a forced numerics gate, not the production
shape. q8_0 is expected bit-identical (control level: mean 0, max ~4.3e-5,
top-p 100%); q4_1/q5_1 may differ by 1 ulp. A full-vocab 16K sparse KLD is
enabled by the streaming/per-batch tool patch on branch `tools/kld-stream`
(`fca76e14b`); stock builds still need it. Never use a top-k approximation.

## Harness

Upstream tools only. Single-stream evidence comes from `llama-bench` via
`bench/run.py`; `llama-server` is the startup/load smoke except for multi-stream
serving measured by `bench/run.py server`.

Use only `bench/run.py` (the tester subagent is the only GPU owner for an
approved plan). Typical A/B and quality commands:

```bash
bench/run.py b abs  <tag> "$BENCH_SRC/llama-fork-dual/build/bin/llama-bench" 16384 --pp 2048 --tg 0 --kv q8_0 --dev ROCm0 --reps 5
bench/run.py b pair <tag> "$BENCH_SRC/llama-fork-dual/build/bin/llama-bench" "$BENCH_SRC/llama-upstream-dual/build/bin/llama-bench" 16384
bench/run.py k      <tag> "$BIN/llama-perplexity" "$BIN/llama-perplexity" --ctx 512 --chunks 4 --env-base ... --env-test ...
bench/run.py ppl    <tag> "$BIN/llama-perplexity" --ctx 12288 --ub 1 --chunks 1
```

`bench/run.py` enforces `systemd-run --user --scope -p MemoryMax=27G
-p MemorySwapMax=0`, the package-busy/one-owner guard and the 16K trace cap; do
not invent a bare `llama-bench` command as evidence. `suite --plan bench/suite.json`
runs the full matrix; `bench/suite.cfg1215r5.json` is the archived two-gate plan
that reproduces the published `cfg1215r5` rows. Commands, flags and runtime
modes are in `bench/README.md`. Without `-lzm on` the PLE loads resident and
OOMs the session.

## Files

- `ggml/src/ggml-vulkan/ggml-vulkan.cpp`: `get_mmq_*`, `get_mmvq_*`,
  `get_fa_tuning_params*`, dispatch, per-arch tables.
- `ggml/src/ggml-vulkan/vulkan-shaders/`: `mul_mm*.comp`,
  `mul_mat_vec*.comp`, `mul_mat_id*`, dequant shaders, `flash_attn*`.
- `ggml/src/ggml-vulkan/ggml-vulkan-types.h`: pipeline state and context.
- `tests/test-backend-ops.cpp`: op test matrix; add the shape you change.
- `vulkan-shaders-gen.cpp`: compiles one `.comp` per specialization; the
  shared `.glsl` helpers (`flash_attn_dequant.glsl`, `dequant_funcs.glsl`,
  `mul_mmq_funcs.glsl`) are the quant-generic path.

## References

- Khronos Vulkan spec, Vulkan Guide, validation best practices.
- RDNA3.5/RDNA3 ISA guides; AMD RDNA performance guide and occupancy articles.
- AMD RDNA3.5 system optimization (gfx1150/1151/1152) and `amdgpu` docs.
- llama.cpp Vulkan source, `docs/ops/Vulkan.csv`, the MMQ / `MUL_MAT_ID` PRs.

## Iteration

1. Profile the current build.
2. Rank by deficit with the correct roofline.
3. Read the dispatch and shader for the top op.
4. Make the smallest generic change that could move it.
5. Build, bench the same arm (same batch, stock), confirm the op improved.
6. KLD gate; reject anything above the control/floor.
7. Re-profile; repeat until the top ops are at 70%+ of their rooflines or the
   remaining gain is below noise.

## Do not

- Hardcode this model's shapes or expert counts.
- Trade quality for speed; the KLD gate is the gate.
- Change the host power/CPU configuration mid-campaign. The benchmark standard is
  the `gpu-first` TuneD profile (`bench/host/`): 65 W package ceiling, CPU boost
  capped at 3.5 GHz. Rows measured under a different profile are not comparable;
  state the profile with any absolute number.
- Commit PR/issue drafts.
- Run a build while a benchmark arm is running.
- Start from the rejected `#33412` codegen branch.

## Runner

`bench/run.py` is the only entry point; its commands, flags, runtime modes and
output layout are in `bench/README.md`. What this document owns is the protocol
around it: the `pp2048` headline shape, same-batch pairing, the KLD cap, and the
traps below.

- **`-r 3` under-reports short rows; the suite uses `-r 5`.** A `pp2048@16K`
  rep is ~7 s, so reps 1-2 are still on the clock ramp. The median of 3 is the
  2nd sample (inside the ramp), the median of 5 is the 3rd (steady). Measured
  2026-12-13: the same row gave 283.72 +/-18.99 at `-r 3` and 298.71 +/-0.69 at
  `-r 5`, a 5.3 % difference. Long rows (128K) are less affected because the
  ramp is a smaller share of the rep.
## Known measurement traps

- **The package is shared: no CPU-heavy work during a measurement.** The CPU and
  the CUs draw from one 65 W budget, so a build, `llama-quantize`, `xz`/`zstd` or
  a large copy beside a run moves throughput by ~2–4 %. `run.py` now refuses to
  start when it sees one (`BENCH_ALLOW_BUSY=1` overrides, deliberately only).
  Measured 2026-12-14: a build inside the E4 window produced a 22.76 t/s sd on
  one arm and 2068 MHz clocks; those rounds were discarded.
- **The recorded mean sclk is diluted by the model load.** The sampler runs for
  the whole process, and the load phase sits at the idle clock, so a 16K run that
  spends 20 s loading then 70 s at 2.6 GHz reports a mean near 2.25 GHz. Compare
  the `sclk max` column across sessions; do not convert a mean-clock difference
  into a performance difference.
- **The mmproj encode is short and starts on the clock ramp.** A single-image
  `llama-mtmd-cli` process spends ~18–20 s loading, then the ~2.4 s encode starts
  near 1.8–2.0 GHz and averages only ~2.3 GHz (the following decode reaches
  ~2.9 GHz); cold single-image encode timing is noisy. For steady-state vision
  encode use `bench/mmproj.py --warmup-images 1` (second image in the same
  process, measured at ~2.97 GHz) and `--clock-trace` to verify the clocks.
  Record `warmup_images` and the measured per-image encode value, not the
  whole-process mean.
- **A bundle must not contain the backend.** `LD_LIBRARY_PATH` is searched before
  the binary's `$ORIGIN` RPATH, so a copied `libggml-hip.so` in the bundle's
  `lib/` shadows a freshly built one and env gates look inert (measured
  2026-12-13: the GDN chunk gate "did nothing" for 20 minutes). The bundle holds
  only the ROCm runtime.
- **`test-backend-ops` prints one row per case**, and a case filter is a regex on
  the params text. `run.py op` refuses an ambiguous match; pass `--case` with the
  full `a=1,b=2` string you mean.
- Per-call times from a single trace drift ~1.8x between trace runs. Do not
  window a trace by time; bucket it by ubatch (`tools/trace_bins.py`), which
  yields one row per depth inside one run.
- The box throttles after long sessions (2.6-2.7 GHz fresh, 2.3-1.9 GHz hot),
  which is a ~5 % absolute shift. Every runner records the in-run mean clock;
  quote it with any absolute number, and prefer paired deltas.
- `pp2048` is the headline shape; `pp512` over-reports the amortized rate.
- Sparse attention only pays above ~9.5K KV; below that the dense path is faster.
- Stock upstream loses ~35 % from 16K to 64K, we lose ~10 %
  (`bench/results/DEPTH-VS-STOCK-2026-12-13.md`): the flat curve is the sparse
  patches, not tuning.
- A benchmark harness must be idle apart from sysfs polling during a run; parsing
  a large trace concurrently steals cores from the measured window.
