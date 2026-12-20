# Profiling gaps closed: PMU timelines, spec/serving/multimodal bytes, long context, VK counters (2026-12-20)

Status: **harness extensions implemented and first measurements completed** for
the gaps listed in `PROFILING.md`: time-resolved PMU alignment to host-trace
anchors, speculative/concurrent/slot/multimodal DRAM accounting, 64K/128K
long-context decode bytes, shape-specific quantized weight-stream roofs, and a
rootless `VK_KHR_performance_query` reader. No source/model patch; baseline
`d830ee1d3` unchanged. Raw runs live under `$BENCH_ROOT/results/runs/pmu-*`.

## Harness additions (all diagnostic; not gates)

- **`run.py host --dram read|write --dram-idle S --dram-interval S`**: adds a
  `DramTimeline` (cumulative `amd_df` read/write bytes sampled at
  `--dram-interval`, default 10 ms; 0.5 ms for sub-10 ms gaps) while the traced
  target runs, with 2 s idle baselines. Writes
  `dram-timeline-<shape>.json`. `tools/host_profile.py --dram-timeline`
  integrates the cumulative curve onto anchor bins and splits net bytes
  between GPU-busy and host-gap intervals; new `dram_*` columns in
  `host-bins-<shape>.tsv`, `host-report-<shape>.json`, and text output.
- **`run.py server --dram read|write`** (plus `--dram-idle`,
  `--dram-interval`): `DramTimeline` around the measured request reps and slot
  actions, writing `dram-server-<shape>-<stamp>-<group>.json` with per-rep
  timestamps/token counters/`cache_n`/draft counters and per-slot-action hooks
  (`_slot_action`: save/erase/restore timestamps, status). New `--image PATH`
  and `--audio PATH` content parts for `--chat` (`image_url` / `input_audio`),
  optional `--image-max-tokens N` forwarded to the server. Text-only controls
  use the same server/config/prompt without media.
- **`tools/peak_ops.cpp`**: fixed DRM clock path to scan
  `/sys/class/drm/card*/device/pp_dpm_{sclk,mclk}` (card is 1 here, not 0);
  added pure read/write streams and quantized weight-stream matvec cases:
  - `dram_read` (`ggml_sum_rows` over [4096,16384] f32 = 256 MiB read/rep)
  - `dram_write` (`ggml_fill_inplace` over 64M f32 = 256 MiB write/rep)
  - `dram_matvec_q4k` / `dram_matvec_q4_0` / `dram_matvec_iq4xs`:
    `ggml_mul_mat(weight [32768x4096] quantized, F32 [4096x1])`, reading
    75,497,472 B (q4 types) or 71,303,168 B (IQ4_XS) per rep.
- **`tools/vk_perf_query.cpp` + `tools/vk_stream.comp`**: rootless RADV
  `VK_KHR_performance_query` reader (Vulkan 1.4.354, queue family 0). Runs a
  SPIR-V compute stream over two 128 MiB storage buffers inside a performance
  query pool and prints counters; optional `--counters` selects a single
  counter per query. Build/run instructions in the source header. Compiled
  binaries live in `/tmp/opencode` (not committed).
- **PMU method fixes from this pass:** CAP_PERFMON Python runs in glibc
  secure-exec mode, so an outer `LD_LIBRARY_PATH` is stripped before spawning
  children; pass `env LD_LIBRARY_PATH=...` as the child command after `--` when
  wrapping ROCm/peak_ops binaries. `_SLOT_EVENT_HOOK` records slot-action
  timestamps for server timelines.

## 1. Shape-specific quantized weight-stream roofs (peak_ops PMU vs proxy)

Run per case: 1-rep control and 4000-rep target under `dram_counters.py
--group read -- ...` with idle 2 s before/after; clock scan now reports
`pp_dpm_sclk` (sclk starts low/ramping during first burn, ends at ~2.90 GHz;
proxy is the op's internal median). Raw = control-subtracted PMU bytes/time,
which includes ~2–5 GB/s background; net range uses idle before (2.48) and
after (5.02) GB/s as bracket.

| case (weight bytes/rep) | Δt / raw bytes | raw GB/s | nominal error | `peak_ops` proxy GB/s | net range GB/s |
|---|---:|---:|---:|---:|---:|
| `dram_matvec_q4k` (75.50 MB) | 2.978 s / 308.006 GB | 103.43 | +2.02 % | **98.69** | 98.4–101.0 |
| `dram_matvec_q4_0` (75.50 MB) | 3.092 s / 308.383 GB | 99.74 | +2.14 % | **101.89** | 94.7–97.3 |
| `dram_matvec_iq4xs` (71.30 MB) | 2.868 s / 290.1 GB | 101.16 | +1.75 % | **101.43** | 96.1–98.7 |

**Meaning:** the quantized matvec kernel itself already runs at ~99–102 GB/s
(the pure-read roof range) for these weight shapes. The model decode gap
(Muse 81 net, Gemma 68, Qwen 61 GB/s) is therefore extra kernels/attention/
host/launch and model-shape effects, not a DRAM-ceiling limitation of the
weight-stream matvec.

## 2. Time-resolved PMU aligned to host-trace anchors

Fine timeline (`--dram-interval 0.0005`, 0.5 ms; kernel trace mode, reps 2:
127 complete decode bins). Platform-wide PMU bytes split into GPU-busy vs
host-gap time (kernel-only trace has no HIP API/copy trace):

| model d0 tg64 | wall ms | kernel busy ms | host gap ms (%) | net read GB/s | busy GB/s | gap GB/s | gap byte fraction |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen4 | 46.03 | 38.57 | 7.45 (16.2 %) | 60.74 | 64.88 | 39.33 | **10.5 %** |
| Gemma4-26B | 35.65 | 32.17 | 3.48 (9.8 %) | 63.30 | 64.80 | 49.47 | **7.6 %** |

- Busy-window rate ~65 GB/s for both; gap windows still show ~39–49 GB/s of
  platform-wide DRAM reads. That is not a zero-traffic idle: it includes
  CPU/PLE gather/page-cache/kernel-side background plus residual time-sampling
  boundary blur (short gaps are only a few 0.5 ms samples; trace perturbation
  raises per-token bytes vs untraced PMU). It shows host gaps cost ~8–10 % of
  DRAM bytes in addition to ~10–16 % of wall time; do not subtract the gap
  time as pure idle, and do not assign the gap bytes to one function from this
  signal alone.
- Host trace still perturbs: net bytes/token here 2.796 GB Qwen / 2.256 GB
  Gemma vs untraced PMU 2.690 / 2.242 GB/token.

## 3. Speculative decode and concurrent serving DRAM accounting

Server PMU windows (`--reps 3 --cache-prompt`): rep 1 fills prompt; rep 2/3
are cache-hit decode (cache_n 183–243 of prompt totals). Net bytes/output
token from per-rep cumulative integration:

| arm | cached net GB/output token | cached decode t/s | note |
|---|---:|---:|---|
| Gemma4-26B np1 no draft | 2.307–2.313 | 29.2–29.3 | rep1 cold 26.09 summary mean |
| Gemma4-26B np1 MTP n_max4 | **1.582–1.586** | **39.6–40.1** | **−31 % bytes, +36 % cached speed**; draft accepted 47/61 |
| Gemma4-26B np4 no draft | 1.169–1.177 | ~58.2–59.0 aggregate | concurrency itself ~−49 % bytes/output vs np1 |
| Gemma4-26B np4 MTP n_max4 | **0.736–0.757** | **65.3–66.1 aggregate** | **−36 % bytes, +11–12 % cached speed** vs np4 no draft; summary mean 58.34 ± 12.73 includes cold rep1 |
| Muse np1 no draft | 15.482–15.513 | 5.36–5.42 | summary mean 5.10 ± 0.52 incl. cold |
| Muse np1 DFlash2 n_max15 | **3.163–3.464** | **15.5–17.0** | **−78 % bytes, ~3× cached speed**; summary mean 13.92 ± 4.07 incl. cold; draft accepted ~54/124–53/139 |

- MTP/DFlash reduce **DRAM bytes per output token** as expected: the target
  reads weights once per verify pass, amortizing over accepted tokens. At np4
  MTP's speed gain drops to ~11–12 % even though bytes fall 36 %, because
  achieved DRAM rate falls to 49 GB/s (vs 69 no-draft np4): draft/extra
  compute/launch becomes the limiter once concurrency already amortizes target
  weights. This supports adaptive draft length as a compute-vs-bytes tradeoff,
  not a pure byte win.
- np4 no-draft cached total bandwidth ~56–69 GB/s; MTP np4 ~49 GB/s; np1
  no-draft ~67 GB/s; np1 MTP ~63 GB/s.

## 4. Checkpoint slot save/erase/restore PMU windows

`pmu-srv-gemma-slot` (Gemma no draft, depth-prompt 4096, ctx16384, slot file
`restore-deep.bin` 380,133,368 B, validation ok):

| action | status | wall | raw GB | net GB | net GB/s |
|---|---:|---:|---:|---:|---:|
| save | 200 | 0.110 s | 1.753 | **1.499** | 13.6 |
| erase | 200 | 0.029 s | 0.448 | 0.381 | 13.2 |
| restore | 200 | 0.104 s | 1.165 | **0.926** | 8.9 |
| restore missing file | 400 | 0.042 s | 0.650 | 0.553 | 13.1 |
| restore truncated | 400 | 0.001 s | 0.0008 | 0.000 | — |
| restore wrong config | 400 | 0.001 s | 0.0006 | 0.000 | — |

Slot save/restore moves ~1–1.5 GB net DRAM per 380 MB state in ~0.1 s
(~2.4–3.9× file bytes; page-cache/disk and CPU copies count in the
platform-wide PMU). That is small vs long-context decode but measurable at
checkpoint boundaries; validation passed and bad files do not load.

## 5. Multimodal vision/audio request traffic

Same server/model/prompt with a single request (`--tg 8 --reps 1`, fresh
cache), text control vs one image/audio content part. Net DRAM covers the
request window (projector weights/encode + extra prompt tokens + decode);
model/projector load precedes the timeline window.

| request | prompt_n text → media | prompt_ms text → media | net GB text → media | Δ net GB | decode t/s text / media |
|---|---:|---:|---:|---:|---:|
| Gemma4-26B image (`muse-vision-smoke.png`, max-tok 512) | 51 → 125 | 1074 → 1960 | 35.33 → 60.45 | **+25.1 GB** | 28.9 / 28.5 |
| Muse image (same png, max-tok 512) | 188 → 352 | 2770 → 6606 | 175.23 → 231.04 | **+55.8 GB** | 5.43 / 5.45 |
| Gemma4-E4B audio (`gemma-audio-smoke.wav`) | 51 → 181 | 508 → 1536 | 24.83 → 30.02 | **+5.19 GB** | 30.0 / 29.0 |

Vision adds 74 (Gemma) / 164 (Muse) prompt tokens and ~0.9 / 3.8 s prompt
latency for +25 / +56 GB DRAM on the request; E4B audio adds 130 prompt
tokens, +1.03 s, +5.2 GB. Decode t/s is essentially unchanged, so multimodal
cost is prompt/projector-side bytes and latency; cache/prefix reuse and
image/audio token caps matter more than decode kernels for these requests.

## 6. Long-context decode PMU (64K, and Gemma 128K)

`run.py b abs --tg 128 --pp 0 --reps 2 --dram read`; clean timed first rep
(teardown excluded), q8_0/q8_0, gates on. Net read GB/token vs depth:

| model | d0 | d16K | d64K | d128K | 16K→64K net delta | 64K→128K net delta | active weights |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen4-35B IQ4_XS | 2.690 (61.4 GB/s, 23.33 t/s) | 2.842 (62.4, 22.25) | **2.875 (59.6, 21.36)** | — | **+0.033 GB (+1.2 %)** | — | 2.659 |
| Gemma4-26B Q4_K_XL | 2.242 (68.0, 30.51) | 2.622 (67.5, 26.12) | **3.211 (64.7, 20.56)** | **4.024 (63.2, 16.17)** | **+0.589 GB (+22.5 %)** | **+0.813 GB (+25.3 %)** | 2.190 |
| Muse-30B Q4_K_XL | 15.210 (81.0, 5.35) | 15.334 (81.0, 5.29) | **16.137 (80.9, 5.03)** | — | **+0.803 GB (+5.2 %)** | — | 14.917 |

- **Qwen4 64K:** sparse/top-k keeps bytes nearly flat (+1.2 % from 16K, 8.1 %
  above active weights); t/s drops only 4 %; bandwidth falls slightly to
  59.6 GB/s net (~59 % pure-read roof). Long-context Qwen cost is
  attention/host/launch, not KV bandwidth; sparse-KV byte reduction has
  almost no remaining headroom.
- **Gemma4-26B 64K/128K:** +22.5 % bytes vs 16K and another +25.3 % to
  128K, exactly linear in depth (~12.3–12.7 KB per context token; global-layer
  q8 KV growth; SWA layers flat). KV+attention is 32 % of read bytes at 64K
  and **45.6 % at 128K** (4.024 vs 2.190 GB active weights). t/s falls 21.3 %
  at 64K and another 21.4 % at 128K (26.12→20.56→16.17), matching the byte
  growth while achieved net bandwidth stays 63.2–67.5 GB/s — Gemma long-context
  decode is bandwidth/bytes-bound. Global KV/quantization/attention-byte work
  matters much more here at 64K–128K than on Qwen/Muse.
- **Muse 64K:** +5.2 % bytes, t/s drop 4.9 %, achieved rate flat 80.9 GB/s =
  ~80 % pure-read roof; 7.6 % above active weights; dense weight stream
  dominates and decode is bandwidth-bound.
- Depth fill times (prefill not timed, only cleanup phases): Qwen 64K 219 s /
  7.19 TB read; Gemma 64K 358 s / 6.69 TB; Muse 64K 800 s / 29.18 TB; Gemma
  128K 1489 s / 16.43 TB (total wall 1532 s). These fills dominate wall time
  and are excluded from timed decode.
- **384K remains unmeasured** (exponential-ish fill time and GTT/MemoryMax
  limits; single fills would take hours).

## 7. Rootless VK_KHR_performance_query (RADV)

- `vk_perf_query --list-counters`: RADV (Radeon 860M, Vulkan 1.4.354,
  queue family 0) exposes **16 counters**: GPU active cycles, Waves, VALU/SALU
  instructions, VMEM/SMEM/LDS/GDS instruction counts, VALU/SALU busy, VRAM
  read size, VRAM write size, L0/L1/L2 cache hit ratios.
- Single-counter query runs complete in ~0.05 s host wall (`passes=1`,
  `query_result=0`, binary `/tmp/opencode/vk_perf_query` built from
  `tools/vk_perf_query.cpp` + `vk_stream.comp` SPIR-V over two 128 MiB storage
  buffers, 20 dispatches; expected 2,684,354,560 B each direction):
  - **VRAM read size:** 2,684,364,224 B — **+9,664 B (0.0004 %)** vs expected.
  - **VRAM write size:** 4,025,909,952 B — **~1.50×** expected (counter/extra
    write-allocation semantics; direction works but absolute write needs
    calibration).
  - **L2 cache hit ratio:** 33.333 %; **L1 hit ratio:** ~3e-6.
  - **GPU active cycles:** 151,122,428 in 0.0516 s (~2.93 GHz); **Waves:**
    10,485,760 exactly (33.55M threads × 20 dispatches / 64 lanes);
    **VALU instructions:** 42,287,680.
- Combining memory counters in one query produced `passes=2` and stalled the
  tool (>30 s CPU) with empty output; selecting one counter per query avoids
  that RADV implementation cost. The reader validates GPU-only counters on a
  synthetic Vulkan dispatch; it is not yet hooked into llama.cpp's Vulkan
  backend per-kernel dispatches.

## Caveats and remaining gaps

- **384K** and most long-context **prefill** PMU profiles are not measured
  (fills take 13–25 min at 64K/128K and hours at 384K; GTT/MemoryMax risks);
  the 128K Gemma row is a single-session decode guard point, not a full matrix.
  Gemma 128K sclk includes the 1489 s fill ramp (summary max 3000 MHz, mean
  2561, clean timed rep at high clock; net rate 63.2 GB/s).
- VK performance counters are only in the standalone compute microbench; no
  llama-Vulkan backend instrumentation and no per-kernel GPU-only counters on
  HIP. VRAM write counter needs a calibration vector; multi-counter queries
  are impractical on this RADV path.
- Host-timeline gap bytes include CPU/PLE/page-cache/background and ≤0.5 ms
  sampling blur; no named host-phase timer or power/temperature per phase.
- Multimodal coverage is one image/audio clip per model, fresh cache; repeated
  image/audio caching, multi-image/video, and real-swap request concurrency are
  not profiled. np4 is Gemma MTP/no-draft only. PMU net values remain sensitive
  to ~1–3 GB/s desktop background (raw counts are direct).
- Everything is diagnostic; no model/source patch and no change to quality or
  e2e gates.

Raw artifacts: `/var/home/fine/llama-swap/bench/direct/results/runs/{pmu-*}`;
logs for the missing-things batch: `/tmp/opencode/missing-things/`.
