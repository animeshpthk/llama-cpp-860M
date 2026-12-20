# PMU DRAM read/write byte profile — Qwen4, Gemma4-26B, Muse (2026-12-20)

Status: **method implemented and validated (including a same-session PMU
ceiling calibration); first full read/write DRAM byte profile for the three
active models. No source/model change; baseline unchanged.** Raw model runs:
`$BENCH_ROOT/results/runs/pmu-*` (24 tags, all exit 0). Follow-up profiling
gaps (time-resolved host timeline, spec/concurrent/slot/multimodal accounting,
64K/128K long context, quantized weight-stream roofs, rootless VK counters):
`PROFILING-GAPS-2026-12-20.md`.

## Question

What are the real DRAM read and write bytes and bandwidth during current
Qwen4, Gemma4-26B and Muse prefill/decode, and do they support the bandwidth
roofline, byte-removal claims and the prefill-vs-decode attribution? Previous
DRAM numbers were an op proxy (`peak_ops` 102 GB/s) plus one whole-process
`dram_counters.py` measurement at 16K prefill (`MEMORY-BW-SOURCES-2026-12-13.md`).

## Method

Added to the harness (commit `c45dccc75`):

- `bench/tools/dram_counters.py`: `PmuGroup` opens the four `amd_df` DRAM
  channel data-beat events (read umask `0xffe`, write umask `0xfff`; 64 B per
  beat, four channels summed), reads them live without reset, and
  `sample_idle(group, seconds)`. CAP_PERFMON is provided by the local
  interpreter copy `BENCH_PERF_PYTHON=/home/fine/bin/python3.15-perf`;
  `bench/run.py` re-execs itself under it automatically. Read and write are
  separate runs because the DF PMU has only four counters (8 events needed for
  both).
- `bench/run.py b abs|pair` and `suite`: `--model PATH`, `--dram read|write`,
  `--dram-idle S` (default 2 s). `llama-bench` runs with `--progress`; a
  watcher reads the live counters at each progress marker, cutting `launch`,
  `load+init`, warmup, depth-fill and each timed prefill/decode rep. Idle
  DRAM traffic is sampled for 2 s before and after the target and subtracted
  as `net = raw - idle_rate * seconds`.
- Artifact per run: `$BENCH_ROOT/results/runs/<tag>/dram-<label>-<shape>-<run>-
  <group>.json` with every phase (`raw_bytes`, `net_bytes`, `raw_gbps`,
  `net_gbps`, `seconds`, `timed`, `ends_process`), idle before/after samples,
  `timed` and `timed_marker_bounded`. **Timed results below use
  `timed_marker_bounded`**: the first timed rep (clean marker-to-marker), not
  the last rep whose interval runs through process teardown (teardown added
  20–25 GB read on prefill runs, e.g. Qwen pp-d0 rep2 171 GB vs rep1 148 GB).

Environment:

- Baseline source `/var/home/fine/gitclones/igpu-build` HEAD `d830ee1d3`
  (upstream `075e6c75d9` + 6 patches), build13526; binary
  `/var/home/fine/gitclones/llama-cpp-860M/build-igpu/bin/llama-bench`, sha256
  `cd6ea43bcc64f67642e71fa072603285e8219a2fd6dc13d0c400009d07eb4924`.
- Models under `/var/home/fine/gitclones/llama.cpp/models/`:
  `Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf`,
  `Gemma4-26B-A4B-QAT-Q4_K_XL.gguf` (Q4_0/F32 tensors),
  `Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf`.
- All runs by the `tester` subagent only, sequential, `gpu-first` TuneD
  profile active (`platform_profile=performance`), no `BENCH_ALLOW_BUSY`, no
  concurrent GPU/CPU-heavy work. Command template:

```
bench/run.py b abs <TAG> /var/home/fine/gitclones/llama-cpp-860M/build-igpu/bin/llama-bench DEPTH \
  --pp P --tg T --dev ROCm0 --reps 2 --dram-idle 2.0 --ub 0 --batch 0 --kv q8_0 \
  --env GGML_CUDA_MMVQ_FQ=2 --env LLAMA_IDX_K_RAW=1 --dram read|write --model <MODEL>
```

with `pp=2048,tg=0` or `pp=0,tg=128`, `DEPTH=0` or `16384`. Total elapsed
2266.8 s for 24 runs. t/s values are `-r 2` diagnostics from these runs, not
published benchmark rows.

### Same-session practical DRAM ceilings: mixed and pure directions

Before using a roof number, the streams were measured with the same `amd_df`
read/write counter method on the current baseline (2026-12-20, same
`gpu-first` profile, shortly after the model matrix). `peak_ops_hip` was built
from `bench/tools/peak_ops.cpp` against `build-igpu/bin` libs in `/tmp`, not
committed; this session added pure-read (`dram_read`, `ggml_sum_rows` over
[4096,16384] f32 = 256 MiB read/rep) and pure-write (`dram_write`,
`ggml_fill_inplace` over 64M f32 = 256 MiB write/rep) cases to the existing
`dram_add` 2-read/1-write case (512 MiB read + 256 MiB write per rep). All use
64M f32 elements. Commands per direction/case (idle before/after 2 s, 1-rep
control to remove process setup/warmups, 2000-rep target):

```
~/bin/python3.15-perf bench/tools/dram_counters.py --group read --seconds 2
~/bin/python3.15-perf bench/tools/dram_counters.py --group read -- \
  env LD_LIBRARY_PATH=/var/home/fine/llama-swap/bench/direct/dist/rocm/lib \
  PEAK_CASE=<dram_add|dram_read> GGML_CUDA_ENABLE_UNIFIED_MEMORY=0 \
  /tmp/opencode/peakops/peak_ops_hip 1 1
~/bin/python3.15-perf bench/tools/dram_counters.py --group read -- \
  env LD_LIBRARY_PATH=/var/home/fine/llama-swap/bench/direct/dist/rocm/lib \
  PEAK_CASE=<dram_add|dram_read> GGML_CUDA_ENABLE_UNIFIED_MEMORY=0 \
  /tmp/opencode/peakops/peak_ops_hip 2000 1
~/bin/python3.15-perf bench/tools/dram_counters.py --group read --seconds 2
```

and the same four with `--group write` / `PEAK_CASE=dram_add|dram_write` (the
inner `env` is required: the CAP_PERFMON interpreter runs in secure-exec mode
and strips an outer `LD_LIBRARY_PATH`).

**Mixed 2-read/1-write `dram_add`** (all exit 0, 82.57 s for the nine commands):

| group | idle before/after GB/s (combined) | 1-rep control s / raw GB | 2000-rep target s / raw GB | Δt / raw bytes over 1999 reps | net bytes (idle subtracted) | net GB/s | nominal bytes | net vs nominal | `peak_ops` proxy GB/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| read | 2.21 / 1.94 (2.074) | 1.546 / 11.026 | 18.611 / 1114.650 | 17.065 s / 1103.624 GB | 1068.24 GB | 62.60 | 1073.20 GB | −0.46 % | 94.61 (median 8512 µs) |
| write | 0.98 / 0.89 (0.937) | 1.279 / 5.805 | 18.364 / 553.613 | 17.085 s / 547.808 GB | 531.80 GB | 31.13 | 536.60 GB | −0.90 % | 94.38 (median 8533 µs) |

The read and write runs execute the same mixed kernel; common elapsed
(17.075 s mean) gives **mixed ceiling 93.71 GB/s net** (96.72 GB/s raw
including 3.01 GB/s idle). Proxy 94.38–94.61 GB/s is 0.7–1.0 % above net.

**Pure read `dram_read` and pure write `dram_write`** (all exit 0, 53.62 s
for the eight commands):

| stream | idle before/after GB/s (combined) | 1-rep control s / raw GB | 2000-rep target s / raw GB | Δt / raw bytes over 1999 reps | net bytes | net GB/s | nominal bytes | net vs nominal | `peak_ops` proxy GB/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| pure read (`sum_rows`) | 2.09 / 2.13 (2.115) | 0.952 / 5.395 | 6.216 / 550.151 | 5.264 s / 544.755 GB | 533.62 GB | **101.37** | 536.60 GB | −0.56 % | 103.64–103.84 (2585–2590 µs) |
| pure write (`fill`) | 0.77 / 0.78 (0.776) | 0.712 / 2.454 | 6.474 / 542.899 | 5.762 s / 540.446 GB | 535.97 GB | **93.02** | 536.60 GB | −0.12 % | 92.28–92.34 (2907–2909 µs) |

Summary of same-session roofs:

- **pure read: 101.37 GB/s net** (raw 103.49; proxy 103.64–103.84; raw rate
  matches proxy within ~0.2 %, and the −0.56 % net-vs-nominal reflects the
  idle baseline being higher than actual background during the 5.3 s window;
  read ceiling is ~101–102 GB/s net).
- **pure write: 93.02 GB/s net** (raw 93.79; proxy 92.28–92.34; nominal error
  −0.12 %).
- **mixed 2:1: 93.71 GB/s net** (raw 96.72; proxy 94.38–94.61; nominal error
  ≤0.90 %).

So read-only is ~8 % faster than mixed/pure-write; pure write and 2:1 mixed
sit at ~93 GB/s. The dated 102.3 GB/s proxy is superseded for this session.
The prior 2026-12-13 calibration found 88.8 GB/s counter-vs-89.6 proxy.
(Caveats: `peak_ops` clocks read `?` on this host because it hard-codes a
card0 sysfs path; only the active `gpu-first` profile was verified. The
`sum_rows`/`fill` pure streams are ggml kernels, not hand-tuned microbenchmarks;
their op proxy and PMU counts agree within ~2 %, so they establish the achieved
practical roof.)

**Actual read:write mix is not 2:1.** From the clean timed tables below:

| workload | raw read : write ratio | read share of traffic (raw / net) |
|---|---:|---:|
| Qwen4 prefill d0 | 2.27 : 1 | 69.5 % / 70.1 % |
| Qwen4 prefill 16K | 3.19 : 1 | 76.2 % / 76.9 % |
| Gemma4-26B prefill d0 | 3.65 : 1 | 78.5 % / 78.7 % |
| Gemma4-26B prefill 16K | 4.03 : 1 | 80.1 % / 80.9 % |
| Muse prefill d0 | 10.9 : 1 | 91.6 % / 97.3 % |
| Muse prefill 16K | 9.7 : 1 | 90.7 % / 95.7 % |
| Qwen4 decode d0 / 16K | 21.1 : 1 / 15.5 : 1 | 95.5 % / 93.9 % raw; 98.9 % / 95.9 % net |
| Gemma4-26B decode d0 / 16K | 50.3 : 1 / 49.6 : 1 | 98.0 % raw; 99.4 % / 99.3 % net |
| Muse decode d0 / 16K | 83.3 : 1 / 83.7 : 1 | 98.8 % raw; ~100 % net (write ≈ −0.2–0.1 GB/s) |

Prefill is a mixed read/write stream (2.3–11:1 raw; only Qwen d0 is near
2:1); decode is effectively a pure-read stream (≥15:1 raw, writes ≈ idle
background). The pure-read ceiling is therefore the right decode roof, and
the 2:1 mixed roof applies loosely only to the most write-heavy prefill row.

## Results — timed phase (`timed_marker_bounded`)

The read and write runs are separate passes with small duration differences;
GB/s and B/token are from each pass's clean timed rep. Raw counts are direct
PMU data; `net` subtracts the measured idle baseline (see caveats).

### Prefill `pp2048` (clean timed rep, 2048 tokens)

| model | depth | t/s (read / write) | read GB/s raw / net | write GB/s raw / net | total GB/s raw / net | read+write B/token raw / net |
|---|---:|---:|---:|---:|---:|---:|
| Qwen4 | 0 | 393.41 / 396.00 | 28.2 / 23.4 | 12.4 / 10.0 | **40.6 / 33.4** | 0.104 / 0.085 GB |
| Qwen4 | 16K | 300.69 / 301.56 | 32.9 / 29.7 | 10.3 / 8.9 | **43.3 / 38.6** | 0.145 / 0.129 GB |
| Gemma4-26B | 0 | 444.99 / 457.87 | 36.5 / 34.4 | 10.0 / 9.3 | **46.5 / 43.7** | 0.104 / 0.098 GB |
| Gemma4-26B | 16K | 258.11 / 255.93 | 24.2 / 22.1 | 6.0 / 5.2 | **30.2 / 27.4** | 0.118 / 0.107 GB |
| Muse | 0 | 101.62 / 103.27 | 43.5 / 40.1 | 4.0 / 1.1 | **47.5 / 41.3** | 0.467 / 0.406 GB |
| Muse | 16K | 90.38 / 90.99 | 39.8 / 37.7 | 4.1 / 1.7 | **43.9 / 39.5** | 0.485 / 0.437 GB |

### Decode `tg128` (clean timed rep, 128 tokens)

| model | depth | t/s (read / write) | read GB/s raw / net | write GB/s raw / net | total GB/s raw / net | read B/token raw / net |
|---|---:|---:|---:|---:|---:|---:|
| Qwen4 | 0 | 23.33 / 23.17 | 65.4 / 61.4 | 3.1 / 0.7 | **68.5 / 62.1** | 2.864 / 2.690 GB |
| Qwen4 | 16K | 22.25 / 22.58 | 65.1 / 62.4 | 4.2 / 2.7 | **69.3 / 65.2** | 2.965 / 2.842 GB |
| Gemma4-26B | 0 | 30.51 / 30.34 | 70.4 / 68.0 | 1.4 / 0.4 | **71.8 / 68.5** | 2.321 / 2.242 GB |
| Gemma4-26B | 16K | 26.12 / 26.06 | 69.5 / 67.5 | 1.4 / 0.5 | **71.0 / 68.0** | 2.700 / 2.622 GB |
| Muse | 0 | 5.35 / 5.36 | 83.3 / 81.0 | 1.0 / 0.1 | **84.3 / 81.1** | 15.636 / 15.210 GB |
| Muse | 16K | 5.29 / 5.25 | 83.7 / 81.0 | 1.0 / -0.2 | **84.6 / 80.8** | 15.841 / 15.334 GB |

### Active-weight check (decode d0)

GGUF active bytes/token were summed from the tensor info/offsets (Qwen main
expert groups weighted by `8/256` and excluding MTP block40,
`per_layer_token_embd` and token-row lookups; Gemma experts `8/128` excluding
the shared/attention/tied-output terms; Muse layer weights plus untied output
head, matching `MUSE-PROFILE-2026-12-19.md` 14.9167 GB):

| model | GGUF active weight bytes/token | PMU net read d0 | delta vs active | PMU raw read d0 | net read 16K | 16K − d0 net delta |
|---|---:|---:|---:|---:|---:|---:|
| Qwen4 | 2.659 GB | 2.690 GB | **+1.2 %** | 2.864 GB (+7.7 %) | 2.842 GB | +0.152 GB |
| Gemma4-26B | 2.190 GB | 2.242 GB | **+2.4 %** | 2.321 GB (+6.0 %) | 2.622 GB | +0.380 GB |
| Muse | 14.917 GB | 15.210 GB | **+2.0 %** | 15.636 GB (+4.8 %) | 15.334 GB | +0.124 GB |

The net d0 values match the weight-only theoretical traffic within 1.2–2.4 %
(residual includes KV/GDN state reads+writes and activations; e.g. Qwen net
write 0.030 GB/token is of the same order as its +0.031 GB read residual).
The 16K delta is the KV/attention working-set scale: Qwen +0.152 GB/token is
~6 % of its 16K read bytes (sparse/indexed attention + q8 KV), Gemma +0.380
GB/token ~15 % (q8 KV cache one-pass at 16K is ~0.27–0.29 GB/token, so ~0.09
GB/token remains for extra attention/activation traffic), Muse +0.124 GB/token
~1 % of its dense 15 GB/token stream.

## Phase context — why whole-process counters are not workload bytes

Whole-process PMU counts include model/context setup, warmup, depth fill and
process teardown. Measured clean-timed vs whole-process read traffic:

| model | shape | whole process read GB | clean timed read GB | ratio | load+init (s / GB) | warmup GB | depth fill GB |
|---|---|---:|---:|---:|---:|---:|---:|
| Qwen4 | pp2048@d0 | 695.1 | 147.6 | 4.7× | 23.2 s / 217.0 | 156.7 | — |
| Qwen4 | pp2048@16K | 2299.6 | 226.0 | 10.2× | 17.2 s / 179.1 | 157.6 | 1483.5 |
| Qwen4 | tg128@d0 | 951.7 | 366.6 | 2.6× | 19.5 s / 190.6 | 8.4 | — |
| Qwen4 | tg128@16K | 2465.3 | 379.5 | 6.5× | 20.4 s / 193.3 | 9.2 | 1476.6 |
| Gemma4-26B | pp2048@d0 | 655.4 | 168.6 | 3.9× | 10.3 s / 117.4 | 176.3 | — |
| Gemma4-26B | pp2048@16K | 2102.0 | 192.3 | 10.9× | 8.7 s / 77.7 | 177.9 | 1439.4 |
| Gemma4-26B | tg128@d0 | 704.3 | 297.1 | 2.4× | 10.1 s / 81.9 | 7.3 | — |
| Gemma4-26B | tg128@16K | 2235.1 | 345.6 | 6.5× | 10.8 s / 78.6 | 6.8 | 1439.5 |
| Muse | pp2048@d0 | 2820.9 | 876.3 | 3.2× | 14.5 s / 149.5 | 893.6 | — |
| Muse | pp2048@16K | 9963.5 | 902.1 | 11.0× | 13.8 s / 101.0 | 889.6 | 7142.6 |
| Muse | tg128@d0 | 4146.0 | 2001.4 | 2.1× | 14.6 s / 106.2 | 18.4 | — |
| Muse | tg128@16K | 11297.2 | 2027.6 | 5.6× | 15.2 s / 115.5 | 19.1 | 7086.3 |

Write phases show the same: load+init write 51–156 GB on Qwen/Gemma/Muse,
16K depth fill 370–659 GB write. Any whole-process DRAM count on a depth row
is dominated by warmup/depth-fill traffic (10–11× the timed prefill traffic),
which is why the phase watcher and `timed_marker_bounded` are required.

## Roofline conclusions

1. **Prefill is not DRAM-bandwidth-bound on this box.** Clean timed total
   DRAM bandwidth is **30.2–47.5 GB/s raw / 27.4–43.7 GB/s net**. Directional
   components stay far below the pure-direction ceilings (101.4 GB/s net read,
   93.0 GB/s net write): read is 23.4–40.1 GB/s net (23–40 % of the pure-read
   roof), write is 1.1–10.0 GB/s net (1–11 % of the pure-write roof), and total
   is at most 43 % of the pure-read / 47 % of the pure-write ceiling. Depth
   scaling does not raise bandwidth: Qwen 40.6→43.3 GB/s raw while t/s falls
   393→301; Gemma 46.5→30.2 GB/s raw while 445→258; Muse 47.5→43.9 GB/s raw
   while 102→90. Prefill remains limited by instructions/launches/attention
   compute (the same conclusion as the earlier 38.4 GB/s whole-process 16K
   Qwen proxy, now measured per timed phase). Qwen/Gemma prefill writes are
   20–31 % of total DRAM traffic (Muse 8–9 %; 4–12.4 GB/s raw, 1–10 net) and
   are part of the total; they are not separately attributable without a
   per-op trace.
2. **Decode weight stream matches the GGUF active bytes within ~2 %.** Net
   read bytes/token at d0 are 2.690 GB Qwen, 2.242 GB Gemma, 15.210 GB Muse vs
   2.659 / 2.190 / 14.917 GB active weights. Decode is effectively a pure-read
   stream (≥15:1 raw, writes near idle). Against the **pure-read ceiling**
   (101.4 GB/s net / 103.5 raw), Muse achieves **83.3–83.7 GB/s raw read /
   81.0 net = ~80 %** (raw 80.5–80.9 %, net 79.9 %); its ~20 % gap to the roof
   is matvec/cache efficiency, not a missing weight stream. (The earlier
   mixed-roof comparison overstated it at 86–90 % because `dram_add` is 2:1.)
3. **Qwen/Gemma decode wall-average bandwidth is lower (Qwen net 61.4–62.4
   GB/s read / 62–65 total; Gemma 67.5–68.0 GB/s read / 68 total) for
   different reasons.** Against the pure-read roof they sit at **Qwen ~60–61 %
   net (~62–63 % raw), Gemma ~66–67 % net (~67–68 % raw)**. Qwen's ~7.6
   ms/token host gap (`HOST-STAGE-PROFILE-2026-12-20`) is ~15 % of wall during
   which the weight stream is not moving; removing host gap raises effective
   DRAM GB/s at the same byte count. Gemma stays at ~68 GB/s across d0/16K
   with only ~0.4–0.5 GB/s net writes, so its wall-average decode has
   ~33–34 % headroom against the pure-read roof but is limited by
   instruction/launch or host overhead rather than by DRAM saturation.
4. **Decode writes are negligible/net near background.** Raw write 1.0–4.2
   GB/s is close to the 0.7–2.9 GB/s idle baseline; net write is 0.4–2.7 GB/s
   (Muse d16K net −0.2 due idle variance). Decode is a read-weight stream and
   is nowhere near the 93 GB/s pure-write ceiling.
5. **Byte-removal ceilings at 16K decode:** the extra read bytes from d0 to
   16K are only +0.152 GB/token Qwen (5.7 % of 2.842), +0.380 GB/token Gemma
   (14.5 % of 2.622), +0.124 GB/token Muse (0.8 % of 15.334). A sparse-KV or
   KV-quant change can only remove a fraction of that delta; it cannot beat
   weight traffic on Qwen/Muse and is bounded to low-double digits on Gemma
   even if every KV byte disappeared. This matches the decode trace shares
   (Qwen attention ~7 % at 16K; Muse 7.3 % at 64K; prefill attention growth is
   compute/LDS, not DRAM: Muse d16K total bandwidth does not rise).
6. **Prefill bytes/token** (clean timed): Qwen 104→145 MB/token raw
   (0→16K), Gemma 104→118, Muse 467→485. Write share is material (Qwen 10.0
   GB/s d0, Gemma 9.3, Muse 1.1 net); if optimization targets allocation/TLB
   or workspace traffic, instrument writes per phase/per op next rather than
   assuming read-only DRAM.

## Caveats

- `amd_df` uncore counters are platform-wide: they count all DRAM traffic
  (GPU, CPU, page cache, desktop background) in the timing window. They do not
  split GPU from host or give per-kernel attribution. Idle baselines on this
  desktop varied 2.0–4.8 GB/s read and 0.7–2.9 GB/s write across the 24 runs;
  `net` subtracts the average of the 2 s pre/post idle samples, so `net` has
  roughly ±1 GB/s uncertainty (~1–4 % decode, 2–3 % prefill). Raw values are
  direct PMU counts; the active-weight agreement is closest on `net`.
- Read and write are separate invocations (4 DF counters), so read/write phase
  durations and t/s differ slightly; tables show both. `timed_marker_bounded`
  is the first timed rep of `-r 2`; depth-state restore between reps is
  attributed to the preceding timed interval and is negligible relative to
  phase totals, but `-r 1` or reading depth phases separately is the clean
  recipe for a pure depth-only account. Marker boundaries are polled every
  5 ms; phase totals for multi-second phases are accurate well under 1 %.
- Load/init counts 78–217 GB read and 51–156 GB write in 9–23 s — much more
  than one model file. It includes model/context/runtime setup plus platform
  page-cache/GTT/disk activity and is not decomposed; do not interpret it as
  model-weight reads without a separate trace.
- Results are one baseline build, one session, `-r 2`, q8_0/q8_0 KV,
  `MMVQ_FQ=2` + `LLAMA_IDX_K_RAW=1`; no 64K/128K/384K shapes and no Vulkan arm.
  Counters are diagnostic evidence, not a speed gate and not a substitute for
  paired e2e/quality gates.
- The practical ceilings are same-session `peak_ops` streams: pure read
  **101.4 GB/s net** (`ggml_sum_rows` over 256 MiB; raw 103.5, proxy
  103.6–103.8), pure write **93.0 GB/s net** (`ggml_fill_inplace`; raw 93.8,
  proxy 92.3), mixed 2:1 **93.7 GB/s net** (raw 96.7, proxy 94.4–94.6); none
  is a hand-tuned kernel, so they are achieved roofs, not theoretical caps.
  `peak_ops` printed `?` clocks (hard-coded card0 sysfs path), so clock state
  is only the active `gpu-first` profile, not a numeric sclk. Idle background
  noise gives ~±1–2 % on net directional rates; the pure-read net-vs-nominal
  −0.56 % shows the idle over-subtraction in that window.
- Actual workload mix is not 2:1: prefill is 2.3–11:1 read:write raw and
  decode is ≥15:1 (effectively pure read); use the pure-read roof for decode
  and directional ceilings for prefill, not the 2:1 mixed number alone.

## Next actions suggested by the data

- Keep `--dram read|write` as the byte-account instrument for paired
  byte-removal patches (same command family, artifact per arm; compare
  `timed_marker_bounded` raw/net bytes/token alongside e2e and KLD).
- Use **pure-read 101.4 GB/s net / pure-write 93.0 GB/s net / mixed-2:1
  93.7 GB/s net** (same-session `dram_add`/`dram_read`/`dram_write` PMU
  calibrations) for this session's roof claims; re-run the directional ceiling
  calibration whenever the session/clock/thermal state changes instead of
  reusing a dated proxy. Prefill should be judged against the directional
  ceilings (or a ratio-aware bound), decode against pure read.
- Decode targets remain launch/host-gap and weight-stream efficiency; at 16K
  Qwen/Gemma KV byte removal is bounded to the deltas above, Muse's 15 GB/token
  stream is the starkest bandwidth-bound target where every weight-byte or
  cache-hint change should show up immediately in PMU read GB/s.
- Prefill targets remain instruction/launch/attention; do not rank a prefill
  change by DRAM headroom. Optional follow-up: add a per-op/phase GPU-only
  counter path (rootless `VK_KHR_performance_query`) or pair
  `--dram` with `run.py p` anchors if per-kernel bytes are ever required.

Raw evidence: `$BENCH_ROOT/results/runs/pmu-{qwen,gemma,muse}-{pp,tg}-{d0,d16k}-
{read,write}/` (`summary.tsv`, `abs-<shape>-1.log`,
`dram-abs-<shape>-1-<group>.json`), e.g.
`/var/home/fine/llama-swap/bench/direct/results/runs/pmu-qwen-pp-d0-read/
dram-abs-pp2048@d0-1-read.json`.
