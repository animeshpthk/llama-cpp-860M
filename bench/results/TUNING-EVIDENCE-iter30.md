# TUNING-EVIDENCE — iter30 (raw tester evidence)

Raw tester evidence only; interpretation and verdict are in
`bench/results/MUSE-DFLASH-PIPELINE-2026-12-20.md`. Timestamps are
+05:30. All GPU runs used `bench/run.py` through the `tester` subagent alone,
`gpu-first` (`tuned-adm active`, `platform_profile=performance`), 27G
`MemoryMax`, no builds/CPU-heavy jobs, `BENCH_ALLOW_BUSY` never set, and raw
runs under `/var/home/fine/llama-swap/bench/direct/results/runs/iter30-*`.

## Binaries and source

- Baseline: `/var/home/fine/gitclones/igpu-build` HEAD `d830ee1d3`, binaries
  `/var/home/fine/gitclones/llama-cpp-860M/build-igpu/bin` (`llama-server`
  `3e67cae6...`, `libllama-server-impl.so` `14e6e6db...`, `libggml-hip.so`
  `1db9ef3d...`, `llama-perplexity` `bc31b673...`).
- Probe worktree `/var/home/fine/llama-swap/bench/direct/src/llama-iter30`
  branch `iter30-dflash-profile` at `d830ee1d3` (uncommitted probe; diff
  `/tmp/opencode/iter30.diff`, 571 insertions/2 deletions across
  `common/speculative.cpp`, `common/speculative.h`,
  `tools/server/server-context.cpp`). Final candidate copied to
  `/tmp/opencode/iter30-dist/bin`: `llama-server`
  `3baf8b80ececd46e2ba2accf81ee141225c8210d9bb8fb76a2d9e731e2ee48b3`,
  `libllama-server-impl.so`
  `19d8797c851b65f4481a316e6b39ee5a946b85f35e4881a364599e0359207276`,
  `libggml-hip.so.1.3.0`
  `ff78ab66d43702923c28324dfd98fe3f3c7b7653a8e9b962d47f2356429832c9`.
- Static off-path proof: `/tmp/opencode/iter30-objcmp.txt`,
  `/tmp/opencode/iter30-remap/results.tsv` (174/174 common objects; 164/164
  metadata/symbols; 82 raw + 82 prefix-map-controlled device `.text` =
  164/164; 174/174 outer `.text`; `non_path_disasm_diffs=0`).
- Host fixed config: `GGML_CUDA_MMVQ_FQ=2`, `LLAMA_IDX_K_RAW=1`; probe
  `LLAMA_DFLASH_PROFILE=1` unless stated off. Model paths:
  Muse `Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf`,
  mmproj `mmproj-Muse-Glimmer-1.5-30B-Q4_K_M.gguf`,
  draft `dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf`.

## Tier 0 — correctness, probe controls, shallow slot

- Gemma Q4_K_XL KLD, `run.py k` equivalent via tester (`ctx512 chunks4 ub512
  q8_0/q8_0`, gates on): baseline vs candidate probe off, baseline vs
  candidate probe on, and candidate same-binary off vs on: mean KLD
  **-0.000000**, max **0.000038**, 99.9% **0.000038**, top-p **100%**,
  PPL **2409.2726** all arms; base logits 534,790,132 B
  (`iter30-t0-gemma-kld-*`). Qwen4 full-vocab KLD OOM/aborted; recorded in
  plan amendment.
- E4B PPL safe decode control (`ctx4096 ub1 chunks1`): probe off and on both
  **45.9449 ± 3.84970** (`iter30-t0-e4b-ppl-off/on`). Stock 12K PPL OOM-killed
  host and remains unsafe/unmeasured (`iter30-t0-gemma-ppl-off`).
- Greedy Muse chat (`ctx393216`, Q4 mmproj, DFlash15 `tg32 reps3 np1`,
  `iter30-t0-greedy-*`): rc0; identical message SHA-256
  `dd7957fe50efeed23771352db92911d1026ca2559987e68cc69992b44f7bb4fa`
  (`content_sha256` empty `e3b0c442...` because content field empty),
  `predicted_n=32`, `draft_n=41`, `draft_n_accepted=28`, `cache_n=0`;
  steady reps2/3 decode baseline/off/on `8.957/8.954` vs `8.927/8.922` t/s.
  GTT peak on `22,105.3 MiB` (baseline/off anomaly `22,845.4 MiB` but rc0).
- Invalid env `LLAMA_DFLASH_PROFILE=abc` (`iter30-t0-invalid-env-v2`): rc0,
  warning once, raw `DFLASH_PROFILE req=` lines **0**, parser probe absent,
  `dflash_lines=0`.
- Trace dry run (`iter30-t0-trace-d15`): rc0, shared-FS Unix socket relay,
  CSV 5.63 MB, txt report 35 KB, no leftover process/socket.
- Shallow DFlash15 slot (`iter30-t0-slot-d15`): validation **55/55**, two
  cycles; `slot-d15.json`; cycle files 55,697,836 / 66,421,036 B; save
  16.0/17.8 ms, erase 6.4/8.4 ms, restore 21.8/25.1 ms; replay `cache_n=257`
  vs live183, total262, identical digest/counters; bad files rejected400
  healthy; GTT growth0, peak22,074 MiB.

## Tier 1 — shallow matrix

### A. Interleaved throughput arms (`iter30-s1-shallow-*`)

Shared: `run.py server`, candidate, `np1 ctx393216 tg64 reps3 prompts-file
bench/server_prompts.json --chat --ignore-eos --gtt-trace --spec-profile
--lv 4`, `LLAMA_DFLASH_PROFILE=1`, gates on. Order/values:

| arm | decode t/s ± sd | prompt t/s | GTT peak MiB |
|---|---:|---:|---:|
| `no-a` (`--spec-type none`) | 4.56 ± 0.07 | 13.40 | 19,868.9 |
| `d7-a` (`draft-dflash2 n_max7`) | 9.30 ± 0.77 | 27.32 | 22,104.9 |
| `d15-a` (`draft-dflash2 n_max15`) | 10.50 ± 1.19 | 30.86 | 22,105.3 |
| `d15-b` | 10.27 ± 1.57 | 30.15 | 22,074.1 |
| `d7-b` | 9.38 ± 0.76 | 27.56 | 22,073.7 |
| `no-b` | 4.56 ± 0.09 | 13.39 | 19,868.9 |

All logs: `n_ctx_slot=393216` ×4, no context overflow, DFlash feature
`device buffer` ×1 (draft arms), no ERROR/abort. Steady probe values
(`req>=13`) and draft substage sums are tabulated in the result doc; raw
`spec-profile-*.json`/JSONL/log/GTT are in each run dir. No-draft probe
stages unavailable (spec_stats absent, expected residual warnings).

### B. Kernel trace arms (`iter30-s1-trace-*`, tg32 `--trace`, probe on)

- `iter30-s1-trace-d15`: CSV 5,633,000 B, report 35,215 B, 15,750 events,
  kernel total 4,477.500 ms, span 20,291.418 ms, 6 `softcap_f32` marks /
  7 windows, log-reconcile ratio 1.001. Request JSONL `prompt_n=188,
  prompt_ms=3161.635, predicted_n=32, predicted_ms=1309.625`; probe raw
  stages req0: prompt phase3128.345 (target649.700 / feat2478.645), decode
  phase966.750 (target964.313 / feat2.437), draft334.822 (submit230.379,
  sync104.390), accepted28/41. Window totals w0..w6
  `401.74/357.80/2613.69/362.92/379.58/358.19/3.58 ms`; w0-w1 startup/
  warmup. GTT peak22,845.4 MiB (trace overhead).
- `iter30-s1-trace-nodraft`: CSV 19,940,186 B, report89,731 B, 47,949
  events, kernel total8,719.467 ms, span20,223.226 ms, 34 markers/windows,
  reconcile ratio1.056 warning; last 32 decode windows 1,266 kernels /
  ~180.1 ms each, prompt window2 2,395.4 ms; request JSONL `prompt_n188,
  prompt_ms2565.569, predicted_n32, predicted_ms5694.811`; GTT
  peak19,868.9 MiB. Probe absent spec_stats (expected warning).
- Artifacts per arm: `server-*.{log,jsonl}`, `spec-profile-*.json`,
  `gtt-trace-*.json`, `summary.tsv`, `server-trace-*.txt`, `*_kernel_trace.csv`,
  `*_agent_info.csv`.

### C. Shallow no-draft slot control (`iter30-s1-slot-nodraft`)

Validation **55/55**; live continuation `cache_n=183`, replay `cache_n=257`,
`prompt_n=5`, total262, identical digests/counters; files
29,361,140/34,817,744 B; save7.0/7.3 ms, erase~4.0/4.6 ms, restore
9.9/12.2 ms; missing/truncated/wrong-config restore rejected400 healthy;
GTT growth0, peak19,868.9 MiB.

## Tier 2 — d64K deep arm (`iter30-s2-deep-d15`, rc0)

- Command: `run.py server iter30-s2-deep-d15 ... --depth-prompt 65504
  --prompt-source bench/results/corpus-large.txt --chat --ignore-eos
  --gtt-trace --spec-profile --lv 3 --dev ROCm0 ... --slot-dir
  .../iter30-s2-deep-d15/slots --slot-cycle iter30deepd15`.
- 03:53:31.123 → 04:07:42.380; sclk end 2938/3000 MHz, rc0.
- Depth sizing: target65504, counted65503, band±131, actual
  `prompt_n=65503`, `cache_n=0`, chars289236; context check
  `65503+0+64=65567 <=393216`.
- JSONL measured row: `wall_s=816.4148`, `prompt_n=65503`,
  `prompt_ms=804957.45`, `prompt_per_second=81.3745`, `predicted_n=64`,
  `predicted_ms=11312.962`, `predicted_per_second=5.5688`, `cache_n=0`,
  `draft_n=321`, `draft_n_accepted=39`, message SHA-256
  `2e2f13fc45c4be4bee74d4842962da4c664086f3dd112c88bfb4c65f03cb722f`.
- Probe req0: total816281.970; prompt phase804780.713 (raw target592656.632
  / feat212124.081; one prompt sync); decode phase9555.513 (target9531.488 /
  feat24.026); draft1693.938 (build0.201, submit612.334, sync1081.288,
  walk0.115); residual251.780; rounds23, verify tokens344, draft tokens321,
  accepted39, gen64, inject tokens65848 (device features1,
  proxy bytes8,765,685,760). lv3 `draft acceptance=0.12150 (39/321, mean
  2.70)`.
- Slot replay req63: total11361.115; prompt phase528.916; decode phase
  9464.572 (target9444.158 / feat20.414); draft1175.803 (build0.182,
  submit49.213, sync1126.279, walk0.127); residual191.802; counters
  identical (`predicted_n64`, draft321/39, verify344, rounds23); replay
  prompt_n5, cache_n65498, prompt_ms657.071 (ratio0.000816 of measured full
  fill; `prompt+cache=65503`), predicted_ms10700.229, identical digest.
- Slot JSON: validation **26/26**, `slots/iter30deepd15-deep.bin` **727,942,416
  B**, save wall333.812 ms (`n_saved/n_written=65566/727942416`), erase
  wall94.655 ms (`n_erased=65566`), restore wall208.096 ms
  (`n_restored/n_read=65566/727942416`), saved3 checkpoints168.781 MiB +
  draft state40.774 MiB; diagnostics cache_n65498 vs total-1=65502
  (partial reuse finding), no full refill; missing/truncated/wrong-config
  rejected400, healthy after; GTT growth0.
- GTT: baseline77,049,856 B (73.5 MiB), peak23,955,181,568 B (22,845.4
  MiB), tail22,134,489,088 B (21,109.1 MiB), total24,000,000,000 B
  (22,888.2 MiB); headroom42.7 MiB peak /1,779.1 MiB tail; no OOM.
- Log: 91 lines; `n_ctx_slot=393216`, `DFlash target features via device
  buffer` ×1, `DFLASH_PROFILE req=` ×2, context overflow0, ERROR0, abort0;
  expected fit/bad-slot E/W lines only.
- Artifacts under `runs/iter30-s2-deep-d15/`:
  `depth-prompt-*.json`, `gtt-trace-*.json`, `server-*.{jsonl,log}`,
  `slot-iter30deepd15.json`, `spec-profile-*.json`, `summary.tsv`,
  `slots/iter30deepd15-{deep,truncated,wrong-config}.bin`.

## Post-run state

No GPU process; `tuned-adm active` gpu-first; `platform_profile`
performance; llama-swap active; `/tmp` tmpfs small; no stale `.i30-*`
sockets. Probe worktree `llama-iter30`/branch `iter30-dflash-profile` deleted
after extracting diff/results; baseline `d830ee1d3` binaries unchanged. 384K
deep fill not run (deferred/unmeasured). Scratch logs
`/tmp/opencode/iter30-tester/*`, probe diff `/tmp/opencode/iter30.diff`.
