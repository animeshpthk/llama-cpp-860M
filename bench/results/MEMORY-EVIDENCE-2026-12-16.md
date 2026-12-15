# MEMORY-EVIDENCE 2026-12-16 — 128K breakdown, pool retention, mmproj compute release (Patch A)

Plan: `bench/results/MEMORY-PLAN-2026-12-16.md`. Patch A implementation:
`MEMORY-IMPLEMENT-A-2026-12-16.md`, branch `iter19-mem-mmproj-release` at
`c78c33b48` on `fca76e14b` (base `89504443d`); review:
`MEMORY-VERDICT-A-2026-12-16.md` (accept for matrix).
All runs `gpu-first`/`performance`, `MemoryMax=27G`, ROCm0, `BENCH_ALLOW_BUSY`
unset, no build/CPU-heavy job in measurement windows.

## 1. 128K component breakdown (D1, `--lv 4`, q8_0 KV, ctx131072, ub512)

Command: `run.py server mem128-load-base "$BIN/llama-server" --np 1 --ctx
131072 --pp 2048 --tg 16 --reps 1 --gtt-trace --hold-s 10 --lv 4`
(and `mem128-load-pool` with `GGML_CUDA_POOL_DEBUG=1`). Raw tags
`mem128-load-{base,pool}`; logs `server-*20261216-0442/0443.log`; GTT JSONs.

| component at 128K (MiB) | value | notes |
|---|---:|---|
| GTT baseline (desktop) | 115.7 | sysfs ground truth |
| ROCm0 model buffer | 18,655.56 | log `load_tensors` |
| CPU_Mapped model buffers | 333.44 + 20,752.42 | host mmap/file-backed engram, **not GTT/RSS** |
| QSA KV cache (q8_0) | 1,360.00 | 131,072 cells × 10 layers: K 680 + V 680 |
| indexer KV cache (K q8_0) | 340.00 | 131,072 cells × 10 layers K only |
| recurrent RS buffer | 63.09 | R 2.81 + S 60.00 + P 0.28 |
| rotation buffers | 2.66 + 2.50 | init_rotation |
| ROCm0 compute buffer | 571.20 | `sched_reserve`; ROCm_Host compute 54.00 + output 0.95 host-side |
| **accounted ROCm GTT** | **21,110.71** | baseline + model + KV + RS + rotation + compute |
| **observed GTT peak** | **21,387.9** | `mem128-load-base` summary |
| unaccounted | 277.2 | HIP runtime/code/driver + allocator/page-table + transient (post-load plateau 18,927.9 = baseline+model+156.6) |

During the 2048-token request GTT peak stayed 21,387.9 MiB (no request-time
above-load spike at this shape); post-hold tail reported 21,387.9 (one earlier
run showed 21,349.9 in the 3s tail window; sampler boundary only). `--lv 4` is
required: server default verbosity 3 omits the `load_tensors`/`kv_cache`/
`sched_reserve` INFO lines (first D1 attempt had 0 matches).

**HIP pool retention (`GGML_CUDA_POOL_DEBUG=1` vs default), D1 128K:**
peak 21,356.9 vs 21,387.9 (−31.0 MiB), hold tail 21,346.9 vs 21,387.9
(−41.0 MiB). Small relative to sampler/allocator residue, below the 100 MB
rule-11 threshold; no text-path pool-retention patch is justified by D1.

**Combined 128K + mmproj arithmetic:** adding mmproj weights 860.98 MiB + mmproj
compute 248.10 MiB to the 128K peak 21,387.9 = 22,497.0 MiB of the 22,888.2 MiB
sysfs GTT total, leaving 391.2 MiB before any image-encode transient (D3 encode
peak was 399.1 MiB above its post-encode plateau). A 128K + mmproj ub512 load
was not attempted (at/over ceiling); QwenVision uses ub256 and different memory
tuning.

## 2. mmproj peak/plateau and pool contrast (D3, ctx8192, f16 KV, ub512)

Commands `run.py`/`mmproj.py` tags `mem-mm-base`, `mem-mm-pool` (default vs
`GGML_CUDA_POOL_DEBUG=1`), `--reps 1 --warmup-images 1 --gtt-trace`, img1024.

- Main model 18,655.56; main KV f16 200 (160+40; mmproj.py passes no `-ctk/-ctv`);
  RS 63.09; main compute 509.95; mmproj weights **860.98** (`load_hparams`);
  mmproj ROCm compute **248.10** + CPU 24.93; GTT peak **21,443.8** both arms.
- Post-encode GTT plateau: default **21,044.7**; pool-debug **20,927.5**
  (−117.2 MiB). Pool debug is not a perf option: encode 1888→2181 ms
  (+15.5 %), total 11,721.7→16,534.2 ms (+41.1 %; decode/prompt eval suffer
  from exact alloc/free each op). This indicates ~117 MiB of vision scratch is
  cached by the legacy pool, but releasing it via pool-debug costs too much.
- A/A null timing control (`memA-ctl-r1-a/b`, `r2-a/b`, both gate off,
  2 order-reversed rounds, reps 3): total_ms round deltas +1.24 %, −0.66 %;
  encode −0.70 %, −1.61 %; per-rep total_ms spread up to ~5 %. This is the
  timing noise floor for the hot matrix below.

## 3. Patch A — mmproj compute-buffer release (`MTMD_RELEASE_COMPUTE=1`)

Implementation: `ggml_gallocr_free_buffers` +
`ggml_backend_sched_free_compute_buffers` + `mtmd_backends::release_compute()`
after success of the three public encode wrappers (`mtmd_encode`,
`mtmd_encode_chunk`, `mtmd_batch_encode`), default off. Reviewer accept;
findings (add `--no-mmproj-offload` arm, read GTT plateau samples, KLD `--dev`,
capacity-exception owner confirmation) incorporated below.

### Correctness / equality

- img1024 (`--n 64 --temp 0 --seed 42`, single image batch=1):
  `MTMD_DEBUG_EMBEDDINGS` dumps off/on both 8,388,616 B, sha256
  `eb42c835e9f393f5db35da2e755bf0127c03ca97618d2a70e80090424bb434d1`,
  `cmp` rc 0. Greedy response text `diff` rc 0.
- Other fixed images greedy `diff` rc 0 off/on: `img1024x256.png`,
  `img512.png`, `test-1.jpeg` (tags `memA-eq-*`).
- `--no-mmproj-offload` (CPU backend, single-buffer path): response diff rc 0;
  logs show `mtmd_backends: using CPU backend` / CPU compute buffer 248.10 MiB.
- Text KLD control `run.py k memA-kld ... --dev ROCm0 --env-base
  MTMD_RELEASE_COMPUTE=0 --env-test MTMD_RELEASE_COMPUTE=1`: mean −0.000009,
  max 0.000001, top-p 100.000 % (text-only null: perplexity never constructs
  mtmd_backends; vision gate is embeddings sha + greedy equality above).

### GTT plateau drop (capacity)

Hot 2-image runs (`--warmup-images 1`, n8 ctx8192 ub512), GTT plateau from the
0.1 s trace in all clean-baseline rounds r1–r5:

| round | gate | GTT tail median (MiB) | delta on−off |
|---|---|---:|---:|
| r1 | off / on | 21,044.7 / 20,794.7 | −250.0 |
| r2 | off / on | 21,044.7 / 20,794.7 | −250.0 |
| r3 | off / on | 21,044.7 / 20,794.7 | −250.0 |
| r4 | off / on | 21,044.7 / 20,794.7 | −250.0 |
| r5 | off / on | 21,044.7 / 20,794.7 | −250.0 |
| A/A null | off / off | 21,037.1 / 21,037.1 | 0.0 (baseline 108.1) |

r6/r7 were run after rapid back-to-back processes and showed anomalous GTT
baselines (259.8/384.3 MiB vs 115.7) from driver teardown lag; their timing is
included in the 7-round stats but their GTT plateaus are not used. The 250.0 MiB
drop matches the 248.10 MiB mtmd compute buffer (+alignment) and returns far
more than the 100 MB rule-11 threshold. Peak GTT is unchanged (21,443.8 MiB)
because D3 peak occurs before release; the idle/post-encode plateau drops.

### Hot/cold timing

Hot (`--warmup-images 1`, n8, reps 3 per command, 7 order-reversed rounds
r1–r7, gate off→on / on→off / off→on / on→off / off→on / on→off / off→on):

| round | encode off | encode on | on−off | total off | total on | on−off |
|---|---:|---:|---:|---:|---:|---:|
| r1 | 1877.00 | 1889.33 | +0.66 % | 11701.68 | 11940.39 | +2.04 % |
| r2 | 1888.33 | 1894.33 | +0.32 % | 11907.54 | 11906.60 | −0.01 % |
| r3 | 1887.00 | 1901.00 | +0.74 % | 11814.66 | 12095.28 | +2.38 % |
| r4 | 1887.00 | 1869.67 | −0.92 % | 11719.19 | 11969.46 | +2.14 % |
| r5 | 1885.00 | 1875.67 | −0.49 % | 12120.11 | 11996.09 | −1.02 % |
| r6 | 1928.00 | 1994.33 | +3.44 % | 11836.48 | 12233.44 | +3.35 % |
| r7 | 1916.67 | 1895.67 | −1.10 % | 11938.88 | 12108.24 | +1.42 % |
| **mean / median** | | | **+0.38 % / +0.32 %** | | | **+1.47 % / +2.04 %** |

- Hot encode: mean +0.38 %, median +0.32 %, sd 1.54 %; sign mixed (3 of 7
  negative); no systematic regression beyond noise.
- Hot total_ms: mean +1.47 %, median +2.04 %, sd 1.50 %, sign mixed (2 of 7
  negative); prompt_eval drift accounts for most (+1.15 % mean, median +1.25 %)
  and the null A/A control showed ±1.24 % round-mean / up to ~5 % per-rep
  noise. Strict plan wording (`median ≤1 % slower in both order directions,
  fail >2 %`) lands right at the 2 % boundary (2.04 % median) — not a clean
  pass, even though mechanism/encode show no release cost.
- Cold first-image (gate off→on, reps 3): encode 2562.0→2413.7 ms (−5.8 %),
  total 7360.6→7060.5 ms (−4.1 %), ramp-limited and faster (not a regression).
- Release itself is negligible in log timestamps (encode-done → image-decode
  gap ~0.04 ms); measured encode includes the next-encode re-reserve.

## 4. Outcome and disposition

- **Diagnostics:** D1 128K decomposition and HIP pool retention done; D3
  mmproj peak/plateau done. All components are recorded above with sysfs GTT
  ground truth. D2 full 128K prompt fill is still scheduled (start of a later
  block; ~8–10 min) to test whether the full F16 mask/scratch is live at 128K;
  it was not started near a block end.
- **Patch A:** bit-exact/equality pass, ≥100 MB idle GTT return proven
  (−250.0 MiB), hot encode flat; total_ms borderline at the pre-registered 2 %
  line with a noisy prompt-eval component. Since the patch adds re-reserve
  work (not literally "strictly removes work") and review required owner
  confirmation of the pre-registered capacity-exception reading, **keep Patch A
  experimental, default off** on branch `iter19-mem-mmproj-release`
  (`c78c33b48`); do not add to `patches/series`/manifest/STACK/upstream until
  the owner accepts the capacity exception. `llama-fork-dual` stays on that
  branch for this block (gate unset/0 = off path identical; build/bin at
  `c78c33b48`).
- **Patch B/C (HIP kv_rows / fuse mask→indices):** not implemented in this
  block; plan recommends adopting open PR #33992 as an arm (row-list mask
  18+4.5 MiB vs 128 MiB at 128K, ~105.5 MiB mask + 4 MiB scratch saving at
  128K, below 100 MB at 64K, not bit-exact → strict KLD gate may reject); fuse
  mask→indices is fallback only. D2 measurement should precede B/C work.

Raw runs: `$BENCH_ROOT/results/runs/mem128-load-{base,pool}`,
`mem-mm-{base,pool}`, `memA-{r1..r7}-{off,on}` (r6/r7 GTT caveat),
`memA-cold-{off,on}`, `memA-eq-*`, `memA-cpu-{off,on}`, `memA-kld`,
`memA-ctl-r{1,2}-{a,b}`.
