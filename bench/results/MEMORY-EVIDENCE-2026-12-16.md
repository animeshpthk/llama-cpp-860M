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
  mmproj peak/plateau done; **D2 full 128K prompt fill done.**
  - `mem128-fill` (`--pp 125500` -> actual 103,492 tokens; runner SERVER_CPT
    4.5 under-estimates SHARED_TEXT ~5.46 chars/token): `prompt eval` 362,148 ms
    /103,492 tok = **285.77 t/s**, eval 8 tok 431 ms, total 362.6 s; GTT
    baseline 108.1, steady plateau **21,431.3**, peak **21,433.4**, tail
    21,423.4 MiB. GTT time series is flat at 21,431.3 MiB across the whole
    100K fill.
  - `mem128-fill-full` (`--pp 156000` -> actual **128,642 tokens** in 131,072
    ctx): `prompt eval` 465,075 ms /128,642 tok = **276.60 t/s**, eval 8 tok
    461 ms, total 465.5 s; GTT baseline 108.1, peak **21,433.4**, tail
    20,818.4 MiB (post-run context-checkpoint/state frees after hold); same
    buffers (model 18655.56, QSA KV 1360 + indexer KV 340, RS 63.09, compute
    571.20); no ROCm error/OOM. End-of-run memory breakdown:
    `ROCm0 22888 = 1563 + (20995 = 18655 model + 1768 context + 571 compute)
    + 330`.
  - **Finding:** peak GTT is identical at 103K and 128.6K prompt tokens and only
    **+45.5 MiB** above the D1 load/2K-request peak (21,387.9 -> 21,433.4),
    with the compute buffer still 571.20 MiB. The full F16 QSA mask does not
    create a multi-hundred-MiB resident GTT spike beyond the reserved compute
    buffer at these shapes (it lives inside/reuses the compute buffer); any
    saving from Patch B/C would therefore show as a smaller compute buffer
    reserve or reduced work, not as a separate live allocation. Patch C's
    premise needs re-checking against that compute-buffer accounting before
    implementation; Patch B's #33992 speed/row-list claim remains the next arm.
  - Note `run.py server` SERVER_CPT=4.5 under-estimates the SHARED_TEXT token
    rate (~5.46 chars/token); size future server prompts accordingly.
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
- **Patch B (#33992 HIP kv_rows arm) — tested, numeric reject.** Adopted PR
  `4fa283ed4` on `iter19-mem-pr33992-kvrows` (`e0092a6de` cherry-pick +
  `8f9fcda8e` local default-off `GGML_HIP_KV_ROWS=1` gate; reviewer accept
  `MEMORY-VERDICT-B-2026-12-16.md`). `FLASH_ATTN_EXT` op tests 4546/4546 gate 0
  and 4692/4692 gate 1 (146 previously unsupported kv_rows cases OK);
  `ggml_internal_top_k_rows` 57/57 both. Same-binary KLD at the exercising QSA
  shape (`-c 4096 --chunks 1 --ub 512` q8_0, base `GGML_HIP_KV_ROWS=0` ->
  test `=1`): **mean KLD 0.015634 ± 0.000763, median 0.007511, 99.9 % 0.496727,
  max 0.635719, top-p 93.405 ± 0.549 %**; PPL(Q) 8.059838 vs base 8.086957.
  Decode-shaped PPL `--ctx 12288 --ub 1`: off **4.7690 ± 0.14651** vs on
  **4.7654 ± 0.14644** (not identical). Far above the same-binary control
  floor (mean ~0, max ~4.3e-5, top-p 100 %) -> **numeric reject** under the
  pre-registered plan; no Tier 2 speed runs started. Gate-off logs show the
  existing `Flash Attention over K/V rows not supported, set to disabled`
  warning; gate-on logs have no mismatch/disabled warning and numerics moved
  strongly (the `resolve_fused_ops: Flash Attention over K/V rows enabled`
  INFO line is not emitted in default-verbosity `llama-perplexity` logs — only
  WARN lines from the probe are captured). Branch deleted, worktree restored to
  `iter19-mem-mmproj-release` (`c78c33b48`); not added to
  series/manifest/STACK/suite/BENCHMARKS.
- **Patch C (fuse mask→indices):** not implemented; D2 showed no separate
  128 MiB mask GTT spike beyond the reserved compute buffer, so its relaxation
  premise is not established; closed with the memory plan pending owner input.

Raw runs: `$BENCH_ROOT/results/runs/mem128-load-{base,pool}`,
`mem-mm-{base,pool}`, `memA-{r1..r7}-{off,on}` (r6/r7 GTT caveat),
`memA-cold-{off,on}`, `memA-eq-*`, `memA-cpu-{off,on}`, `memA-kld`,
`memA-ctl-r{1,2}-{a,b}`, `memB-{fa,rows}-test-hiprows{0,1}`, `memB-kld4k`,
`memB-ppl-{off,on}`.
