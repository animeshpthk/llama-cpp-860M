# TUNING-EVIDENCE — iter24 (rejected: D=512 Q8_0 tile config probe)

Status: **test-only Stage-0b probe, rejected/no production patch.** No KLD, PPL
or e2e matrix was run (plan stop condition: no variant reaches the ≥1.08×
decisive-op gate).

## Probe and build

- Worktree: `$BENCH_SRC/llama-iter24-probe`, branch `iter24-probe` from
  `98ab422e0` (upstream `c000059b` + 7-patch series + CI workflow).
- Test-only diff accepted by reviewer in `bench/results/TUNING-VERDICT-iter24.md`:
  env `GGML_CUDA_FA_TILE_512_CFG=0..3` selecting compiled config variants for
  the existing Q8_0/Q8_0 D=512 ncols=32 (ncols1=8, ncols2=4) non-softcap tile;
  unique eval siblings `kv=512,nb=8` and perf cases `kv=33280,nb=512` for
  q8_0/F16. Value 0/unset/invalid is the unchanged baseline path.
- Build: canonical dual `bench/build_igpu.sh` in `steambox`, rc 0; binary
  `test-backend-ops` SHA256 `2dc59b490b2713bfbdc071975eba35ed964fdc8a3cfa9bef2f3ce453a136f97c`
  (`llama-bench` `c9cd1abb3e1ddb9456a46b831d5c8782e927273c1e9aa9684e9ec68f69c01114`,
  `llama-perplexity` `69b3ddce803fb6692c1358fe80a745da648c35b6c5d778a3db73f40138570a82`).
  Build log `/tmp/opencode/iter24-probe-build.log`.
- Host: `gpu-first`/`performance`, no busy GPU/build jobs; `bench/run.py` only;
  raw runs under `$BENCH_ROOT/results/runs/s0-*` (wrapper
  `/tmp/opencode/tester-iter24/perf.log`).

## Static probe metadata (whole-function, probe build q8_0 D=512 TU)

| cfg | config (nthreads, occ, nbatch_fa, nbatch_K) | VGPR | VGPR spills | SGPR spills | private B/thread | LDS B |
|---|---|---:|---:|---:|---:|---:|
| cfg0 | F16-fallback `(256,2,128,64)` | 167 | 0 | 0 | 0 | 59,392 |
| cfg1 | `(256,2,64,64)` | 222 | 0 | 0 | 0 | 46,080 |
| cfg2 | `(256,2,64,32)` | 256 | 448 | 0 | 1,768 | 41,984 |
| cfg3 | `(256,3,64,32)` | 256 | 448 | 0 | 1,768 | 41,984 |

cfg0 matches the baseline `RDNA35-ISA-ROOFLINE-2026-12-18.md` metadata
(167 VGPR, 0 spills, 59,392 B LDS); the softcap=true cfg0 sibling is 166 VGPR
with the same LDS. cfg1 lowers LDS but still needs 45 KiB/block (3×45=135 KiB
> 128 KiB/WGP, so no occupancy step) and raises VGPR 167→222. cfg2/cfg3 cross
the LDS-size threshold but hit 256 VGPR with 448 spills and 1.8 KiB/thread
private scratch; the cfg3 occupancy hint did not reduce register allocation or
spills.

## Targeted correctness (`run.py op --test --dev ROCm0 --case "kv=512,nb=8"`)

| tag / env | result |
|---|---|
| `s0-fa-test-cfg0` | 4/4 passed |
| `s0-fa-test-cfg1` | 4/4 passed |
| `s0-fa-test-cfg2` | 4/4 passed |
| `s0-fa-test-cfg3` | 4/4 passed |

All `3/3 backends passed` in logs; no failure or fallback.

## Decisive op perf (`kv=33280,nb=512`, D=512, GQA4, mask, f32, `us/run`)

Same probe binary, interleaved order-reversed cfg sequence `0,1,2,3,3,2,1,0`:

| cfg | forward us | reverse us | mean us | speed vs cfg0 |
|---|---:|---:|---:|---:|
| cfg0 | 169,185.50 | 168,887.67 | **169,036.59** | 1.000× |
| cfg1 | 188,171.00 | 188,644.17 | 188,407.59 | **0.897× (1.115× slower, +11.46 %)** |
| cfg2 | 1,051,033.00 | 1,033,467.00 | 1,042,250.00 | **0.162× (6.166× slower)** |
| cfg3 | 1,052,557.00 | 1,077,723.00 | 1,065,140.00 | **0.159× (6.301× slower)** |

Both directions agree within 0.3 % (cfg0), 0.3 % (cfg1), 1.7 % (cfg2), 2.4 %
(cfg3). Control fails the pre-registered stop condition: cfg1–3 are all slower
than cfg0, best is cfg0 at 169.04 ms vs iter21 control 170.67 ms (−0.96 %,
within the ~10 % baseline-match window).

Sibling/calibration arms (`kv=33280,nb=512`, same graph):

| arm | device | us/run |
|---|---|---:|
| q8_0 cfg0 | ROCm0 | 169,036.59 (mean) |
| F16 sibling | ROCm0 | 173,693.00 |
| q8_0 | Vulkan0 | 172,088.17 |
| F16 | Vulkan0 | 143,810.57 |

## Verdict / cleanup

- **Reject / no production patch.** Precondition (cfg0 control matches iter21
  within 1 %), targeted correctness (4/4 all four configs) passed, but no
  approved variant reaches the ≥1.08× decisive-op gate; best variant is the
  unchanged cfg0 baseline. Config sensitivity was **falsified in the positive
  direction**: smaller `nbatch_fa` (cfg1) still fits 2 blocks/WGP and adds
  per-iteration loop/softmax/mask overhead; `nbatch_K=32` (cfg2/3) blows the
  register budget into 448 spills and is ~6.2–6.3× slower; the cfg3 occupancy
  hint did not change register allocation. No Stage 1 production patch, no KLD,
  no e2e matrix.
- **Vulkan calibration:** HIP q8_0 cfg0 (169.04 ms) is already 1.8 % faster
  than Vulkan q8_0 (172.09 ms) on this op; Vulkan F16 (143.81 ms) is 1.21×
  faster than HIP F16 (173.69 ms), but that is not the q8_0 path used by the
  model (Vulkan q8_0 includes its conversion/path cost). Per plan stop
  condition 4, the single-op gap does not support a >1.08× config-only e2e
  claim on the q8_0 tile; no production change is warranted.
- **Cleanup:** probe worktree `llama-iter24-probe` and branch deleted; raw runs
  `$BENCH_ROOT/results/runs/s0-*` retained; no patches/series/manifest change;
  `TUNING-VERDICT-iter24.md` records reviewer accept of the test-only diff.
- **Next if fails:** re-rank in `CHECKLIST.md`/`HANDOFF.md`: no further D=512
  config arm in this branch; next options are `q4-mulmat-ubatch` (high,
  shallow-only), `wmma-d256-spill-probe` (medium, deep-adjacent D=256 WMMA
  spill finding), or a fresh materially different D=512 plan (not a config
  retune).
