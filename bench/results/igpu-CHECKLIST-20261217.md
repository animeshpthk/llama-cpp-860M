# igpu release checklist — 2026-12-17

Gate from `bench/docs/RELEASE-igpu.md` §Checklist, run on the host (Radeon 860M,
gfx1152) on the rebased candidate.

- Candidate: `igpu-next` = upstream `98c03e148c` + 9 patches in
  `patches/series` (+ CI workflow commit).
- Dual binary: `/var/home/fine/gitclones/llama-cpp-860M/build-igpu/bin`
  (`bench/build_igpu.sh`, Vulkan + HIP gfx1152).
- Baselines: same tree built twice more, one backend each
  (`build-igpu-vk/bin`, `build-igpu-hip/bin`).
- Runner: `bench/tools/igpu_release.py --dual ... --vk ... --hip ... --out
  $BENCH_ROOT/results/igpu-checklist-20261217` (tester subagent, sequential,
  27G memory guard, `gpu-first`, q8_0 KV, `-fa on`).
- Output: `$BENCH_ROOT/results/igpu-checklist-20261217/{summary.txt,verdict.txt,logs/}`
  (16 logs, no rc!=0).

## Result: PASS

| check | dual | single-backend | delta | verdict |
|---|---:|---:|---:|---|
| `--list-devices` | ROCm0 + Vulkan0 (verified with bundle runtime) | — | — | PASS |
| 16K `pp2048`, Vulkan0 | 264.82 / 264.22 | 264.81 / 264.64 | **−0.08 %** (rounds +0.00 / −0.16 %) | PASS |
| 16K `pp2048`, ROCm0 | 297.50 / 300.50 | 299.59 / 307.46 | **−1.49 %** (rounds −0.70 / −2.26 %) | PASS (≤3 %) |
| 8K PPL, Vulkan0 | 1.8332 | 1.8332 | 0.000 % | PASS |
| 8K PPL, ROCm0 | 1.8385 | 1.8385 | 0.000 % | PASS |
| `FLASH_ATTN_EXT` ops, Vulkan0 | 6194/6194 | 6194/6194 | equal, 0 fails | PASS |
| `FLASH_ATTN_EXT` ops, ROCm0 | 4560/4560 | 4560/4560 | equal, 0 fails | PASS |

64K `pp2048` on the dual binary (record only, no PPL at 64K):

| device | t/s |
|---|---:|
| Vulkan0 | 228.17 ± 2.28 |
| ROCm0 | 275.94 ± 0.90 |

## Notes

- Case counts differ per backend by design (HIP skips unsupported FA cases);
  dual matches the same-tree single-backend count exactly on each backend with
  zero failures.
- `igpu_release.py`'s `--list-devices` probe calls the binary directly without
  the bundle runtime wrapper and logged `libhipblas.so.3` missing; every
  measured stage went through the runner's bundle wrapper and succeeded, and a
  direct `LD_LIBRARY_PATH=$BENCH_ROCM_BUNDLE/lib build-igpu/bin/llama-bench
  --list-devices` check showed both `ROCm0` and `Vulkan0`.
- 16K HIP dual-vs-single mean −1.49 % is inside the documented ±3 % box
  resolution (same-binary spreads), with both round differences negative;
  Vulkan −0.08 %.
- End state: `llama-swap` health OK, `gpu-first`, `performance`, no leftover
  processes.
