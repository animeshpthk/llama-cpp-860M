# igpu release checklist — 2026-12-12

Gate from `docs/RELEASE-igpu.md` §Checklist, run on the host (Radeon 860M,
gfx1152) before moving the `igpu` branch.

- Candidate: `igpu-next` at `eb44f2b7e` = upstream `0528f5a21c` + 5 patches.
- Dual binary: `build-igpu/bin` (`bench/build_igpu.sh`, Vulkan + HIP,
  `GGML_NATIVE=ON`, `AMDGPU_TARGETS=gfx1152`).
- Baselines: same tree built twice more, one backend each
  (`igpu-build-vk`, `igpu-build-hip`), so the 1 % comparison is not polluted by
  a different base or upstream drift.
- Runner: `bench/check_igpu_release.sh` (serial, `systemd-run` MemoryMax=27G,
  `GGML_CUDA_ENABLE_UNIFIED_MEMORY=0`, `-ctk/-ctv q8_0`, `-fa on`).
- Raw: `results/igpu-checklist-20261212/` (`summary.txt`, `verdict.txt`, logs),
  driver log `results/logs/igpu-checklist-20261212*.log`.

## Result: PASS

| check | dual | single-backend | delta | verdict |
|---|---:|---:|---:|---|
| `--list-devices` | ROCm0 **and** Vulkan0 | — | — | PASS |
| 16K `pp512`, Vulkan0 | 258.86 ± 1.30 | 260.74 ± 0.67 | **−0.72 %** | PASS (≤1 %) |
| 16K `pp512`, ROCm0 | 258.89 | 258.20 ± 1.90 | **+0.27 %** | PASS (≤1 %) |
| 8K PPL, Vulkan0 | 1.8378 | 1.8378 | 0.000 % | PASS |
| 8K PPL, ROCm0 | 1.8425 | 1.8425 | 0.000 % | PASS |
| `test-backend-ops -o FLASH_ATTN_EXT`, Vulkan0 | 6156/6156 | 6156/6156 | equal | PASS |
| `test-backend-ops -o FLASH_ATTN_EXT`, ROCm0 | 4532/4532 | 4532/4532 | equal | PASS |

64K `pp512` on the dual binary (record only, no PPL at 64K):

| device | t/s | notes |
|---|---:|---|
| Vulkan0 | 232.56 ± 1.57 | sparse prefill fires (`n_kv=66048 > 12306`) |
| ROCm0 | 145.55 ± 0.87 | dense; this is the FA gap iter9 targets |

## Notes

- **Case counts differ per backend, by design.** HIP skips 1678 `FLASH_ATTN_EXT`
  cases as `not supported` (FA type combinations it does not implement; Vulkan
  skips 54). The gate is that the dual build runs the *same* set as the
  single-backend build — it does, exactly, with zero failures. "6155/6155" in
  older notes was the total case count of that upstream revision, not a required
  denominator on both backends.
- 16K `pp512` here means `-p 512 -n 0 -d 16384 -r 5` (512-token prefill with a
  16K KV present), not a 16K-token prompt at depth 0.
- Vulkan's −0.72 % is inside the ±2–3 % thermal drift band; it was measured in
  the same sequence as the baseline (dual → single → single → dual), single-shot
  `-r 5` each. Device selection in a dual build is a runtime choice, so the prior
  is zero per-backend cost, and nothing above 1 % is measurable here.
- `test-backend-ops` was run with `-b <device>`; `--device` is not a valid flag
  there (first attempt printed usage — see `logs/` history).
