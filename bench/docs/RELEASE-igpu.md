# igpu release branch

Status: **spec, 2026-12-12.** The branch is `release/igpu-20261212`; `igpu`
moves to it only after the local dual-backend build passes the checklist below.

## What it is

One branch that carries **every accepted local patch for both backends**, so a
single build can run Qwen4 on either Vulkan (RADV) or ROCm (HIP) without
switching trees:

| # | commit | scope | status |
|---|---|---|---|
| 1 | `cc9c971d3` | vulkan: dequant+transpose for Q5_1/Q5_0/Q4_1/IQ4_NL KV | PR #34371, open |
| 2 | `401b7c766` | vulkan: single `dequant_transpose.comp`, ±65504 clamp | PR #34371, open |
| 3 | `fd6a602ae` | vulkan: sparse prefill in the GQA layout | local, `core`, issue #33836 |
| 4 | `40206e60d` | hip: dsv4 hc post, one thread per (i0, token) (iter6) | local, accepted |
| 5 | `0b5fbd913` | hip: no GDN prologue fusion for multi-token launches (iter7) | local, accepted |

Base upstream: `a48159cd9`. Nothing else goes in without a measured win and a
manifest entry.

**Not in the release:** fork-only experiments (`iter4` direct gather, `E2` KV SoA
layout) stay on their archive branches. If one is ever promoted it gets a
manifest row with `fork-only` in the note and is off by default.

## Dual-backend meaning

One binary, both backends compiled in. Device selection is runtime:

```bash
llama-bench --list-devices          # expect Vulkan0 and ROCm0
llama-bench ... --device Vulkan0    # RADV
llama-bench ... --device ROCm0      # HIP
```

The launcher (llama-swap) picks the backend it wants; no rebuild, no second
directory.

## Build (authoritative: this host)

```bash
cmake -S . -B build-igpu -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DGGML_NATIVE=ON -DGGML_VULKAN=ON -DGGML_HIP=ON \
  -DAMDGPU_TARGETS=gfx1152 -DGPU_TARGETS=gfx1152 \
  -DLLAMA_BUILD_SERVER=ON -DLLAMA_CURL=OFF
cmake --build build-igpu -j16
```

Run via `bench/build_igpu.sh` (same flags + packaging + smoke checks).

## CI: `.github/workflows/build-igpu.yml`

Purpose: **prove the branch builds both backends and publish artifacts.**
It is not a performance or quality gate — GitHub runners have no gfx1152, and
the repo rule stands: CI can only build.

- Trigger: `workflow_dispatch` (inputs `rocm_image`, `amdgpu_targets`), push to
  `igpu` / `release/igpu-*`, PRs into `igpu`.
- Runner: `ubuntu-24.04` with `container: rocm/dev-ubuntu-24.04` (hipcc).
  The image tag is an input because the host runs ROCm 10.2 while the public
  `dev` tags lag; a tag that cannot compile gfx1152 is a CI bug, not a code bug.
- Build: `-DGGML_VULKAN=ON -DGGML_HIP=ON -DGGML_NATIVE=OFF`,
  `-DAMDGPU_TARGETS=gfx1152 -DGPU_TARGETS=gfx1152`.
- Checks (build-time only):
  1. `libggml-vulkan.so` and `libggml-hip.so` both exist,
  2. `llama-bench --version` runs,
  3. the artifact contains `llama-bench`, `llama-cli`, `llama-server` + backends.
- Artifact: `llama-igpu-<rocm-tag>-<target>-<sha>` (~7 days retention).

## Verification checklist (before `igpu` moves)

1. Local build is clean; `llama-bench --list-devices` shows **both** devices.
2. Same build, both devices, 16K `pp512`: Vulkan and ROCm each within 1 % of
   their single-backend baselines. A dual build must not cost either backend.
3. `test-backend-ops -o FLASH_ATTN_EXT` on each device (6155/6155).
4. 8K PPL on each device equals its single-backend number to printed precision.
5. `git diff release/igpu-20261212 igpu --stat` is empty after the move;
   `igpu` is force-pushed with `--force-with-lease` and tagged.

## Tagging

`igpu-YYYYMMDD` for the tip, plus `igpu-YYYYMMDD-<sha7>` for rebuilds. Tag
message lists the five commits above and the base; a release is only valid for
the base it was measured on.

## Open items

- PR #34371 is still open; if the PR head changes, the release re-pins commit 2
  and re-runs the checklist. Do not track `kv/fastpath` by branch name.
- The CI ROCm image must be pinned once a tag with gfx1152 support is confirmed.
- The manifest (`patches/manifest.tsv`) needs rows for iter6/iter7 (no PR).
