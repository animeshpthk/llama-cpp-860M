# igpu — rolling autobuild branch

Status: **live**; last published tag **`igpu-20261217`** (base `98c03e148c`,
prior 9-patch record, 2026-12-17). The accepted local series after iter35/iter36
closeout is **8 patches** on the current baseline line (`d830ee1d3` =
upstream `075e6c75d9` + 6 carried patches, plus accepted patch 7 on
2026-12-21 and accepted patch 8 on 2026-12-22); the next rebuild/release must
include all 8 patches and refresh the matrix. **No push or tag since
2026-12-17.** `igpu` is not a frozen branch.
It is rebuilt from **upstream master + `patches/series`** whenever upstream
moves, and every build is tagged. Anything that needs a stable base pins the
**tag**, never the branch.

## Model

```
upstream/master
   + patches/series (in order)     -> bench/igpu_update.sh
   -> build (Vulkan + HIP, gfx1152) -> checklist
   -> force-push igpu, tag igpu-YYYYMMDD
   -> CI builds the same thing and attaches an artifact
```

The patch series (`patches/series` is the authoritative list, mirrored by
`patches/manifest.tsv` and `bench/docs/STACK.md`), applied in order:

1. `hip-iter6-dsv4-hc-post.patch` — one thread per (i0, token)
2. `hip-iter7-gdn-nofuse.patch` — no GDN prologue fusion for multi-token
   non-replay HIP launches
3. `hip-gdn-chunk-rdna35.patch` — chunked GDN prefill for RDNA3.5 (op 3.3x,
   pp2048 +4.8 % at 16K, +4.0 % at 64K, KLD at floor)
4. `hip-fa-decode-tile-rdna35.patch` — the decode tile at GQA 8 on RDNA3.5
5. `hip-mmvq-fq-rdna35.patch` — `_fq`, fused activation quantize in the matvec
6. `get-rows-raw-idx-k.patch` — generic `GET_ROWS_RAW` + QSA pooled K gather
7. `hip-fa-sparse-quant-kv.patch` — direct q8_0 K/V read in the RDNA3.5 sparse
   tile (`GGML_CUDA_FA_SPARSE_QUANT_KV=1`, default off; accepted iter35
   2026-12-21 on base `d830ee1d3`, pending next rebuild/tag; bit-exact PPL,
   20 conversion calls/token removed, Qwen 64K +2.33 % paired mean, 16K
   unresolved, FA 4721/4721 both gates; no PR yet)
8. `dflash2-fullblock-adaptive-verify.patch` — DFlash2 full-block draft
   geometry + adaptive verify-prefix truncation
   (`LLAMA_ARG_SPEC_DRAFT_FULL_BLOCK=1` + `LLAMA_ARG_SPEC_DRAFT_ADAPTIVE=1`,
   default off; accepted iter36 2026-12-22 on base `d830ee1d3`, pending next
   rebuild/tag; deep d64K paired two blocks +3.157 % decode mean, `draft_n`
   306→194, greedy digests identical, Gemma KLD/E4B PPL at control floor; no
   PR yet)

The Vulkan dequant+transpose fast path merged upstream as `51071835c` and was
removed from the series (`bench/docs/UPSTREAMED.md`). The Vulkan
`sparse-prefill` patch (issue #33836) was superseded by merged upstream `#34421`
and dropped on 2026-12-18. **PR #32741** (`9eb67f8fe`, sparse tile FA on
RDNA2/3/4) is merged upstream and is not a series entry. Patch 8 of the old
`igpu-20261217` tag (`hip-fa-sparse-quant-kv`, the rejected iter22 all-in-one
version) is superseded by the corrected iter35 series entry 7, and iter36
adds series entry 8 (`dflash2-fullblock-adaptive-verify`); the next rebuild
must include entries 7 and 8 (8 patches) and will not carry the old patch 8 or
the superseded sparse-prefill patch.

A patch that no longer applies is a **stop**: the update script leaves `igpu`
where it is and exits non-zero. Never "resolve" a conflict by dropping a patch
without a manifest entry.

The branch also carries one file that is not a patch: `.github/workflows/build-igpu.yml`,
copied from `main` and committed on top of the series. GitHub only runs a
workflow that exists on the pushed ref, and the base is upstream `master`, which
does not have it. Without that commit a push to `igpu` triggers **no CI run**. It
is a CI-only file, so the tree the checklist measured is the tree that ships.

## Patch policy: rebase-first, not upstream-first (2026-12-12)

Upstreamability is no longer a gate. The gate is that the series replays onto
current `upstream/master` with `git am --3way`, weekly, with no manual conflict
resolution. A patch that is useful upstream gets a PR later; that is
opportunistic, not a precondition.

Rules that make a patch survive master:

1. **New files over edited files.** Both CMakeLists glob `*.cu`/`*.cuh`
   (`ggml/src/ggml-hip/CMakeLists.txt:60,63`), so a new `fattn-*.cu`/`.cuh`
   pair needs **no CMake edit** and cannot conflict.
2. **One small hook in a churned file is acceptable; two is a smell.** A short
   env-gated branch in `ggml_cuda_get_best_fattn_kernel` is fine. Editing a
   kernel body in place is not.
3. **Env-gated, default off.** A bad rebase must degrade to stock behaviour,
   never ship a wrong kernel.
4. **No edits to generated surfaces** (`ggml_cuda_fattn_instances` matrices,
   `template-instances/`). Highest churn, lowest value.
5. **Each patch replays independently** on master plus its predecessors.

`.github/workflows/igpu-rebase-check.yml` replays the series daily and fails on
conflict, so drift is caught by CI instead of on release day.

Every patch has a manifest row (`pr:<n>`/`issue:<n>` or `no-pr` plus a one-line
justification, AGENTS rule 5), an env switch where applicable, and the same
KLD/test gates as everything else.

## Update loop

```bash
bench/igpu_update.sh            # fetch upstream, apply series, build, verify, no push
bench/igpu_update.sh --push     # same, then force-push igpu and tag igpu-YYYYMMDD
BASE=<upstream-sha> bench/igpu_update.sh   # pin a specific base (reproduce an old build)
TAG_NOTE="$(cat bench/results/igpu-CHECKLIST-$(date +%Y%m%d).md)" bench/igpu_update.sh --push
```

`--push` runs the network calls through `host-spawn` when the script is inside
`distrobox`, because the container's DNS is flaky here; the build still runs in
the container. `TAG_NOTE` is appended to the tag message — use it for the 64K
`pp2048` numbers the checklist requires in the tag.

Run the per-device checks before `--push`; the script builds but cannot benchmark.
The checks are scripted: `bench/tools/igpu_release.py` (dual binary + the two
single-backend baselines from the same tree, 16K/64K `pp2048`,
`test-backend-ops -o FLASH_ATTN_EXT`, 8K PPL) and writes `summary.txt` +
`verdict.txt`.

## Build

One binary, both backends compiled in. Device selection is runtime:

```bash
llama-bench --list-devices      # Vulkan0 and ROCm0
llama-bench ... --device Vulkan0
llama-bench ... --device ROCm0
```

Local (authoritative): `bench/build_igpu.sh`. CI: `.github/workflows/build-igpu.yml`
(`ubuntu-24.04` + `rocm/dev-ubuntu-24.04`, `gfx1152`, uploads an artifact).
CI is a **build gate only** — runners have no gfx1152.

## Checklist before every move

Both backends, same binary, same shape:

1. `llama-bench --list-devices` shows Vulkan0 **and** ROCm0.
2. 16K `pp2048` on each device against that backend's single-backend baseline,
   **within 3 %, run as two order-reversed pairs** (round 1 dual first, round 2
   single first) and judged on the mean. A dual build must not cost either
   backend, but this box cannot resolve better than ~3 %: same-binary repeats
   spread 2.3-3.4 %, and dual-vs-single deltas flip sign with arm order
   (-4.13 % then -0.53 % for HIP once the order was reversed). Do not tighten
   this back to 1 %, and do not run both rounds in the same arm order.
3. `test-backend-ops -o FLASH_ATTN_EXT` on each device matches the same-tree
   single-backend control (case counts differ by backend; do not gate on a
   fixed denominator).
4. 8K PPL on each device equals that backend's single-backend number to printed
   precision.
5. 64K `pp2048` on each device recorded in the tag message (no PPL at 64K).

## Reference contract

The branch moves, so **docs and A/Bs must name a tag**.

| what | must say | not |
|---|---|---|
| baseline binary | worktree checked out at `igpu-YYYYMMDD` | "igpu" |
| patch base | the tag or the upstream sha | "igpu" |
| worktree path | `$BENCH_SRC/...` from `.env` | bare relative `src/...` |
| HISTORY.md | one appended entry per move | edits to old entries |

Live references to update whenever `igpu` moves:

- `bench/HANDOFF.md` — compaction-state bullet and Trees table.
- `bench/docs/STACK.md` — patch inventory/status (canonical series order).
- `bench/docs/HISTORY.md` — **append only**, one entry per move.

The result files (`bench/results/*.md`) keep the
`igpu` sha they were measured against. Those are historical statements; do not
rewrite them, and do not treat their "base igpu <sha>" as the current branch.

## Rollback

Previous tags stay pushed. `git checkout igpu-<old>` reproduces the old release;
`igpu_update.sh --push` with `BASE=<old sha>` reproduces the old branch.

## Open items

- PR #34371 merged as `51071835c` (2026-12-14); its patch is gone from
  `patches/`. Never track `kv/fastpath` by branch name.
- Pin the CI ROCm image once a tag with gfx1152 support is confirmed.
