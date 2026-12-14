# HANDOFF — current state

Updated **2026-12-14**. After a compaction read this, then `CHECKLIST.md` (open
work, and the **overnight order** at its top). Owners: `BENCHMARKS.md` numbers,
`bench/docs/STACK.md` patches, `bench/docs/UPSTREAMED.md` merged PRs,
`bench/docs/METHOD.md` protocol and traps, `bench/docs/TUNING-ROLES.md` loop
contract (incl. the model-assignment note), `bench/docs/HISTORY.md` record,
`bench/README.md` harness usage.

## Where we are

- **Series: 8 patches**, **rebased onto upstream `330962f16d`** (2026-12-14):
  `fork-dual` at `bb24a6211` (16 commits). Patch files regenerated and verified
  with `SKIP_BUILD=1 bench/igpu_update.sh` against upstream/master `4897f07624`
  (3 commits later, none in ggml-cuda). Backups: `fork-dual-old` (`fb7c8e979`),
  `fork-dual-p9` (`6f7fab1cc`). The Vulkan dequant+transpose patch merged
  upstream (`51071835c`, `UPSTREAMED.md`) and is no longer carried.
  - `hip-sparse-tile-rdna` conflicted with upstream #34513 (moved
    `flash_attn_combine_results` from `fattn-common.cuh` to `fattn.cu`): 4 of 9
    commits re-applied at the new home; same 27 hunks, +335/−224.
  - **A1 = patch 9 `hip-fa-sparse-quant-kv` is now sparse-only** (the dense tile
    quant is upstream): 5 files, +169/−18, down from 13 files/+380/−34.
  - Rebased build: rc=0, `FLASH_ATTN_EXT` 4546/4546 both gate arms (was 4537; +9
    upstream cases), `CONCAT` 253/253, sparse q8_0 launch still fires with the
    conversion gone.
- **A1 result** (verdict `bench/results/FA-SPARSE-QUANT-KV-2026-12-14.md`):
  +1.9–2.5 % at 8K, +1.1–1.4 % at 16K, +1.2–1.4 % at 64K (2 pairings × 3
  reversed rounds, `_fq` control +8.1–9.4 %), bit-exact (`ppl --ub 1` identical),
  null KLD at floor, prefill guard null, ops 4/4. Accounting: −1.086 ms/token of
  conversion + 0.404 ms in-tile dequant = 0.68 ms net. **Memory saving not
  demonstrated** (GTT delta mixed-sign, within ±0.5 GiB noise; the all-layers
  2.7 GiB hypothesis is refuted by the sign). The 128K +6.4 % r1 did not
  reproduce (+0.34 % r2, reversed order).
- **Decode is capping out** (matvec 82 % of the token at 90 % of DRAM, depth-flat).
  **Next: prefill — iter15**, starting with the `J = 32` config row (10 min,
  op-level). Multi-stream is out of tonight's scope (bottlenecks unmeasured).

## Trees

| tree | role |
|---|---|
| `llama-swap/bench/direct/src/llama-fork-dual` | **the measured build** — series on the old base; being rebased |
| `llama-swap/bench/direct/src/llama-upstream-dual` | stock reference, rebuilt 2026-12-14 at `330962f16d` (detached HEAD, same base as the fork): `llama-bench` sha256 `80cbe0fd…cb726`, `libggml-hip.so` `c60d5840…a67808e` (shared libs: the HIP code is in the .so, not the launcher) |
| `llama-swap/bench/direct/src/llama-strix` | `halo-box/strix-llama.cpp` — source of `_fq` and chunked GDN |
| `gitclones/igpu-build` | scratch worktree of `igpu_update.sh` (kept on a failed apply) |

## Traps worth carrying into a fresh context

- A trace's per-token numbers must come from decode-only bins: summing a whole
  `tg` trace includes the depth-fill prefill and inflates per-token costs ~20×.
- `ppl --ub 1` is **not** exempt from the full-vocab logits buffer: `n_ctx > n_batch`
  reserves `n_ctx/2 × n_vocab × 4` (6.1 GiB at 12,288). 12K is the practical ceiling.
- The engram/PLE is lazy mmap (`TENSOR_READ_LAZY`), not resident RAM; `-ot …=CPU`
  is ignored for it.
- A gate that is "off by default" still compiles: check `test-backend-ops` at both
  gate values; a gate-off patch in the series is dead code in every measured build.
- Free models (`opencode/*-free`, `openrouter` free, Copilot `auto`) are for
  mechanical work only — never a measurement, never a review that must find a defect.
