# HANDOFF — current state

Updated **2026-12-15**. After a compaction read this, then `CHECKLIST.md` (open
work and the overnight order at its top). Owners: `BENCHMARKS.md` numbers,
`bench/docs/STACK.md` patches, `bench/docs/UPSTREAMED.md` merged PRs,
`bench/docs/METHOD.md` protocol and traps, `bench/docs/TUNING-ROLES.md` loop
contract (incl. the model-assignment note), `bench/docs/HISTORY.md` record,
`bench/README.md` harness usage.

## Where we are

- **Series: 8 patches**, **rebased onto upstream `330962f16d`**:
  `fork-dual` at `bb24a6211` (16 commits), tree clean and rebuilt (2026-12-15
  02:40, `libggml-hip.so.1.2.0` sha256 `d0c5cc87…effc71`). Patch files
  regenerated and verified with `SKIP_BUILD=1 bench/igpu_update.sh` against
  upstream/master `4897f07624` (3 commits later, none in ggml-cuda). Backups:
  `fork-dual-old` (`fb7c8e979`), `fork-dual-p9` (`6f7fab1cc`). The Vulkan
  dequant+transpose patch merged upstream (`51071835c`, `UPSTREAMED.md`) and is
  gone from the series; dense tile-quant (`fe1563f36`) is upstream, so **patch 9
  `hip-fa-sparse-quant-kv` is sparse-only** (5 files, +169/−18).
  - `hip-sparse-tile-rdna` conflicted with upstream #34513 (moved
    `flash_attn_combine_results` to `fattn.cu`): 4 of 9 commits re-applied at
    the new home; same 27 hunks, +335/−224.
  - `hip-mmvq-fq` gained 2 includes for the header split (+932/−1).
  - Build: rc=0, `FLASH_ATTN_EXT` **4546/4546** both gate arms, `CONCAT`
    **253/253**, sparse q8_0 launch fires with the conversion gone.
- **iter15 closed 2026-12-15 — prefill is at `-ub 512`** (`results/
  TUNING-EVIDENCE-iter15.md`, `TUNING-PLAN-iter15.md`,
  `TUNING-PLAN-iter15-step3.md`):
  - Step 1 op-level: cap `J=16` for routed MoE IQ4_XS ncols ≤ 32 =
    **2.588× / 2.385×** at ncols 32, ncols 16/64 null; wide 256t/I=128 row
    1.06× dropped. Traces: J=32/248-VGPR replaced by J=16/176-VGPR, grid Y
    2048→3072.
  - Step 2 e2e: rejected. `-ub 1024` gate 1 was **+5.45 % f / −8.56 % r** at
    16K and +5.28 % / +1.30 % at 64K vs `-ub 512` (fails the both-orders
    ≥2 % gate; gate-0 ub1024 also order-unstable). Nothing beat `-ub 512`
    reliably; patch reverted.
  - Step 3 coalesced IQ4_XS loader: **1.78× slower** at op pre-gate (3.58 vs
    2.01 ms; trace per-call 3.89 → 6.24 ms). The runtime branch also raised
    gate-0 VGPR 176 → 232 (control op 1670 → 2014 µs). Math was exact (1561/
    1561 both gates, PPL 7.1085 identical) — performance failed. Reverted. No
    model-file repack (b)/(c) per plan.
- **Harness §7 done** (`53a356d6d`, `897f5f389`): `run.py server` (`-np`,
  `--kvu`, `--cache-reuse`, concurrent `/completion`, aggregate/per-stream
  metrics + jsonl), `bench/mmproj.py` (vision entry under `run.py`'s
  `package_busy()` guard), `run.py p` now fails loudly when the model has no
  indexer (no header-only `.txt`/summary), `-r` defaults confirmed (b=3,
  suite=5), `suite.json` has 128K decode; fixed `cmd_suite` missing `args.ub`.
- **Bench refresh `cfg1215r5` DONE 2026-12-15 02:50–05:36** (+ shipped-gate
  decode arm 05:39–05:56), both builds at `330962f16d`, `-r 5`, all four
  dual-backend builds, prefill 0/16K/64K/128K, decode 8K/16K/64K/128K, 8 KLD
  pairs (`BENCHMARKS.md` holds the numbers/commands):
  - `pp2048` HIP vs upstream: 391.1/350.9 (+11.5 %), 298.4/269.2 (+10.9 %),
    267.1/153.1 (+74.5 %), 236.6/96.1 (+146.3 %) at 0/16K/64K/128K; Vulkan
    356.4/281.7/254.6/226.8 vs upstream 360.2/278.5/188.7/154.6.
  - Decode `tg128` shipped gates (`GGML_CUDA_MMVQ_FQ=2
    GGML_CUDA_FA_SPARSE_QUANT_KV=1`, ours HIP): **23.12 / 22.65 / 20.49 /
    17.96 t/s** at 8K/16K/64K/128K vs upstream HIP 20.72/19.78/15.62/12.39;
    ours Vulkan 21.99/21.14/19.62/17.40 vs upstream VK 22.05/21.13/19.58/16.96.
    Suite-default (gates off) ours HIP: 20.23/20.02/18.28/16.39.
  - KLD vs upstream at control floor both backends (−0.000009 HIP, −0.000000
    VK, top-p 100 %); HIP-vs-Vulkan 0.023563 / 93.039 % identical in ours and
    upstream (a backend difference — see `METHOD.md` cross-backend note).
- **Zest / XDNA NPU**: closed to a reference doc
  (`results/NPU-ZEST-REFERENCE-2026-12-15.md`), CHECKLIST §11; not integrated,
  queued after overnight. Owner: cross-backend KLD drift is unavoidable (even
  Vulkan vs HIP has it); a new backend is judged cross-backend, not on the
  0.000000 same-binary gate.
- **Upstreamability plan (`results/UPSTREAMABILITY-PLAN-2026-12-15.md`);**
  overnight order complete. Top of plan: prepare `_fq` first, A1 after #32741,
  GDN chunk third; do-not-push list covers the external-author patches.

## Next move (scheduled 2026-12-15)

- **A1b — CHECKLIST §1**: the indexer's K gather is F32-only by construction
  (two `ggml_get_rows` per attention layer on the q8_0 indexer K cache, 1.07
  ms/token at 16K, ~4.3 at 64K; the 8K→16K depth delta is 98 % this). Open
  question: type-preserving block copy (34 B/row instead of 34 read + 512
  write) or a row-index list in `lightning_indexer` — core `ggml`, own CPU
  reference; needs its own plan before code.
- **Automation windows today (Asia/Kolkata):** start 09:30; checkpoint/wind-down
  11:25 if not done; resume 15:30 if still open. Workflow: read this file +
  `CHECKLIST.md` §1, planner first (prior art, generic change only, test/KLD
  shape), implement/review/test via `bench/run.py`, one owner, no PRs/comments
  without owner approval; keep CHECKLIST a scratchpad.
- Queued after A1b: §6 multi-stream serving (`run.py server` entry exists),
  §11 NPU/Zest reference doc (`results/NPU-ZEST-REFERENCE-2026-12-15.md`).

## Trees

| tree | role |
|---|---|
| `llama-swap/bench/direct/src/llama-fork-dual` | **the measured build** — clean `bb24a6211` on `330962f16d`, `libggml-hip.so` `d0c5cc87…effc71` (2026-12-15 02:40) |
| `llama-swap/bench/direct/src/llama-upstream-dual` | stock reference — clean detached `330962f16d`, `libggml-hip.so` `c60d5840…a67808e` (2026-12-14 23:31) |
| `llama-swap/bench/direct/src/llama-strix` | `halo-box/strix-llama.cpp` — source of `_fq` and chunked GDN |

## Traps worth carrying into a fresh context

- A trace's per-token numbers must come from decode-only bins: summing a whole
  `tg` trace includes the depth-fill prefill and inflates per-token costs ~20×.
- `ppl --ub 1` is **not** exempt from the full-vocab logits buffer: `n_ctx >
  n_batch` reserves `n_ctx/2 × n_vocab × 4` (6.1 GiB at 12,288). 12K is the
  practical ceiling.
- The engram/PLE is lazy mmap (`TENSOR_READ_LAZY`), not resident RAM; `-ot …=CPU`
  is ignored for it.
- A gate that is "off by default" still compiles: check `test-backend-ops` at
  both gate values. A runtime `if (gate)` branch in a hot kernel can change
  codegen even when off — iter15 step 3 raised gate-0 VGPR 176→232; verify
  gate-off in the trace VGPR/Scratch, prefer `if constexpr`/separate
  instantiation.
- `run.py suite` runs with each build's `env` from `suite.json` (none today):
  default env means the HIP decode gates (`_fq=2`, A1=1) are OFF. Publish
  shipped-gate arms explicitly (they are separate `b abs` tags).
- Free models (`opencode/*-free`, `openrouter` free, Copilot `auto`) are for
  mechanical work only — never a measurement, never a review that must find a
  defect.
