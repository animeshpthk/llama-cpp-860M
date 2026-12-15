# HANDOFF — current state

Updated **2026-12-15 11:30**. After a compaction read this, then `CHECKLIST.md`
(open work). Owners: `BENCHMARKS.md` numbers,
`bench/docs/STACK.md` patches, `bench/docs/UPSTREAMED.md` merged PRs,
`bench/docs/METHOD.md` protocol and traps, `bench/docs/TUNING-ROLES.md` loop
contract (incl. the model-assignment note), `bench/docs/HISTORY.md` record,
`bench/README.md` harness usage.

## Compaction block — 2026-12-15 11:30 IST

- **Next scheduled action:** 15:30 IST automation `aut_2772de99b001wrNRUyoYVE65r4`
  (session `ses_dab37881affewheAYXR1rECLL1`) resumes **A1b iter16**; do not start
  GPU work before it fires. 09:30/11:25 automations are done. At 11:25 we wound
  down with stage 1 accepted and decode measured; remaining gates are listed in
  `## Next move — A1b iter16` below.
- **Git:** harness `main` at `d00fb861d` (clean, pushed to `origin main`);
  measured worktree `llama-fork-dual` on branch `iter16-a1b` at `4245fa2a5`
  (clean, dual HIP+Vulkan built; prior baseline `bb24a6211`); upstream reference
  `llama-upstream-dual` clean detached `330962f16d`. No bench/build jobs running
  (unrelated `llama-server` on port 11008 is not ours).
- **A1b / iter16 files:** `bench/results/TUNING-PLAN-iter16.md` (`0298d014a`),
  `bench/results/TUNING-VERDICT-iter16.md` (`b679335d6`, accept on `4245fa2a5`),
  raw runs `$BENCH_ROOT/results/runs/i16-*`. Stage 1 = generic
  `GGML_OP_GET_ROWS_RAW` + CPU/CUDA + `LLAMA_IDX_K_RAW` probe/gate +
  `qwen4exp.cpp` raw pooled gather; default gate off.
- **Already measured (details below):** correctness 9/9 + 242/242 + indexer
  1/1 x2; op gates raw 21.12 us (74.4 GB/s), q8_0 indexer 13.6 vs f32 28.0 us;
  HIP decode 16K mixed +0.31/+1.62/+3.28 % (weak pairing below 2 % bar),
  64K consistent +6.4-7.8 %. Missing: prefill/F16 guards, KLD q8_0 c512/4,
  decode PPL ub1 12288, Vulkan fallback smoke, optional 16K trace; then
  accept/reject and evidence/manifest.
- **Docs/charts done 2026-12-15 (`273d851b4`, `b3ecaea74`, `9287ddd7c`,
  `d00fb861d`):** `BENCHMARKS.md`/`README.md` tables show `mean ± 95 % CI`
  (t(0.975,4)*sd/sqrt(5), n=5), suite-default decode column removed; the
  `ours HIP` decode column is the shipped-gate arm and `bench/suite.json` now
  has those two env gates on `ours-hip`. Charts are **one single-panel chart per
  metric** with all 4 series (ours/upstream x HIP/Vulkan), seaborn theme,
  Okabe-Ito colors, CI error bars on the curves, at
  `bench/docs/plots/cfg1215r5-depth-pp2048.svg` / `-depth-tg128.svg`
  (cache-busted names; old `-by-depth.svg` deleted). Renderer + uv project:
  `bench/charts/plot_depth.py`, `bench/charts/pyproject.toml`. PyPI is
  unreachable here, so the SVGs were rendered with the local
  `/home/fine/AI-slop/mplib/.venv/bin/python`; `uv run --project bench/charts`
  needs `uv sync`/lock once network is available. `bench/tools/plot_depth.py`
  was deleted; AGENTS layout mentions `bench/charts/`.
- **User preferences/tooling:** never call `vision_describe_image` — it is
  denied in `.opencode/opencode.json` and global `~/.config/opencode/opencode.json`;
  use native vision via `read` on a PNG/attachment. Charts: drop suite-default,
  keep gates on, one chart with all HIP/Vulkan ours/upstream series, seaborn/good
  theme+colors, CI as error bars in the main chart (no separate CI chart).
- **Tester note:** `run.py op` exits 2 on the indexer perf rows because
  `test-backend-ops.cpp` has duplicate perf registrations with identical vars;
  raw logs under `results/runs/i16-li-*/` hold the three lines. Fix before
  final evidence if `run.py op` rows are quoted.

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

## Next move — A1b iter16 (wind-down 11:25; resume 15:30)

- **State (2026-12-15 11:25):** iter16 stage 1 implemented on branch
  `iter16-a1b` in `llama-fork-dual` at `4245fa2a5` (implementation `699cb10cf`
  + test exactness/uint4 revision; clean tree, dual HIP+Vulkan build). Reviewer
  verdict **accept** (`results/TUNING-VERDICT-iter16.md`; plan
  `results/TUNING-PLAN-iter16.md` committed `0298d014a`). No bench/build jobs
  left running (one unrelated `llama-server` on port 11008 is not ours).
- **What is done:** correctness `GET_ROWS_RAW` 9/9 ROCm0, `LIGHTNING_INDEXER`
  q8_0 nb=1 1/1 and nb=33 1/1, `GET_ROWS` 242/242. Op gates: `GET_ROWS_RAW`
  q8_0 n=128 m=8192 r=4096 = 21.12 us/run (74.4 GB/s test metric);
  `LIGHTNING_INDEXER` kv=4096 nb=1 q8_0 13.6 us vs f32 28.0 us. HIP decode
  (shipped gates fixed, `LLAMA_IDX_K_RAW=0/1`, 3 order-reversed rounds):
  - 16K: r1 off 22.71 -> on 22.78 (+0.31 %); r2 on 22.57 vs off 22.21
    (+1.62 %); r3 off 22.56 -> on 23.30 (+3.28 %) — mixed, weak pairing
    below the 2 % bar; sclk min 2551-2600 MHz.
  - 64K: r1 20.27 -> 21.86 (+7.84 %); r2 21.81 vs 20.50 (+6.39 %); r3 20.56
    -> 21.87 (+6.37 %) — consistent ~+6.4-7.8 %.
  Note: `run.py op` exits 2 for the indexer perf rows because
  `test-backend-ops.cpp` has duplicate perf registrations with identical vars
  (raw `op-*.log` under `results/runs/i16-li-*` hold the three run lines).
- **Resume at 15:30 (order):**
  1. Re-check job cleanup/preconditions and tester state (`i16-*` logs under
     `results/runs/`).
  2. Run remaining gates via `bench/run.py` only: prefill guard
     `pp2048@16K/64K` off/on; F16 KV off/on guard; KLD q8_0 KV
     `run.py k ... --ctx 512 --chunks 4` same-binary control; decode-shaped
     `run.py ppl --ctx 12288 --ub 1 --chunks 1` off/on (~9 min/arm);
     Vulkan stage-1 fallback smoke with `LLAMA_IDX_K_RAW=1` (expect probe
     disables raw path, off/on identical, no raw kernel/copy).
  3. Optional/decisive for 16K: 16K decode trace off/on (confirm pooled q8_0
     `k_get_rows` 20->10, raw gather kernel, q8_0 indexer; measure actual
     per-token saving), or more 16K rounds. Decide accept or reject against
     plan criteria: 16K weak pairing is below 2 %, so accept only via the
     TUNING-ROLES exception if KLD/PPL are bit-exact, work/bytes strictly
     removed, prefill no regression, transient memory reduced; otherwise
     reject with evidence. Fix duplicate perf registrations before final
     evidence if `run.py op` rows are quoted.
  4. If accepted: write `TUNING-EVIDENCE-iter16.md`, patch/manifest/series
     entry (gate default currently off; decide shipping gate), update docs/benchmarks.
  5. Stage 2 Vulkan raw gather is optional and only after stage 1 acceptance.
- **Queued after A1b:** §6 multi-stream serving (`run.py server` exists; suite
  `tg` now gates-on for ours-hip), §11 NPU reference.

## Trees

| tree | role |
|---|---|
| `llama-swap/bench/direct/src/llama-fork-dual` | **the measured build** — branch `iter16-a1b` at `4245fa2a5` on `bb24a6211` (A1b stage 1, built 2026-12-15 10:12; clean; `bb24a6211` is the prior baseline commit) |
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
- `run.py suite` runs with each build's `env` from `suite.json`; `suite.json`
  now puts the two decode gates (`GGML_CUDA_MMVQ_FQ=2`,
  `GGML_CUDA_FA_SPARSE_QUANT_KV=1`) on `ours-hip` so future suite refreshes
  measure the gates-on shipped config. The published `cfg1215r5` HIP decode
  rows are the separate shipped-gate arm `cfg1215r5-ship-tg128-*`.
- Free models (`opencode/*-free`, `openrouter` free, Copilot `auto`) are for
  mechanical work only — never a measurement, never a review that must find a
  defect.
