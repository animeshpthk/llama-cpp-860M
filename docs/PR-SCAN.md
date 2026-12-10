# PR scan — Qwen4-35B-A3B on Radeon 860M / gfx1152 (RDNA3.5, UMA, 8 CU / 4 WGP)

Last updated: 2026-12-09 12:50 IST
Scope: 729 open llama.cpp PRs updated since 2026-11-15, keyword-bucketed;
~25 read in full. Base for all Vulkan work: **`f7c9e791e`** (branches rebased 2026-12-10; the night-2 numbers were measured at `3a4d30417`).
`master` on the fork tracks upstream 1:1 via the `sync-master` workflow. HIP is parked.

This file exists so the applicable/deferred reasoning survives a context
compaction. HANDOFF.md points here.

## Status after the 2026-12-10 rebase (base `f7c9e791e`; master tracks upstream)

- **#33651 MERGED** (9fb86cce2) — and note it merged as *"disable cm1 MMQ magic
  bias on RDNA3 with RADV"*, i.e. the opposite direction from the patch we
  carried (which added the bias). The +1.6-3.4% we measured is now free in the
  base; the patch must not be re-applied.
- **#33710 MERGED** (afb813765) — qwen4exp hc_post fuse. We had dropped it as
  neutral; now free.
- **#33170 MERGED** earlier — topk_moe. Free.
- **#33286** still a **draft** (+3/-0, "keep a UNARY next to the MUL"). We measured
  it neutral; not carried.
- **#33412** open, **+4125/-401**, "vulkan: generated epilogue fusion". Tested 2026-12-10: +2.4% prefill at 64K and +2.4% decode, but -0.5% at 128K and **KLD mean 0.0125 / max 0.42 / top-p 97.94%**, above the 0.0114 re-batching floor. Not quality-neutral; rejected for the keeper.
  Fusing post-matmul ops into the matmul shader is exactly the kind of change
  that helps a bandwidth-starved iGPU, but 4k lines is a branch to test, never a
  patch to carry.
- **#33288** no longer applies to the new base (context drift). Neutral in our
  tests, so dropped rather than re-ported.

So the carried set is 7 patches: sparse, p30738, p33976, p34015,
p34092, p34011, p32585.

## Queued for the 2026-12-09 15:30 run (historical)

| PR | What | Stage |
|---|---|---|
| #33836 (issue) | sparse prefill, core host-side gate — **no PR**, gist on issue | keeper build |
| #30738 | q4_0 KV dequant+transpose (already measured: q4 == q8 speed) | keeper build |
| #32529 | cm1 int8 MMQ shader-compiler gap, part 2 (32-bit A loads) | vulkan-extra |
| #33286 | keep UNARY next to the MUL in graph_optimize (+1.3–3.6% tg, pp neutral on A3B) | decode-extra |
| #33488 | uniform mul_mat_vecq trip count | decode-extra |
| #34080 | fit: count host buffers against iGPU free memory | fit-extra |
| #34153 (shader hunk only) | exp2 scalar FA; wave32 block is `!uma` | wave32-exp2 |
| — | sparse prefill ON vs OFF on the same binary | sparse-vs-q4 |

## Applicable — decisions and plans (queued or deferred)

| PR | Why it matters | Why not yet | Plan |
|---|---|---|---|
| #34080 common/fit iGPU host buffers | `--fit` only checks device buffers vs backend-reported free memory; on UMA the host buffers (PLE, token_embd, compute) come from the same pool, so fit overfills shared RAM. Author reports 2x prefill after the fix on a 32 GB APU. Our fit probes sat at 22.35/22.35 GiB — exactly this trap. | Changes chosen n_ctx, so it needs its own probe+bench, not a 5-min arm | `run_fit_extra.sh` (probe 1024/2048 + 64K depth, keeper vs keeper+#34080) |
| #34087 server: capture checkpoints during prefill | Multi-turn TTFT for hybrid models; would let the server keep filling across checkpoint boundaries. Our append metric depends on checkpoint behaviour. | Changes server semantics; needs a multi-turn A/B, not a single arm | Test after the keeper is locked; measure append+2K with 2 turns |
| #25592 hybrid/recurrent checkpoint correctness | A checkpoint must only be restored at its exact saved position. Our model is hybrid (GDN + QSA). | Correctness fix; our exact-prefix appends are the safe case | Verify with a diverging-prompt test, not a perf arm |
| #33706 kv-cache head after whole-cache restore (SWA) | Restored SWA cache could overwrite slot 0 | Our QSA path is not SWA; unclear reach | Only if we see post-restore corruption |
| #33472 q4_0 fitted-step KV writer (q4u32) | Better KLD tail at the same 18-byte block; **quality gain, no size/speed cost** | 40 files, 2 hunks fail on `aa16847d7` | Route to **KLD benches** once built from master |
| #33725 FA O accumulator in ACC_TYPE for GGML_PREC_F32 | Numerics of FA accumulation | Applies cleanly, but only matters if we see precision drift | Route to **KLD** (keeper vs keeper+#33725 at q8_0) |
| #33779 scalar FA narrow KV tiles | Correctness for narrow KV tiles | Our HSK/HSV are 256; likely unreachable | Keep as a watch item |
| #33243 Q2_0M KV (CPU + Vulkan) | Extreme-context KV (Q2) | PPL +2.6% in the author's own wikitext numbers → trades quality | Excluded by the quality rule; revisit only for >343K |
| #27183 Vulkan device-lost → graph failure instead of abort | Stability: a lost device becomes a clean error | No perf effect; needs a fault-injection test | Adopt when we touch stability |
| #33923 pinned host buffers per device | PLE / host-buffer upload path | Unknown gain; low risk | Measure cold-67K after the keeper |
| #33287 fuse RMS_NORM + SCALE | Same family as #34092 (neutral for us) | Expected ~0 | Bundle with a future fusion test, not alone |
| #34153 **shader part only** | exp2 instead of exp on the scalar FA path (gated only on `LOGIT_SOFTCAP == 0`, so it is live for us) | The wave32 tuning block cannot trigger: it needs `n_rows >= 64` + hsk 64/128 and is `!uma`; we run coopmat1 FA in prefill at hsk 256, and decode already asks for subgroup 32 (`n_rows < 4 ? 32`) | `run_wave32.sh`: keeper vs keeper+shader at 4K/64K decode + KLD |

## Confirmed not applicable

| PR | Gate / reason |
|---|---|
| #34153 wave32 tuning block (full PR) | `!uma` + `n_rows>=64` + hsk 64/128; only the shader hunk is queued |
| #33937 LIGHTNING_INDEXER f32 path | only for devices without `shaderFloat16`; we have fp16 |
| #32521 FA decode latency | CUDA-only |
| #34096 IQ1/IQ2 integer-dot matmul | our weights are IQ4_XS |
| #34121 MMVQ for iq2/iq3/iq4_nl | only if we adopt those quant types |
| #34072 q_in_regs above head 64 | `!uma` |
| #33784 large tile for i-quant/K-quant | GCN only |
| #32919, #32395 cm1 parts 3/1 | fail to apply on `aa16847d7` (only part 2 applies) |
| #34028 bf16 ROPE/FILL | our GPU reports `bf16: 0` |
| #34027 AMD allreduce | single GPU |
| #30680 metal qwen4exp hc_post | Metal only |
| #34111 `--kv-ssd` sparse KV | Qwen4-specific but 2475 lines and SSD-tiered → slower by design |

## Validity threats to our own numbers

1. `pp` is `prompt_n / prompt_ms` from server timings, **not TTFT**: it excludes
   tokenization, queueing, HTTP and checkpoint-restore work. It measures
   warm-prefix prefill throughput.
2. If a checkpoint restore silently fails, `prompt_n` jumps 2052 → 67K and pp
   collapses. Guard: every arm logs prompt_n; it has stayed 2052/2048.
3. `--fit` on UMA is structurally wrong (#34080) and our fit probes ran at zero
   headroom.
4. Thermal drift is ±2–3%: same-batch comparability only. The fake "+2%" for
   every patch was session drift.
5. Arms are sequential, not counterbalanced.
6. Cold arms read 9.3 GB from NVMe with inherited page-cache state; `-lzm on`
   lazy mmap amplifies this.
7. n = 1–3, medians only, no confidence intervals.
8. `-ot per_layer_token_embd=CPU` is in every benchmark but not in the
   recommended config (measured neutral).
9. GTT numbers are instantaneous watchdog samples, not true peaks.
10. HIP: `hipMemGetInfo` reports the full 22.35 GiB free while 21.6 GiB is in
    use (verified). Never use `--fit` on HIP here.

## Maintenance: how this stays alive

The patch set is the liability, not the binary. Rules:

1. **Tier the patches** (`patches/manifest.tsv`):
   - `core` — sparse prefill, #33651, #30738. Carried always.
   - `neutral` — the eight that measured inside noise (#33710 dropped after final2). Carried only while the
     keeper needs them; `keeper-min` (3 patches) is being measured to decide.
   - `quality` — evaluated in the KLD stage, never in perf arms.
   - `hip` — the ROCm stack, tracked separately on master.
   - `rejected` — recorded with the reason so they are not re-tried.
2. **`./sync_upstream.sh`** checks every manifest PR against upstream:
   `MERGED` → retire and use master, `CHANGED` → re-download with `--refresh`,
   `MISSING` → flag. Run it before every rebuild; exit 1 means act.
3. **Retire aggressively.** Every carried patch is a rebase cost. The keeper
   should trend toward `core` only.
4. **Version the binary, not the tree.** Build to
   `src/llama-<name>/build-<name>/bin/llama-server` and point a stable symlink
   (`~/.local/bin/llama-server-current`) at it from llama-swap. Keep the stock
   binary beside it as a fallback.
5. **The real exit path is upstream.** Sparse prefill has **no PR at all** — it
   lives in a gist attached to issue #33836, rebased on master `f10ff3b6a`, and
   the author is waiting for maintainer direction. That is the single biggest
   win (+16–21% here, +27–56% on an 890M per the author) and the least
   maintainable artefact we carry. #30738 and #33651 are normal open PRs and can
   merge; when they do, `sync_upstream.sh` says so.
6. **Rebase on a schedule, not on demand.** Weekly: `sync_upstream.sh`,
   re-download changed diffs, rebuild the keeper, rerun 64K + KLD + q4 arms.
   The build is ~6 min with ninja; the smoke is ~20 min.
7. **Do not chase master daily.** llama.cpp lands several commits a day; pin a
   master SHA, keep the vendor diffs, and move when a core patch merges or a
   regression appears.

