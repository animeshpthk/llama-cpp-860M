# TUNING-PLAN — iter30

Status: **profiling/method plan, GPU not yet run.** Checklist item
`muse-profile-dflash` (high). This is a profile first, not a production
kernel/pipeline patch. The implementation and the measurement matrix are
separate roles; the tester alone runs the GPU through `bench/run.py` only.
Baseline source `/var/home/fine/gitclones/igpu-build` HEAD `d830ee1d3`
(upstream `075e6c75d9` + 6 patches), build
`/var/home/fine/gitclones/llama-cpp-860M/build-igpu/bin`, `llama-server`
sha256 `3e67cae6...` remain untouched by this plan.

## Target

**Muse Glimmer 1.5 DFlash2 speculative decode/serving pipeline: target
verify, feature injection, draft-block decode, lattice readback/host
sync + lattice walk, and cache/slot restore.**

Why this is the largest remaining deficit (numbers from
`bench/results/MUSE-PROFILE-2026-12-19.md`,
`bench/results/DRAFT-BENEFIT-2026-12-19.md`,
`bench/results/CAPACITY-ROLES-2026-12-19.md`):

- The measured real-chat shallow result is no-draft **4.52 ± 0.12 t/s** vs
  DFlash2 `n_max15` **10.49 ± 1.03 t/s** (**2.32×**; acceptance 0.435 =
  54/124, mean len 7.00, prompt 30.82 vs 13.29 t/s). That is
  **221.2 ms/output token** without draft vs **95.3 ms/output token** with
  DFlash, but **none of the 95.3 ms is attributed** to its stages today;
  lv3 only logs request prompt/eval times and accept counts.
- Source facts to verify at Tier0: `common_speculative_impl_draft_dflash::process()`
  runs `llama_process(ctx_dft, DECODE, batch_inject)` per `n_ubatch` chunk for
  the 5 draft layers (fc/norm, wk/wv, RoPE, cpy_kv) using the target layer
  inputs at layers `[2,14,26,38,50]` and the device feature buffer
  (`LLAMA_DFLASH_DEV` default on); `draft()` runs a 16-token draft block and
  `llama_get_embeddings_nextn(ctx_dft)` synchronizes the draft context and
  copies the packed lattice (**expected 425,984 B = 416.0 KiB = 426.0 kB**
  per block: 6656 F32 × 16 rows × 1 block; verify exact buffer/copy at
  Tier0), followed by the host lattice/selector walk.
- The depth ceiling matters: no-draft Muse decode is 5.34/5.25/5.00 t/s at
  d0/16K/64K and only **~3.8 t/s projected** at d384K; DFlash2 benefit is
  unmeasured at depth, while 384K production leaves only **714.2 MiB peak
  GTT headroom** (`22,174.0 MiB` peak). Verify rounds use the target's small-Q
  attention path at long KV, so the stage split may reverse with depth.
- Also open: cache/slot restore with DFlash state. llama-server has
  checkpoint + draft state save/restore paths, but no Muse slot file has been
  exercised; restore correctness/bytes/time and GTT behaviour are unmeasured.
- This is the highest-priority lever because DFlash is the only measured
  Muse serving gain (2.32×) and every cache/pipeline change is forbidden
  without measured stage share, real trace/e2e and exact quality. The
  remaining shallow prefill lever (`q4-mulmat-ubatch`) is already known from
  the profile (Q4_K MMQ 89.8% at d0, 18.1 s/batch, 61.4% at d64K) and is the
  next target if this profile is a no-go.

## Prior art

Checked at planning time via GitHub API (`ggml-org/llama.cpp` open PRs/issues,
search `dflash`, `draft-dflash2`, `speculative`, slot/checkpoint), the
`halo-box/strix-llama.cpp` README, and the measured baselines above. No
merged commit in baseline `d830ee1d3` is claimed to fix DFlash pipeline
stages; `git merge-base --is-ancestor` must be checked at Tier0 before
citing any merged item.

| ref | what it does / measured result | decision for this iteration |
|---|---|---|
| [#30196](https://github.com/ggml-org/llama.cpp/pull/30196) (open, draft) | Reuse prepared batch outputs / one synchronization across sampling and spec deck; **DFlash +2.89%** (Nemotron NVFP4), **+7.19%** (Llama-3.1-8B DFlash BF16), DSpark +4.07%, MTP +2.6% on RTX PRO 6000 | Direct prior art for the **lattice readback/host sync** stage. Do not adopt blindly; if that stage is material at gfx1152, test this PR's mechanism as a separate arm next iteration with exact output/KLD gate. |
| [#33379](https://github.com/ggml-org/llama.cpp/pull/33379) (open) | Server spec sampler snapshot/checkpoint restore fix, skips ~1.8 MB sampler clone per verification; **DFlash2 +2.2% temp0.6 / +2.9% temp1.0** on RTX 5090, +1.3% on RTX PRO 6000; 0 restores in 6486 verifications, 576/768 output pairs identical | Potential **server checkpoint/restore host overhead** candidate if our probe shows sampler/checkpoint clone in decode; not adopted before profile; requires token-identical outputs. |
| [#34109](https://github.com/ggml-org/llama.cpp/issues/34109) (open feature request) | Adaptive draft length for DFlash family; M5 Pro Qwen4 DFlash2 prose at n_max7 45 t/s vs 58 no-draft (227/1981 accepted, mean 1.8); proposed adaptive 62.4 prose / 83.5 code; `LLAMA_DFLASH_ADAPTIVE=0`; strix README advertises `--spec-draft-adaptive` | Different mechanism (draft-length policy, not cache/pipeline). Record as possible follow-up only if stage data shows round cost × rejections dominate; not in this iteration's matrix. |
| [#33537](https://github.com/ggml-org/llama.cpp/pull/33537) (open) | DFlash/DFlash2 compute-buffer reserve bloat: 599.08 → 83.01 MiB at np1 (-86.1%), output-slicing in DFlash graph; identical outputs/acceptance on Qwen3-4B Jetson | Memory/capacity prior art relevant to our **714 MiB** 384K headroom; not a speed-stage fix, and changes reserve/graph shapes → needs exact gate. Record as capacity candidate if probe shows draft compute buffer dominates. |
| [#35189](https://github.com/ggml-org/llama.cpp/pull/35189) (open) | Fit/measure paired DFlash draft contexts; draft compute buffers **764 MiB at ub512 vs ~8100 MiB at ub8192**; keeps draft ubatch 512 | Informs why 384K fit is hand-sized; not a cache/pipeline patch. Verify our draft context ubatch/buffer at Tier0. |
| [#35226](https://github.com/ggml-org/llama.cpp/pull/35226) (open) | DFlash feature device check must use draft devices; on multi-GPU tensor split old check copied **260 MiB** feature rows per verify; device path fixes 13.8→52.6 t/s on 2-GPU | Not our single gfx1152 device, but pins the failure mode: if feature fallback is host copies, cost is huge. Tier0 must confirm log `DFlash target features via device buffer`; a shallow `LLAMA_DFLASH_DEV=0` control only if needed. |
| [#34208](https://github.com/ggml-org/llama.cpp/issues/34208) (open) | DFlash draft attached: prefill **28–30% slower** on CUDA when 320 MiB feature buffer OOMs and falls back to host copies; 5,916 ms host gather vs 1,727 ms draft process on 9,168-token prefill | Confirms host-fallback prefill cost; our device-buffer path must be verified not to fall back. Not adopted. |
| [#34087](https://github.com/ggml-org/llama.cpp/pull/34087) (open) | Server prompt context checkpoints during prefill + DFlash process row ranges so target/draft/spec state save at same position; DGX Spark prompt +41% | Relevant to **slot/checkpoint restore** design; not adopting. Our slot test must verify draft/spec state is restored, not just target KV. |
| [#35041](https://github.com/ggml-org/llama.cpp/pull/35041) (open) | Pad GQA6 to 8 cols for RDNA3.5 small batches at ≥32K; unrelated GQA6, not Muse target GQA16/draft GQA4 | Not an arm. |
| `halo-box/strix-llama.cpp` README | Carries `--spec-draft-adaptive`, speculative checkpoints on device, Vulkan batched matvec chunking for spec verify | No DFlash2 pipeline breakdown; different backend/model class. Not ported; device checkpoint idea is prior art for slot handling. |

Why any homegrown probe is justified: existing lv4 stats only total
`t_begin/t_draft/t_accept` per implementation cumulatively; they cannot split
feature injection (`process()`) from target verify, nor draft-block decode from
lattice sync/readback/host walk, and rocprofv3 traces cannot be run at >16K
depth. A temporary default-off host timer probe plus a small `run.py server`
harness extension is the minimum reproducible instrument; no kernel change.

## Change

**No production kernel/patch change in this iter.** The change is:

### A. Harness extension (repo `bench/` only; final deliverable is evidence)

Extend `bench/run.py server` (or add one parser tool `bench/tools/server_profile.py`
called by it) minimally and reversibly:

1. **`--trace`**: wrap the private llama-server in
   `rocprofv3 --kernel-trace -f csv -o <run_dir>/server-trace -- <server argv>`
   in the container runtime (same as `run.py p`), keep `--gtt-trace`/`--lv`.
   Guard: estimate prompt+tg tokens (chars / `SERVER_CPT` plus template
   margin) and **refuse trace > 16384 tokens unless `--allow-deep-trace`**;
   `--trace` is for shallow kernel attribution only. Do **not** trace long
   fills (64K trace previously crashed host). Parser cuts request/target graph
   windows using the target `softcap_f32` marker (verify at Tier0) and labels
   target-graph vs draft/injection kernels; it emits
   `server-trace-<shape>.txt` and must reconcile kernel totals with source
   timers before being trusted. Deadline guard `--reps 1 --tg 32` for the
   traced arm; traced throughput is never e2e evidence.

2. **`--spec-profile` / log parsing**: parse lv4
   `common_speculative_print_stats` lines and the probe's
   `DFLASH_PROFILE ...` key=value line(s) from the server log into
   `spec-profile-<shape>.json` and a summary path. For deep 384K runs use
   `-lv 3` plus probe INFO lines (avoid lv4 per-ubatch log volume); shallow
   uses `-lv 4`.

3. **`--slot-dir DIR` + `--slot-cycle NAME`**: forward
   `--slot-save-path DIR`; drive the documented server slot endpoints
   `POST /slots/{id}?action=save|restore|erase` with JSON
   `{"filename": "..."}` (confirm exact route/body against d830ee1d3 source at
   Tier0), measure save/restore/erase wall ms, file bytes, GTT before/peak/tail
   (reuse `--gtt-trace`), and response digest (`return_tokens:true` token IDs
   if supported, else SHA-256 of `content`), `cache_n`, `prompt_n`, `draft_n`,
   `draft_n_accepted`. For a chat slot test: request 1 from `--prompts-file
   --chat`, record assistant content; build continuation = messages + assistant
   + prompts-file[1], capture live continuation as control; then save, erase,
   restore, replay the same continuation and require the same digest/counters;
   repeat a second save/erase/restore cycle; attempt restore of a
   missing/truncated/wrong-config slot file and require clean HTTP error,
   server still healthy. Write `slot-<NAME>.json` and add to summary note.

4. **`--depth-prompt N --prompt-source FILE`**: for the conditional deep arm,
   build a deterministic chat prompt from a fixed source text
   (`bench/results/corpus-large.txt` or `bench/server_prompts.json`), use the
   server `/tokenize` endpoint (or an exact tokenizer-equivalent helper) to
   size the text so actual `prompt_n` is within a declared near-target band
   and leaves ≥ `--tg` + margin below `--ctx`; record actual `prompt_n` and
   refuse if `prompt_n + tg > ctx`. Do not call it 384K if actual prompt_n is
   materially below the band; report exact `prompt_n`.

### B. Temporary default-off source instrumentation probe (justified, host-only)

Existing lv4 + trace is insufficient: lv4 lacks per-stage/per-request wall
(no `process()` timer, no injection vs verify split, no draft-block vs
`llama_get_embeddings_nextn` sync/copy vs host lattice walk split), and trace
cannot be used at 384K. Therefore build a **temporary, default-off, host-only
timing probe** in an iteration worktree
`$BENCH_SRC/llama-iter30` (branch `iter30-dflash-profile`, created from
`/var/home/fine/gitclones/igpu-build` HEAD `d830ee1d3`; baseline untouched):

- `common/speculative.cpp` (DFlash impl only):
  - time `process()` split into feature/batch preparation + device/host copy
    accounting + `llama_process(ctx_dft, DECODE, batch_inject)`; count calls,
    tokens, feature buffer bytes, and record whether device path was used;
  - time `draft()` split into draft-block `llama_process` call(s), the
    `llama_get_embeddings_nextn(ctx_dft)` call (which contains
    `ctx->synchronize()` + lattice copy; record exact bytes copied), and the
    host lattice/selector/sampling walk outside those calls;
  - time `accept()`/`get_state`/`set_state` and bytes; keep existing
    `t_begin/t_draft/t_accept` counters as cross-check.
- `tools/server/server-context.cpp`: one timer around target
  `llama_decode`/process calls, labeled `phase=prompt` vs `phase=decode`
  (verify rounds), plus request total; count verify tokens, draft blocks,
  draft tokens, accepted tokens, rounds, and target layer-input extraction
  (set_rows copies to feature buffer) within target graph. No extra
  synchronize/barrier/launch inserted; only `steady_clock` around existing
  call sites. Emit one compact `DFLASH_PROFILE req=... phase=...` line per
  request at INFO only when enabled.
- Gate: env `LLAMA_DFLASH_PROFILE` default unset/0; invalid warns once and
  behaves off; no env → no timers/logs/behavior change. No CUDA/Vulkan/shader/
  ggml/CMake kernel files touched. Probe is removed after profiling and is not
  a production patch.

**Build/correctness gate for touching source:** canonical dual build in
`steambox`; verify 174/174 CUDA objects metadata/`.text` unchanged and only
host `.so` differs; `run.py k` same-binary baseline vs probe-off/on at
`-c 512 --chunks 4 --ub 512` q8_0/q8_0 must meet control floor (mean 0.000000,
max ≤4.3e-5, top-p 100%, identical PPL); `run.py ppl --ctx 12288 --ub 1
--chunks 1` identical; deterministic greedy server chat token/content digest
identical baseline vs probe-off vs probe-on and probe overhead must be <1% on
a short control (if timing instrumentation moves e2e/token counts more than
noise, reject probe and simplify). If any numeric/output difference appears,
reject probe and replan. Do not modify `main` or baseline binaries.

## Expected gain

This iteration measures shares; no speed is claimed yet. Arithmetic used to
turn a measured share `s` of DFlash decode wall (or prompt wall) into the
e2e ceiling, with `f` the fraction of that stage removed by a future exact
change:

- decode speedup = `1 / (1 - s·f)`, e2e gain = `(1/(1-s·f) - 1) × 100%`.
  Anchors: shallow DFlash `10.49 t/s` = **95.3 ms/output token**; no-draft
  `4.52 t/s` = 221.2 ms/token; d64K no-draft `5.00 t/s` = 200.0 ms/token;
  projected d384K no-draft **~3.8 t/s** (projection, not measured).

| stage share `s` of decode wall | remove 50% (`f=.5`) | remove 100% (`f=1`) |
|---:|---:|---:|
| 5% | +2.6% | +5.3% |
| 10% | +5.3% | +11.1% |
| 20% | +11.1% | +25.0% |
| 40% | +25.0% | +66.7% |

- Prompt phase: at d64K measured `pp2048` 29.48 s/batch (`69.33 t/s`,
  flash 9.94 s = 33.7%, Q4_K MMQ 18.11 s = 61.4%); d384K projection
  ~74.5 s/batch (~27.5 t/s, flash ~74%). If measured injection share of
  prefill is `j`, removing `f` gives `(1/(1-jf) - 1)×100%` prefill gain; the
  384K fill is roughly a **150–160 min** integral from the measured depth
  slope (~2.5 h), explicitly a projection/estimate, not a measurement.
- Lattice readback naive bandwidth arithmetic: 425,984 B/round; if mean
  7.00 tokens/round and 10.49 t/s, ~1.50 rounds/s → only ~0.64 MB/s, so raw
  copy bandwidth is likely small; the candidate cost is the per-round
  host-device sync latency and host lattice walk, not bytes. The profile
  must show ms/round before any cache change.
- Minimal detectable: with §Accept speed bar ≥+2% e2e, a stage must have
  ≥10% share and allow ≥20% removal (2% = 10%×20%), or ≥5% share with ≥40%
  removal; this plan pre-registers a materiality bar below.

## Test matrix

All runs: **tester subagent only**, `bench/run.py` only, `gpu-first`
(`tuned-adm active` = `gpu-first`, platform_profile `performance`), 27G
`MemoryMax`, no build/CPU-heavy jobs, no `BENCH_ALLOW_BUSY`, no stale GPU
process; record binary SHA, rc, sclk, GTT (`--gtt-trace`), prompts/source,
raw under `$BENCH_ROOT/results/runs/iter30-*`. Fixed model/draft/config:
`Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf`, Q4 mmproj
(`mmproj-Muse-Glimmer-1.5-30B-Q4_K_M.gguf`), `dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf`,
`--spec-type draft-dflash2`, q8_0/q8_0 KV, `-np 1 -c 393216 -b 2048 -ub 512
-fa on -lm mmap -lzm on -ot per_layer_token_embd=CPU`, env
`GGML_CUDA_MMVQ_FQ=2 LLAMA_IDX_K_RAW=1`, temp 0 / top_k 1 / seed 1 /
ignore_eos / `--prompts-file bench/server_prompts.json --chat`, tg 64 (or
128 for stage sampling), reps 3. Verify server log says `n_ctx_slot=393216`,
no context warning, `DFlash target features via device buffer`.

**Tier 0 — worktree/source/build/precondition (no GPU timing):**
confirm `d830ee1d3`; read exact DFlash process/draft/read-nextn/slot
save-load code; confirm lattice copy size/count and whether `LLAMA_DFLASH_DEV`
is active; verify `--slot-save-path`/HTTP slot actions and `/tokenize`
availability at d830ee1d3; verify baseline reference numbers; build probe
worktree dual; object diff 174/174 equal; probe correctness/KLD/PPL gates and
greedy identity; validate `run.py server --trace` guard/parser against a short
dry run (no deep trace).

**Tier 1 — shallow (`d0`, short real-chat prompt, ctx 393216):**
- Arms: no-draft (`--spec-type none`), DFlash `n_max7`, DFlash `n_max15`;
  order interleaved `no,d7,d15,d15,d7,no` (one rep per order block or
  3 reps each; if near bar add pair). `--spec-profile` on all; lv4.
- Traced attribution arm: DFlash15 and no-draft with `--trace --reps 1
  --tg 32`, short prompt, `-lv 4`; use only kernel/stage mechanism, not e2e.
- Slot smoke at shallow: DFlash15 two save/erase/restore cycles + live
  continuation control; one no-draft slot cycle for file-size/behaviour
  control; bad/missing/truncated slot restore rejection; measure ms/bytes/
  GTT/digest/acceptance/cache_n. If injection host fallback appears, add one
  diagnostic `LLAMA_DFLASH_DEV=0` shallow arm (not production) to quantify
  it; otherwise omit.
- KLD/PPL harness probe gate (Tier0/Tier1): `run.py k --ctx 512 --chunks 4
  --ub 512` baseline vs probe-off/on q8_0/q8_0; `run.py ppl --ctx 12288
  --ub 1 --chunks 1`; plus greedy chat digest.

**Tier 2 — deep arm `d64K` (measured, affordable ~13–15 min fill/request):**
- Long prompt sized to ~65,504 tokens with `--depth-prompt` (actual
  `prompt_n` reported; leaves tg headroom), chat template, DFlash15 `tg64`,
  `--spec-profile`, `--gtt-trace`, `-lv 3`; one slot save/erase/restore cycle
  after generation; repeat request once on restored slot if feasible
  (no second fill). No trace (deep trace forbidden).
- Optional same-binary no-draft d64K control only if budget allows (second
  ~13–15 min fill); otherwise compare DFlash stage shares and use the
  existing measured MUSE-PROFILE d64K decode baseline (5.00 t/s) as anchor,
  clearly labeled different run; do not call it paired e2e.

**Tier 3 — conditional near-384K arm (only with explicit dedicated-session
budget):**
- Preconditions: Tiers 1–2 complete and consistent; owner/tester approves
  ≥3.5–4 h session (load + ~150–160 min estimated fill + decode + slot);
  disk space for a multi-GB slot file; no other jobs; GTT/d64K headroom
  healthy. If not met, **stop and label 384K unmeasured**; report projected
  numbers only as projections (from MUSE-PROFILE), never as measurements.
- If run: `--depth-prompt` target near-full (`prompt_n` in declared band
  leaving ≥tg below 393,216), DFlash15 `tg64`, `--spec-profile`,
  `--gtt-trace`, `-lv 3`; no trace; one slot save/erase/restore if disk/time
  permit. Report exact `prompt_n`, acceptance, round count, stage shares,
  sclk/GTT, and whether any run failed/OOM/timeout (stop; no partial claim).
- No-draft near-384K is **not** run by default (would require a second
  ~2.5 h fill); only with separate explicit approval. Do not claim measured
  deep no-draft speedup.

**Reference/controls:** same-binary gate-0/off/probe-off controls; absolute
anchors from `MUSE-PROFILE-2026-12-19.md` (d0/d16K/d64K), `DRAFT-BENEFIT-2026-12-19.md`
(4.52 vs 10.49) and `CAPACITY-ROLES-2026-12-19.md` (384K GTT peak 22,174 MiB,
714 MiB headroom). Stage table columns: phase (prompt/decode), depth, arm,
n_rounds/calls/tokens, target verify ms, injection ms, draft block ms,
lattice readback+sync ms, host lattice walk ms, accept/other ms, residual,
sum/total, per-round and per-output-token ms, share %, acceptance, sclk,
GTT. Stage sums must reconcile to total wall within ±5% or residual itemized;
cross-check with lv4 cumulative `n_calls/n_tokens/t_draft/t_accept` and trace
kernel counts.

## Accept criteria

**For this profiling iteration (deliverable is evidence, not a production
patch):**
1. Probe/harness build gate: canonical dual build rc0; only host files
   changed, 174/174 device objects metadata/`.text` unchanged; default-off
   `LLAMA_DFLASH_PROFILE` no-op; same-binary KLD/PPL control floor plus
   greedy output identity off/on; probe overhead <1% control; `uvx ruff check
   bench` and `ruff format bench` pass for harness changes.
2. Measurement validity: every GPU arm via `run.py server` under gpu-first/
   27G/no busy; raw logs/JSON/trace kept; stage counts match lv4/trace;
   shallow, d64K measured; 384K either measured with exact prompt_n or
   explicitly marked unmeasured/projected; slot protocol verifies restored
   digest/acceptance/counters, file bytes, ms and GTT, and rejects bad slot
   files cleanly without server crash.
3. Materiality decision (pre-registered):
   - **Pursue a cache/pipeline follow-up only if** the named stage accounts
     for **≥10% of DFlash decode wall** (or ≥10% of prompt wall for a
     prompt-phase injection change) **and** a source-identified exact change
     removes **≥50%** of that stage (or ≥5% share with ≥40% removal), giving
     **≥3–5% e2e projection** by the table above, at a depth/shape that is
     reproducibly measured (not only a projection); and the mechanism is not
     already fixed by a merged baseline commit. Then plan that exact change
     with the full gate below; where an open prior-art PR matches (#30196
     sync, #33379 sampler/checkpoint, #33537 reserve), test that PR's
     mechanism/arm first instead of homegrowing.
   - **No-go/reject** if all stage shares are below threshold, or target
     verify/target model dominates and DFlash overhead is already <3%
     addressable e2e, or slot restore is already correct/fast and no
     capacity ≥100 MB return exists. Record no source change; do not patch.
   - **Slot bug/regression** (digest mismatch, acceptance loss, stale/leak
     after restore, GTT growth >100 MiB across cycles) is reported as a
     finding and gets its own bug/plan; it is not silently folded into a
     performance patch.
4. **Gate required for any follow-up patch (pre-registered):** generic
   mechanism (no Muse shape/model hardcoding); canonical dual build;
   default-off env gate if probe/optional; static object/codegen equality
   where applicable; bit-exactness or target KLD/PPL at the path control:
   `run.py k` at `-c 512 --chunks 4 --ub 512` and `-c 4096 --chunks 1 --ub 512`
   q8_0/q8_0 (same KV fixed) plus decode PPL `--ctx 12288 --ub 1 --chunks 1`
   must meet control floor (mean 0.000000, max ≤4.3e-5, top-p 100%, PPL
   identical) for target-math changes; draft/cache pipeline changes require
   token/content-identical greedy outputs and identical draft/acceptance
   counters across prompts and save/restore, and byte/exact draft state where
   applicable; if target batch verification composition changes, the
   re-batching floor applies pre-registered only if exact arithmetic is
   preserved (else reject); speed bar ≥+2% e2e at claimed depth both
   interleaved directions, no >1% regression at other measured depths; real
   trace confirms stage/kernel/bytes change; no GTT/headroom regression; any
   below-bar exception only under `TUNING-ROLES.md` §What counts as an accept
   (bit-exact + strictly removes work/bytes + capacity ≥100 MB or explicit
   pre-registered conditions). No approximate/skipped-work shortcut.

## Risks and what would prove the plan wrong

- **Async timing attribution:** `llama_process` may return before GPU
  completion; host timers can charge draft/injection work to the next
  synchronizing phase (`llama_get_embeddings_nextn`). The probe must not add
  extra syncs; use source boundaries plus trace kernel intervals at shallow
  to bracket async work; report residual. If stage sums do not reconcile or
  trace disagrees >5%, stop and fix instrument before deciding.
- **Probe perturbation:** per-call timers/lv4 IPC/logging can distort,
  especially at long fill; measure off/on control, log per-request only, use
  `-lv 3` at deep; reject probe if >1% e2e shift.
- **384K infeasible/OOM/thermal:** fill is ~150–160 min estimated (not
  measured), GTT headroom only 714 MiB at peak; extra probe/slot memory,
  mmproj load, long thermal soak (clock drift ~2–3%, throttling ~5%) can
  OOM or bias. No deep trace (crashes host); slot file multi-GB/disk/page
  cache; 27G guard/no other jobs. Conditional Tier3 with explicit session
  budget; if not run, label unmeasured and do not quote projections as
  measured.
- **Slot stale/format:** slot from different ctx/KV/draft config, truncated
  file, page-cache write, or missing draft/spec state can restore wrong
  state; test bad files, two cycles, GTT, digest/acceptance; if restore
  rejects valid file or leaks memory, report as bug.
- **Acceptance/synthetic prompt bias:** long prompt corpus may have different
  acceptance than real chat; report stage shares separately from acceptance;
  use real-chat prompts for shallow and slot digest, corpus only for deep
  performance context, and never compare acceptance across different prompt
  types as if equal.
- **Trace flakiness:** rocprofv3 per-call times drift up to ~1.8× across
  runs and add overhead; use trace only for kernel symbol/class attribution,
  e2e from untraced `run.py server`; check parser alignment/empty trace.
- **Busy package/clock:** any build/compiler/quantizer/other llama process
  invalidates runs; `run.py` busy guard is mandatory, no
  `BENCH_ALLOW_BUSY`; record sclk and reject anomalous runs.
- **What proves the plan wrong:** measured stages reconcile and show target
  verify (or target model math) dominates while injection/draft/readback/
  lattice-walk are all <~5–10% with no exact ≥3% e2e saving; or the DFlash
  win turns out to be already limited by target verify at depth with no
  cache/pipeline lever; or slot restore is already exact/fast and no
  capacity lever; then the hypothesis of a material DFlash pipeline/cache
  lever is falsified and the next target should be planned without reopening
  DFlash kernels/cache. Also wrong if probe/harness cannot produce
  reconcilable stage shares after one fix cycle.

## Next if it fails

- **If DFlash pipeline is not material** (all stages below threshold /
  target verify dominates / no exact ≥3% e2e): record no-go evidence and
  re-rank per `bench/HANDOFF.md`/`CHECKLIST.md`: next shallow mechanism
  **`q4-mulmat-ubatch`** (Q4_K MMQ is 89.8% of measured d0 prefill and flat
  18.1 s/batch / 61.4% at d64K; scheduling/L2/ubatch sweep, not spills),
  then open medium `gate-on-kld-table`, `next-igpu-release` and
  `muse-image-384k-smoke`; do not reopen rejected D128 prefill width/tile
  family or conversion/`quantize_q8_1`/cache-hint levers without new trace.
- **If a specific stage is material:** plan a separate iteration adopting
  the matching prior-art mechanism first (e.g. #30196 single-sync/output reuse
  for readback/sync; #33379 sampler snapshot/checkpoint restore if host
  overhead; #33537 reserve buffer if capacity ≥100 MB; #34109 adaptive draft
  length if round rejection cost dominates), with the full speed/KLD/e2e gate
  above; do not homegrow without a measured margin over that PR.
- **If 384K was skipped:** keep the next shallow/depth target as above and
  schedule 384K DFlash as an explicit dedicated long-session item only when
  the shallow/d64K stage data justify the ~2.5 h fill; never quote projected
  384K as measured.
- **If slot restore fails/mismatches:** open a focused slot/restore
  correctness item with the captured `slot-*.json`, digest and GTT evidence;
  do not conflate it with speed tuning. Delete iteration worktree/branch
  after extracting probe findings; retain raw runs.

## Tier-0 amendment — 2026-12-20 03:05 IST (master planner)

Evidence-driven amendment after tester Tier-0 preconditions, before further GPU
work:

- First KLD attempt on the default Qwen4 model (`run.py k iter30-t0-kld-base`)
  exited SIGABRT with `ROCm error: out of memory` after ~7 min (`kld-base.log`,
  GTT ~19.6 GB, partial 8 KiB logits file); Qwen4 does not fit the 27G/GTT
  guard with full-vocab logits. This was a model-selection precondition
  failure, not a probe failure. KLD was rerun on the established
  `Gemma4-26B-A4B-QAT-Q4_K_XL.gguf` baseline-control model and passed:
  baseline vs candidate (probe off), baseline vs candidate (probe on), and
  same-binary candidate probe off vs on all gave mean KLD **-0.000000**, max
  **0.000038**, 99.9% **0.000038**, top-p **100%**, PPL **2409.2726** on both
  arms; base logits 534,790,132 B.
- The planned `run.py ppl --ctx 12288 --ub 1 --chunks 1` on Gemma
  (`iter30-t0-gemma-ppl-off`) was killed by the kernel OOM killer at ~7.5 min
  (inner rc=-9; log ends at `calculating perplexity over 1 chunks`; GTT
  14.3 GB; systemd user services including llama-swap were OOM-killed and
  auto-restarted). This is the documented stock full-vocab logits reserve
  trap (`n_ctx * n_vocab * 4` ≈ 12.9 GB host for 262k vocab at 12,288, plus
  model GTT and desktop RAM). No probe output was produced. The 12,288-token
  stock decode PPL is therefore marked **unsafe/unmeasured** on this host
  until the streaming perplexity tool kernel is used; do not quote it.
- **Substitute decode-path probe control (pre-registered here):** run the same
  decode-shape `--ub 1 --chunks 1` PPL test at the safe stock cap
  `--ctx 4096` on the small active `GemmaE4B` text model
  (`/var/home/fine/gitclones/llama.cpp/models/gemma-4-E4B-it-qat-UD-Q4_K_XL.gguf`,
  4.2 GB; full-vocab reserve ≈4.3 GB; fits), candidate binary probe off vs on,
  q8_0/q8_0, gates fixed. Require identical printed PPL (full digits) and
  no OOM; this verifies the decode-only `n_tokens==1` shape safely. The 12K
  check is recorded as failed precondition/omitted, not silently replaced in
  any production KLD claim.

All other Tier-0/Tier-1 controls (greedy server identity/overhead, shallow
slot smoke, shallow trace dry run, invalid-env warn-once, shallow interleaved
arms, d64K deep arm) remain as planned.

