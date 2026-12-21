# TUNING-PLAN — iter36

Status: **planned; no code built, no GPU/benchmark run by planner.**
Active checklist item `dflash2-fullblock-verify-truncation` (high). Narrowed
mechanism: iterate on the iter34 failure mode — keep DFlash2's trained
full-block draft geometry for the forward/lattice, and truncate only the
returned draft prefix before target verification. Worktree:
`/var/home/fine/llama-swap/bench/direct/src/llama-iter36`, branch
`iter36-dflash2-fullblock-verify`, base `d830ee1d3` (upstream `075e6c75d9` +
6 patches, build13526). Baseline worktree `/var/home/fine/gitclones/igpu-build`
and build `/var/home/fine/gitclones/llama-cpp-860M/build-igpu/bin` stay
untouched. The `tester` subagent is the only GPU owner and runs only
`bench/run.py`; scratch is `/tmp/opencode/iter36*`, raw runs go to
`$BENCH_ROOT/results/runs/iter36-*`. Do not edit code, checklist, verdict or
evidence in this planning step.

## Target

**Muse Glimmer 1.5 30B Q4_K_XL + DFlash2 Q4_K_M deep d64K decode, and the
DFlash2 full-block/verify-width coupling.**

This is the largest remaining actionable deficit from iter34 because iter34
measured a **−5.135 %** deep-decode regression from adaptive draft width and
isolated the likely cause, not merely a policy miss:

- iter34 fixed `n_max=15` deep d64K (`iter34-s0-fixed15-d64k`): prompt_n
  65503, `predicted_ms=10500.728`, **5.99958 t/s**, 22 rounds, draft_n 306
  (13.909/round), accepted 40, mean len 2.82, lv4 `acc_rate_per_pos`
  `[0.818, 0.455, 0.364, 0.182]`; digest
  `2e2f13fc45c4be4bee74d4842962da4c664086f3dd112c88bfb4c65f03cb722f`.
- iter34 fixed `n_max=5` deep d64K: `predicted_ms=10528.832`, 5.98357 t/s
  (−0.27 %, within noise), draft_n 128, accepted 36, mean len 2.38, lv4
  `[0.692, 0.346, 0.269, 0.038, 0.038]`; **same digest** but acceptance and
  block predictions changed (the shrink signature). Stage 0 d16K fixed5 was
  +12.4 % at accepted 40, so the d64K loss is depth-specific and tied to the
  draft block geometry.
- iter34 adaptive ON deep d64K: **5.51723 vs 5.81588 t/s (−5.135 %, both
  directions negative)**, draft_n 306→194 (mean width 13.909→7.760), accepted
  40→37, rounds 22→25, per-round time 492.4→456.8 ms; lv4
  `[0.720, 0.440, 0.280, 0.040]` vs off
  `[0.818, 0.455, 0.364, 0.182]`. Per-round work fell but extra rounds and
  acceptance loss dominated. Iter34 explicitly left width/quality coupling as
  the cause and forbade tuning `alpha/floor/probe`.
- Source in the prepared worktree now confirms the coupling is real: DFlash2's
  draft batch token count is `n_block_tokens = n_draft + 1`
  (`common/speculative.cpp:1740-1745`), and `src/models/dflash2.cpp` derives
  the conv block size from `n_tokens / n_blocks` (`:61-70`, taps/padding
  `:94-103`) and the selector geometry from
  `tokens_per_block = n_tokens / n_blocks` with
  `block_size = min(tokens_per_block, hparams.dflash_block_size)` (`:137-138`,
  selector positions `:194-207`). Reducing `n_draft` therefore shrinks the
  block passed to both the conv and selector, changing the drafter's
  predictions. Keeping `n_block_tokens = block_size` (16 for Muse, 15 draft
  positions + anchor) while truncating only the returned prefix is the
  decoupling hypothesis.

The true deep headline is decode-phase `predicted_per_second` / `predicted_ms`
(the d64K request wall is ~98.6 % prompt); prompt `prompt_ms` is a guard. The
request-wall metric is not achievable for a 5 % decode win and is not used as
the deep bar.

## Prior art

Prior-art check at planning time used the links already gathered in
`bench/results/TUNING-PLAN-iter34.md`, the local read-only checkouts
(`$BENCH_SRC/llama-iter36`, `$BENCH_SRC/llama-strix`), and baseline source.
No raw `gh`/network query was run from this planner context; the implementer
must re-check symbols/lines in `llama-iter36` and use
`git merge-base --is-ancestor` before claiming any cited merge is present.

| ref | what it does / measured result | decision for this iteration |
|---|---|---|
| strix `--spec-draft-adaptive` — [`common/speculative.cpp` @0d74e79f](https://github.com/halo-box/strix-llama.cpp/blob/0d74e79f9a7c06806e15ae029ca9e3b841b21031/common/speculative.cpp), fields/EMA lines 204-273, `draft_width()` lines 1427-1467; local `$BENCH_SRC/llama-strix/common/speculative.cpp:1427-1467`, DFlash2 `draft()` `:1870-1960` | Per-sequence accepted-count EMA sizes the block width; applied to DFlash/DSpark/DFlash2. Its `draft_width()` comment (`:1428-1431`) claims a shorter block “does not save draft time … but it does shrink the target's verify batch”, yet DFlash2 `draft()` (`:1881-1886`) still sets `n_block_tokens = n_draft + 1` in the batch. So strix has the same geometry-shrink coupling as iter34; **no full-block decoupling**. No gfx1152 measurement. | Adopt only the **option/EMA/shared-width scaffold** already pre-registered in iter34; do **not** adopt strix's accepted-count sizing (equilibrium ~5, regresses shallow) and do **not** adopt its coupled `n_block_tokens`. Our decoupling fix exists because iter34 measured the coupled width at −5.135 % deep (accepted 40→37, rounds 22→25). |
| upstream [#34109](https://github.com/ggml-org/llama.cpp/issues/34109) (open feature request) | Adaptive DFlash-family draft length; no merged code. Comment by HamsterPark reports per-round length ≈ best fixed and equal to tuned `n_max + p_min`; another comment says adaptive rarely beats best static cap. | Confirms whole-block waste and that `p_min` is relevant prior art for **full-block forward + confidence truncation**. We use `--spec-draft-p-min` only as the Stage-0 no-build proxy; we do not duplicate an upstream adaptive implementation (none merged). |
| upstream [#33429](https://github.com/ggml-org/llama.cpp/pull/33429) (open) | Adaptive Node Selection (ANS): selects/prunes draft prefix **after** drafting using per-token confidences and calibrated cycle times; fixed `--spec-draft-n-max` base; needs calibration files and measured companions/regressions. | Closest post-draft pruning prior art, but it is a calibrated confidence/timing selector, not a host/common full-block geometry decoupling. Not ported as a whole; our mechanism is narrower and uses the existing DFlash2 lattice. Cited as the future direction if width selection, not geometry, remains the limit. |
| upstream [#35371](https://github.com/ggml-org/llama.cpp/pull/35371) (open, watchlist) | Remove redundant DFlash2 copies/repeats (strided views/broadcast) to cut temporary memory/traffic/launches; no benchmark in PR body. | Orthogonal draft-cost reduction; relevant only if full-block draft compute becomes the limiting cost after verify truncation. Not an arm this iteration; no measured evidence to adopt yet. |
| baseline `d830ee1d3` | No adaptive field/flag; DFlash2 `draft()` uses fixed `params.n_max` at `common/speculative.cpp:1740-1741` and full block loop at `:1789-1837`; DFlash2 has no `accept()` override (base no-op `:1413-1415`); wrapper truncates result to `dp.n_max` at `:3667-3676`; server sets `dp.n_max = slot.get_n_draft_max()` at `tools/server/server-context.cpp:4209-4219` / `:646-665`; `--spec-draft-p-min` (`LLAMA_ARG_SPEC_DRAFT_P_MIN`) exists and docs state DFlash2 truncates at first selector probability below P (`docs/speculative.md:100`). | Baseline has the full-block `p_min` proxy already, but no decoupled full-block geometry option and no adaptive verify-width policy. This is a new default-off mechanism, not a duplicate of a merged upstream change. |

## Stage -1 — source proof of the exact width/geometry flow (CPU, no GPU, ≤20 min)

**Question / hypothesis.** Confirm that (1) DFlash2 `n_block_tokens` currently
controls both the trained block/conv/selector geometry and the number of
returned draft positions, (2) `--spec-draft-p-min` is evaluated after the full
block forward/lattice and therefore is a valid no-build proxy for “full-block
forward, truncated returned prefix”, and (3) EMA/last_draft and server/wrapper
truncation semantics can be changed in host/common code only without changing
the verifier or server allocations.

**Cheapest decisive experiment (read source + existing raw logs; no build).**
Inspect `$BENCH_SRC/llama-iter36` and record exact anchors:

- `common/speculative.cpp:985-1416` DFlash base: `params` (`:986`), `block_size`
  read from `dflash.block_size` (`:1002`, `:1059-1069`), `block_size=16` default
  for Muse, `init()` clamps `n_max/n_min` to `block_size-1` (`:1095-1102`),
  `draft()` generic block loop (`:1331-1410`), `accept()` no-op (`:1413-1415`).
- `common/speculative.cpp:1688-1847` DFlash2: constructor `init(n_draft_max =
  block_size - 1)` (`:1703-1708`), `draft()` batch construction
  `n_draft = params.n_max; n_block_tokens = n_draft + 1` (`:1740-1745`),
  single `llama_process` (`:1753-1754`), lattice read (`:1771-1772`), lattice
  walk `for i=1..n_block_tokens-1` (`:1789-1837`), **`p_min` check at
  `:1797-1811`** computes softmax of selector scores at the chosen predecessor
  and breaks before pushing the result token; `sample` path
  (`:1812-1835`); `n_min` clear (`:1839-1844`); inherits no-op `accept()`.
  DFlash2 constructor `selector_top_k` from model metadata (`:1698`); Muse log
  shows `dflash.selector_top_k=16`, `block_size=16`, `n_max=15` in
  `iter34-t1-deep-off-a/server-*.log:216,394-395`.
- `common/common.h:350-359` `common_params_speculative_draft` has
  `n_max=3` default, `n_min=0`, `p_min=0.0`; no adaptive/full-block field.
- `common/arg.cpp:4312-4328` n-max/n-min options with
  `LLAMA_ARG_SPEC_DRAFT_N_MAX` / `..._N_MIN`; `:4379-4385` `--spec-draft-p-min`
  with `.set_env("LLAMA_ARG_SPEC_DRAFT_P_MIN")`. `bench/run.py` server only
  forwards `--spec-draft-n-max` (`bench/run.py:3944-3950`) but forwards
  arbitrary `--env K=V` (`:4861`), so `--env LLAMA_ARG_SPEC_DRAFT_P_MIN=...`
  is the no-harness-change way to set the proxy.
- `common/speculative.cpp:3622-3710` `common_speculative_draft`: iterates
  impls; wrapper truncates `result` and `result_q` to `dp.n_max` at
  `:3667-3676`; only sets `impl_last[seq]` if result non-empty (`:3685`); counts
  `n_gen_tokens += result.size()` (`:3688`). `common_speculative_accept`
  `:3712-3746` passes accepted-draft count `n_accepted` to `impl->accept(seq,
  n_accepted, false)` (`:3736`) and updates per-pos stats at `:3723-3734`.
- `tools/server/server-context.cpp:646-665` `get_n_draft_max()` returns
  context/remaining-token cap; `:4209-4219` fills `dp.n_max = n_draft_max`;
  `:4239` counts `slot.spec_draft.size()`; `:5336-5420` verifies exactly
  `slot.spec_draft` rows and calls `common_speculative_accept(spec, slot.id,
  accepted.size()-1)` at `:5418`; `:5354` asserts `spec_i_batch.size() ==
  n_draft + 1`. No server change is needed for a returned-prefix truncation;
  the wrapper's `dp.n_max` truncation remains a tail safety cap, and the impl
  must choose its effective width `min(policy/params.n_max, dp.n_max)` and
  record the actual returned size for EMA.
- `src/models/dflash2.cpp:53-116` `build_dflash2_conv`: `n_tokens` is
  `hidden->ne[1]`, `n_blocks = g.ubatch.n_seqs_unq`, `block_size = n_tokens /
  n_blocks` (`:61-70`), block reshape `:79`, taps `n_taps = min(kernel_size,
  block_size)` `:95`, left-padding view `:101-103`. `:120-213`
  `build_dflash2_selector`: `n_tokens = g.n_tokens`, `tokens_per_block =
  n_tokens / n_blocks`, `block_size = min(tokens_per_block,
  hparams.dflash_block_size)` `:137-138`; position-1 scoring `:194-200`, later
  positions `:201-207`, packed/lattice output `:209-212`. Both depend on the
  batch block width: reducing `n_draft` changes the conv/selector geometry and
  hence predictions.
- `src/models/dflash.cpp:35` reads `dflash.block_size` metadata; `:179-191`
  graph-node budget is already sized from block size/selector. Display metadata
  in `iter34` deep logs confirms Muse `block_size=16`, `selector_top_k=16`.

**Proof path.** Source confirms full trained geometry requires
`n_block_tokens = block_size` (16 = 15 draft positions + anchor for Muse;
`block_size` generic from metadata, no model hardcode), while returned prefix
can be cut to `params.n_max` or adaptive width without changing the draft
forward/lattice. `p_min` is applied only in the post-process lattice walk after
`llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch)` when
`n_block_tokens = n_max+1 = 16`; with `p_min=0` no early break. Therefore
`--spec-draft-n-max 15` + positive `p_min` is a valid full-block truncation
proxy, with the caveat that its stopping rule is confidence-based, not a fixed
width/EMA width.

**Pass/stop.** Pass if all source checks hold and the worktree can be changed
with host/common files only (no model/kernel/CMake/server changes needed).
Stop/re-plan if DFlash2 geometry cannot be fixed to `block_size` without model
shape changes, if `p_min` were checked before the forward, or if the full block
would exceed the draft context in the measured deep shape (Muse ctx393216,
prompt ~65503, block16 fits). No GPU/build in this stage.

## Stage 0 — cheap no-build full-block truncation proxy (baseline binary, ≤45 min GPU)

**Question / hypothesis.** On the existing baseline `llama-server` (no source
change, base `d830ee1d3`), does `--spec-draft-n-max 15` plus a positive
`--spec-draft-p-min` (full-block forward/lattice, confidence-truncated returned
prefix) remove verify rows while **preserving accepted tokens and greedy
output**, and is it not slower? This tests the lever before building the
candidate. `p_min` is a proxy for full-block truncation; it is not the adaptive
policy and its threshold is content-dependent.

### Stage 0a — d16K proxy screen (≤15 min, 4 runs)

Use the unchanged baseline binary
`BASE=/var/home/fine/gitclones/llama-cpp-860M/build-igpu/bin/llama-server`
(sha256 `3e67cae615cb7b991331d6967e2ebeb102845087ef7eacfa517b98651758f145`),
Muse model/mmproj/DFlash2 Q4_K_M, common flags identical to iter34 Stage 0
(`--spec-type draft-dflash2 --spec-draft-n-max 15 --np 1 --ctx 393216
--kv q8_0 --chat --ignore-eos --tg 64 --reps 1 --lv 4 --spec-profile
--gtt-trace --dev ROCm0 --env GGML_CUDA_MMVQ_FQ=2 --env LLAMA_IDX_K_RAW=1`),
depth `--depth-prompt 16384 --prompt-source bench/results/corpus-large.txt`.
Pre-registered `p_min` arms: **0, 0.25, 0.50, 0.75** (baseline plus three
spaced cutoffs; no ad-hoc sweep beyond these). Example commands:

```bash
COMMON=(--model "$MUSE" --mmproj "$MMPROJ" --draft-model "$DFLASH" \
  --spec-type draft-dflash2 --spec-draft-n-max 15 --np 1 --ctx 393216 --kv q8_0 \
  --chat --ignore-eos --tg 64 --reps 1 --lv 4 --spec-profile --gtt-trace \
  --dev ROCm0 --env GGML_CUDA_MMVQ_FQ=2 --env LLAMA_IDX_K_RAW=1 \
  --depth-prompt 16384 --prompt-source bench/results/corpus-large.txt)
for P in 0 0.25 0.50 0.75; do
  bench/run.py server "iter36-s0-pmin${P//./}-d16k" "$BASE" "${COMMON[@]}" \
    --env "LLAMA_ARG_SPEC_DRAFT_P_MIN=$P"
done
```

Verify server logs show `n_max=15, n_min=0, p_min=<P>`; lv4 captures
`gen_tokens/gen_drafts`, `acc_rate_per_pos`, `acc_tokens`, `draft_n`,
`draft_n_accepted`, digest, graph reuse/reallocs, GTT. Compare against the
known baseline iter34 Stage 0 (`iter34-s0-fixed15-d16k` 6.91248 t/s, accepted
40/40, digest `2e2f13fc...`) but use same-session arms for decisions.

**Stage 0a pass/stop (pre-registered).**
- **Pass to 0b** only if at least one `p_min` arm has: (a) greedy
  `message_sha256` identical to all arms/baseline, (b) mean drafted
  tokens/round (`gen_tokens/gen_drafts`) clearly below baseline's ~13.9
  (truncation occurred, preferably 5-12), (c) accepted tokens not collapsed
  (accepted ≥ baseline−1 and mean len not lower by a material amount; no
  double-digit acceptance loss like the iter34 shrink), and (d) decode
  `predicted_per_second` not negative beyond ~1 % (paired/back-to-back screen;
  choose the arm with the largest safe width reduction among qualifying arms).
- **Stop/re-rank** if every arm never truncates (mean width ~baseline), or the
  only truncating arms collapse drafts/acceptance or show negative decode
  >1 %, or any digest differs. If all arms produce zero drafts (p_min too high
  for first position) record and stop; do not invent new p_min values inside
  the iteration. Because `p_min` is confidence-based rather than fixed width,
  a destructive-only proxy means the cheap proof path did not establish a
  selective truncation lever; return to planner rather than building on
  speculation.

### Stage 0b — d64K decisive proxy (only if Stage 0a is not negative, ≤30 min, 2 runs)

Run baseline `p_min=0` and the qualifying `p_min` arm selected above at
`--depth-prompt 65504 --prompt-source bench/results/corpus-large.txt --chat
--ignore-eos --tg 64 --reps 1 --lv 4 --spec-profile --gtt-trace`, tags
`iter36-s0-pmin0-d64k` and `iter36-s0-pmin<X>-d64k`, same config/KV/gates.
Record actual `prompt_n` (must be 65503 in the ±131 band), digest, lv4
per-position rates/mean drafted/round, draft_n/accepted/rounds, GTT peak and
headroom, graph reuse/reallocs.

**Pass/stop.** Continue to Stage 1 only if the proxy arm preserves the deep
greedy digest `2e2f13fc...`, keeps accepted tokens/mean acceptance close to
baseline (not the fixed5/adaptive shrink signature; e.g. accepted does not drop
to ~36-37 with rounds rising) while reducing mean drafted/verify rows, and
decode is not slower by >1 % (positive or flat within noise). Stop/re-rank if
the deep digest differs, acceptance collapses as in iter34, decode is >1 %
slower, or no work was removed. This is a probe, not an acceptance block; no
second block is run at Stage 0.

## Stage 1 — candidate implementation (host/common only; build/static/Tier0)

Worktree `$BENCH_SRC/llama-iter36`, branch `iter36-dflash2-fullblock-verify`,
base `d830ee1d3`. **One mechanism, production candidate (not probe-only):**
DFlash2 computes the full trained block geometry for its draft forward/lattice
and truncates only the returned draft prefix to the configured/adaptive verify
width; the adaptive verify-width policy reuses iter34's steady-state constants
unchanged. Default-off host/common code only; no `ggml/`, model, shader, CMake,
server, harness or model/GGUF change. No model/layer/shape hardcoding; use the
existing `block_size` metadata member and configured bounds. No constants tuned
(`alpha=0.25`, `init=1.0`, `floor=0.10`, `probe=0.25` remain as iter34).

### Files and mechanism (verify final line numbers in the worktree)

1. **`common/common.h`** (struct `common_params_speculative_draft`, L350-359):
   add two default-off booleans:
   - `bool adaptive = false;` — reused iter34 per-position adaptive verify
     width policy (DFlash-family scaffold; DFlash2 is the measured target).
   - `bool full_block = false;` — compute DFlash2 draft forward/lattice with
     trained block geometry (`block_size` tokens) and truncate only the
     returned prefix; default off.
2. **`common/arg.cpp`** (near `--spec-draft-n-max` L4312-4328):
   - re-add `--spec-draft-adaptive` with `.set_env("LLAMA_ARG_SPEC_DRAFT_ADAPTIVE")`
     (help: size each DFlash-family draft block from per-position measured
     acceptance rather than always drafting `--spec-draft-n-max`; default
     false), exactly as iter34.
   - add `--spec-draft-full-block` with
     `.set_env("LLAMA_ARG_SPEC_DRAFT_FULL_BLOCK")` (help: DFlash2 block drafter
     computes the full trained block geometry and truncates the returned draft
     prefix before target verification; default false; only DFlash2).
   Both use existing truthy env parsing; unset/0 leaves baseline behavior.
3. **`common/speculative.cpp`**:
   - **DFlash base (L985-1416):** port the iter34 adaptive scaffold exactly
     (reference preserved diff `/tmp/opencode/iter34.diff`, sha256
     `6f8abf1159b7a419b50e582a1f8072ef7b4b86bca811f0d95a0b1aafae618953`;
     adapt to base anchors): per-sequence `acc_pos_rate`, `last_draft`,
     `adaptive_n`, constants `alpha=0.25`, `init=1.0`, `floor=0.10`,
     `probe=0.25`; `begin()` reset; `accept(seq,n_accepted,is_other)` ignores
     `is_other`, clamps `a=min(n_accepted,last_draft)` and updates positions
     `[0,last_draft)` (probe `last_draft` only on full accept and while
     `<n_cfg`); `adaptive_width()` longest leading prefix with rate>=floor,
     clamped to `[max(1,n_min), n_max]`; `draft_width(dparams)` shared batch
     max width and no-drafting=0. Log the adaptive INFO line only when enabled;
     warn once if requested on non-DFlash-family. **Change from iter34 for this
     mechanism:** `last_draft[seq]` is set to the **actual verified/returned
     draft-prefix length** (`result.size()` after policy width, p_min early
     stop, n_min clearing, and effective `dp.n_max` cap), not the nominal
     shared width or full block geometry. Clear it at the start of each
     draft attempt; if result is empty/cleared set 0. Never update EMA for
     positions not actually returned/verified (fixes iter34 verdict finding 4).
   - **DFlash2 `draft()` (L1720-1846):**
     - compute the requested verify prefix width for each drafting seq from
       the shared adaptive width when `adaptive` is on, else `params.n_max`;
       clamp to configured `[max(1,n_min), params.n_max]` and to
       `block_size-1`; apply the per-slot cap `dp.n_max` when positive
       (server tail/context cap) to get the effective returned width. Shared
       batch policy width remains max across drafting sequences as iter34; the
       full-block geometry is identical for all sequences so shape assertions
       are preserved.
     - **Geometry:** when `full_block` is on, add **`block_size` tokens** per
       drafting sequence (`i=0..block_size-1`: anchor `dp.id_last` then
       `mask_token_id`), independent of the returned verify width, and keep
       `n_block[seq_id] = block_size` for the lattice row indexing. Source
       geometry then matches the trained block (`build_dflash2_conv` and
       `build_dflash2_selector` see `tokens_per_block == n_block_tokens ==
       block_size`, not a shrunk prefix). For a sequence where
       `dp.pos0 + block_size > llama_n_ctx_seq(ctx_dft)`, skip drafting that
       sequence (safe no-draft near context tail; Muse measured deep shape is
       far inside ctx). When `full_block` is off, preserve baseline
       `n_block_tokens = n_draft + 1` exactly.
     - **Returned prefix:** after the single full-block `llama_process`,
       walk the lattice only up to the effective verify width
       (`for i=1; i<=n_verify_eff; ++i`), preserving the existing `p_min`
       break check inside that prefix (behavior unchanged when `p_min=0`) and
       the existing `sample`/`result_q` path (result_q entries length matches
       returned tokens; `n_min` clear clears both result and result_q). The
       lattice row for prefix position `i` is still `lattice + (beg+i)*n_embd_dec`
       because the full block geometry keeps the same row-major
       `[block_size, n_blocks]` layout.
     - **EMA:** after building each sequence's result, record
       `last_draft[seq_id] = result.size()` when adaptive is on (actual
       verified prefix; 0 if cleared by n_min/skip).
     - **Default-off:** with `full_block=0` and `adaptive=0`, `n_block_tokens =
       params.n_max+1`, loop bounds and result identical to baseline, no EMA
       allocations/logs/extra work; `accept()` remains a no-op on the off path.
     - **Other drafters:** DFlash/DSpark/LiliCorr keep baseline behavior;
       `full_block` applies only to DFlash2 and warns once/ignores elsewhere
       (no unmeasured DSpark/LiliCorr change). Adaptive scaffold can be
       present for DFlash family as iter34, but the acceptance matrix only
       claims DFlash2 full-block + adaptive. If `adaptive` is enabled on
       DFlash2 without `full_block`, warn once that width shrink also shrinks
       geometry (the rejected iter34 behavior); production arms enable both.
4. **No server/harness change expected.** `common_speculative_draft` wrapper
   truncation (`:3667-3676`) remains the safety cap; server
   `get_n_draft_max`/`spec_i_batch`/verification already consume the returned
   `slot.spec_draft` size. `bench/run.py` forwards arbitrary `--env` and
   already has `--spec-draft-n-max`, `--lv`, `--spec-profile`, `--gtt-trace`,
   `--depth-prompt`, `--prompt-source`; no new script needed. Fixed-width arms
   use the candidate's `LLAMA_ARG_SPEC_DRAFT_FULL_BLOCK=1`,
   `LLAMA_ARG_SPEC_DRAFT_ADAPTIVE=0`, `--spec-draft-n-max 5|7`; adaptive arms
   use both envs `=1` with `--spec-draft-n-max 15`.

### Tier-0 build/static proof (implementer, no benchmark)

- Canonical dual Vulkan+HIP build in `steambox`, report rc0 and exact commands.
- Only `common/common.h`, `common/arg.cpp`, `common/speculative.cpp` changed;
  report `/tmp/opencode/iter36.diff` (sha256), changed files and build log
  `/tmp/opencode/iter36-build.log`, SHAs `/tmp/opencode/iter36-shas.txt`.
- 174/174 HIP device objects equal baseline metadata/symbols/.text (prefix-map
  or exact remap proof as iter34, report `/tmp/opencode/iter36-objcmp.txt` and
  `/tmp/opencode/iter36-remap/`); no kernel/model/CMake change. If literal
  `libggml-hip.so` SHA differs only by embedded worktree path/CUID metadata,
  record the same controlled equivalence exception before GPU, with object
  proof; baseline library SHA `1db9ef3d...`.
- Off-path static/log check: env unset/0 starts no new adaptive/full-block
  INFO line; invalid env probe warns once; only host/common branches added.

## Stage 2 — Tier-0 quality, candidate screens and deep paired matrix

All GPU runs by the **tester subagent only**, through `bench/run.py` only,
under `gpu-first` (`tuned-adm active` = `gpu-first`,
`/sys/firmware/acpi/platform_profile` = `performance`), `MemoryMax=27G`, no
build/quantizer/CPU-heavy job concurrent, `BENCH_ALLOW_BUSY` never set, no
stale GPU process. Verify preconditions before each session; if TuneD daemon
is down report and stop. Record binary SHA, rc, sclk, GTT, logs/JSONL under
`$BENCH_ROOT/results/runs/iter36-*`. Fixed Muse config same as iter34:
`Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf` +
`mmproj-Muse-Glimmer-1.5-30B-Q4_K_M.gguf` +
`dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf`, `--spec-type draft-dflash2
--spec-draft-n-max 15`, q8_0/q8_0 KV, `-np 1 --ctx 393216`, `--chat
--ignore-eos --tg 64`, Q4 mmproj, `--lv 4 --spec-profile --gtt-trace`,
`--dev ROCm0`, env `GGML_CUDA_MMVQ_FQ=2 LLAMA_IDX_K_RAW=1`, temp0/top_k1/
seed1; run.py fixed `-fa on -lm mmap -lzm on -ot per_layer_token_embd=CPU`.
Verify logs show `n_ctx_slot=393216`, no context warning, `DFlash target
features via device buffer`, no ERROR/abort/OOM. Deep traces forbidden (only
shallow trace is diagnostic); no extra probe instrumentation.

### Tier 0 — numerics/quality controls (after build, before deep; ≤25 min GPU)

Same-binary candidate control:
- Generic Gemma Q4_K_XL KLD (`ctx512 chunks4 ub512 q8_0`, gates
  `MMVQ_FQ=2 LLAMA_IDX_K_RAW=1`), baseline vs candidate-off, baseline vs
  candidate-on (`FULL_BLOCK=1 ADAPTIVE=1`), and candidate same-binary off vs
  on; require control floor **mean KLD −0.000000, max ≤0.000038, 99.9 %
  ≤0.000038, top-p 100 %, PPL 2409.2726** identical (tags
  `iter36-t0-gemma-kld-*`). This is a generic build/no-regression control; it
  **does not exercise Muse DFlash**.
- Safe decode PPL (`bench/run.py ppl --ctx 4096 --ub 1 --chunks 1` on Gemma4
  E4B Q4_K_XL), candidate off vs on, require identical printed PPL **45.9449**
  (tags `iter36-t0-e4b-ppl-*`); stock 12K PPL remains unsafe/OOM.
- **Path exactness is the hard MUSE DFlash2 greedy digest gate** (no KLD shape
  exercises Muse DFlash2): shallow, d16K, d64K `message_sha256` off==on and
  equal iter30/iter34 baseline
  `2e2f13fc45c4be4bee74d4842962da4c664086f3dd112c88bfb4c65f03cb722f`;
  candidate-off must match baseline behavior/counters/digest. Stage-0 fixed
  p_min arms must also match the digest; any difference stops/rejects (width/
  batch non-invariance risk, cf. strix #102).

### Stage 2a — shallow real-chat guard (candidate, ≤10 min)

Four server runs order `off-a, on-a, on-b, off-b` with
`--chat --prompts-file bench/server_prompts.json --ignore-eos --tg 64 --reps 3
--np 1 --ctx 393216`, candidate binary
`CAND=$BENCH_SRC/llama-iter36/build/bin/llama-server`, env arms:
`LLAMA_ARG_SPEC_DRAFT_FULL_BLOCK=0|1` and
`LLAMA_ARG_SPEC_DRAFT_ADAPTIVE=0|1` (`on` = both 1, `off` = both 0); tags
`iter36-t2-shallow-{off,on}-{a,b}`. Check `message_sha256` all prompts/reps
off==on and baseline digests; run.py `value`, JSONL `predicted_per_second`,
acceptance ratio ≥ off−0.01, mean drafted/round (expected width 15/inactive
because shallow tail 0.222 > floor 0.10), graph reuse/reallocs, GTT.
**Continue only if** digests identical, shallow decode and JSONL paired mean
not worse than 0.5 %, acceptance ratio not down >0.01, no OOM/GTT growth, and
adaptive INFO/full-block log only on on. Stop/reject on any shallow regression
or digest difference.

### Stage 2b — d16K fixed verify-prefix widths with full-block geometry (≤16 min)

Candidate arms with `FULL_BLOCK=1 ADAPTIVE=0`, `--spec-draft-n-max 5` and `7`
plus candidate off baseline (`FULL_BLOCK=0 ADAPTIVE=0 --spec-draft-n-max 15`),
same d16K corpus/chat flags as Stage 0a, tags `iter36-t2-d16k-fb5/fb7/off`.
Order `off-a, fb5, fb7, off-b` if four runs budgeted; at minimum run off, fb5,
fb7 back-to-back and compare. This specifically tests whether keeping full
block geometry preserves the baseline acceptance curve at a shorter verify
width (contrast iter34 fixed5/adaptive shrink at deep): require digest off==on,
accepted tokens/mean len close to baseline (32-40 at d16K baseline 40; no
shrink signature), mean drafted/round equals requested width, decode not
negative >0.5 %, graph reallocs not increased, GTT no growth. Stop before
adaptive if full-block fixed widths still show acceptance loss/digest drift/
regression. This stage is a mechanism falsifier/screen, not an accept bar.

### Stage 2c — d16K adaptive full-block screen (≤16 min)

Four server runs order `off-a, on-a, on-b, off-b` at d16K, candidate binary,
env `FULL_BLOCK=1 ADAPTIVE=1` on vs `0/0` off, tags
`iter36-t2-d16k-{off,on}-{a,b}`; common flags as above. Check digest off==on
and baseline `2e2f13fc...`, prompt_ms guard not worse than 0.5 % paired mean,
policy active (`gen_tokens/gen_drafts` <15 on), accepted not collapsed,
graph reuse/reallocs, GTT, lv4 `acc_rate_per_pos` and per-round work. **Continue
to deep only if** policy active with strictly less returned draft/verify work
(source+lv4), paired d16K decode both directions positive and mean >0 (no
2 %-only screen), guards within 0.5 %, digest identical, no added work/GTT
issue. Stop/reject on inactive, flat/negative, added graph rebuilds, `prompt_ms`
guard >0.5 % worse, or digest mismatch.

### Stage 2c-pre — conditional deep fixed-width geometry proof (only if Stage 0b p_min was flat/ambiguous)

If Stage 0b d64K p_min was positive/preserving, skip this and proceed to 2d.
If it was flat within noise but not negative, run one same-session pair at
d64K: candidate `FULL_BLOCK=1 ADAPTIVE=0 n_max=5` vs candidate off
(`FULL_BLOCK=0 ADAPTIVE=0 n_max=15`), two fills ~28 min, order off, fb5, fb5,
off if budget allows or a single back-to-back pair screen. Require digest
identical, accepted not collapsed (full-block geometry should avoid the
fixed5 shrink signature: accepted near baseline 40 rather than ~36), and
decode not negative. If not, stop/re-rank before adaptive deep fills.

### Stage 2d — deep d64K paired acceptance matrix (≤56 min first block; second block conditional)

Four full-fill server runs order `off-a, on-a, on-b, off-b`, tags
`iter36-t2-deep-{off,on}-{a,b}`, each
`--depth-prompt 65504 --prompt-source bench/results/corpus-large.txt --chat
--ignore-eos --tg 64 --reps 1 --np 1 --ctx 393216 --kv q8_0 --lv 4
--spec-profile --gtt-trace`, candidate binary, env `FULL_BLOCK=1 ADAPTIVE=1`
on vs `0/0` off. Actual `prompt_n` must be 65503 in the ±131 band; record
JSONL `predicted_ms`, `predicted_per_second`, `prompt_ms`, `draft_n`,
`draft_n_accepted`, `message_sha256`; lv4 `acc_rate_per_pos`, mean drafted
tokens/round, accepted/rounds, `dur_draft_ms`; log `graphs reused`/`graph
reallocs`; GTT base/peak/tail/headroom. Baseline d64K GTT peak is
**22,845.4 MiB with only ~42.7 MiB headroom** — capacity caution; no OOM or
peak > off+100 MiB, headroom must not be lost. Deep traces are forbidden.
**Second-block rule:** if deep paired mean is near the 0.5 % stackable
threshold (0.3-0.7 %) or paired spread is comparable to the mean, run a
second `off,on,on,off` full-fill block (four more fills, ~56 min) and require
the combined paired mean to hold ≥0.5 % with both directions positive; report
every block/direction/mean/spread. No d128K/384K fills this iteration
(384K projected/headroom caution; label projections only).

**Budget/time.** Stage -1 ≤20 min CPU/no GPU. Stage 0 ~15 min d16K + ~30 min
d64K. Stage 1 build/static ~20-30 min CPU (no GPU concurrent); Tier 0 ~25 min
GPU; Stage 2a ~10 min; 2b ~16 min; 2c ~16 min; 2d ~56 min (+56 min second
block; +28 min conditional 2c-pre). Total ~2.5-3 h GPU typical, ~3.5-4 h worst
including second block. Stop on thermal/sclk drift with unexplained >3 %
spread, OOM/GTT headroom loss, or budget overrun; do not improvise extra arms.

## Change (final candidate after stages)

Production host/common patch (default-off, not probe-only): DFlash2 computes
its draft forward/lattice with the trained full block geometry
(`n_block_tokens = block_size`, generic from `dflash.block_size` metadata; 16
tokens = anchor + 15 draft positions for Muse) and truncates only the returned
draft prefix to the effective verify width. The effective width is the
iter34-policy adaptive width when `full_block` + `adaptive` are enabled, or
configured `params.n_max`/`--spec-draft-n-max` for the fixed-width control
arms, capped by `dp.n_max`. The EMA `last_draft` tracks the **actual returned
verified prefix length** (`result.size()` after width/p_min/n_min/dp.n_max),
never the full block geometry; only verified positions update acceptance
rates. No model/layer/shape hardcoding, no kernel/GGML/server/CMake/model
change; default env unset/0 is baseline-identical. Final candidate config for
Muse uses `LLAMA_ARG_SPEC_DRAFT_FULL_BLOCK=1 LLAMA_ARG_SPEC_DRAFT_ADAPTIVE=1`
with `--spec-draft-n-max 15`; the steady-state iter34 constants
`alpha=0.25/init=1.0/floor=0.10/probe=0.25` are reused unchanged and must not
be tuned this iteration. The fixed-width (`FULL_BLOCK=1 ADAPTIVE=0
--spec-draft-n-max 5|7`) arms are controls/falsifiers, not the shipping
policy; Stage 0 p_min is a probe-only baseline run with no source diff.

## Expected gain (arithmetic from profile, not inventory estimate)

From iter34 deep d64K (`predicted_ms`/rounds):
- Baseline off: 22 rounds, 306 draft tokens (13.909/round), 40 accepted, mean
  len 2.82, `predicted_ms=10836.1 ms` → **492.4 ms/round**, 5.8139 t/s.
- Iter34 adaptive shrink: 25 rounds, 194 draft tokens (7.760/round), 37
  accepted, `predicted_ms=11418.8 ms` → **456.8 ms/round**, 5.5172 t/s
  (−5.135 %); per-round work fell **35.6 ms (−7.2 %)** while extra rounds and
  acceptance loss dominated. Iter30 profile shares at deep d64K: target verify
  87.2 %, draft 10.9 %, residual 1.8 %.

Full-block decoupling keeps the draft forward/lattice at the baseline full
block (so draft compute is not reduced vs baseline off; it gives back any
draft-block shrink saving that iter34 ON had), while restoring the baseline
predictions/acceptance and inserting a shorter returned verify prefix. If
acceptance and 22 rounds are restored and verify rows fall from ~13.9 to
~7.8/round (iter34 ON mean width), the **upper bound** on per-round saving is
the measured ON per-round reduction of 35.6 ms (−7.2 %), because ON's 35.6 ms
also included shrinking the draft block; pure verify-row saving is a subset of
that. Taking 15-35 ms/round retained at 22 rounds gives
`22*(492.4−15..35) = 10,062..10,503 ms` vs 10,832 ms baseline → **+3.1 % to
+7.7 %**, central **+3 to +5 %** (if the full-block geometry restores
accepted 40/22 rounds and the adaptive width is similar to iter34's ~7.8).
This straddles the pre-registered Path-1 +5 % deep bar and clears Path-2 ≥0.5 %
if the lower end proves out; confidence **low-medium** because Stage 0 p_min
must first show selective full-block truncation without acceptance loss and
because iter34's per-round saving included draft shrink and possible graph/host
effects. An optimistic arithmetic using 14 ms marginal verify row × 6.1 rows
would predict ~85 ms/round (+15-20 %), but iter34's measured per-round total
saving was only 35.6 ms, so that slope is treated as an upper-bound projection,
not the central estimate. If only fixed-width full-block (5/7) is measured and
adaptive remains conservative, observed accepted-token preservation is the
decider, not projection.

Shallow: adaptive policy should remain inactive at width 15 (measured shallow
tail 0.222 > floor 0.10); full-block at n_max15 is the same geometry as
baseline, so **0 % shallow gain** is claimed; shallow is a guard. d16K: iter34
shrink adaptive was +2.544 % with accepted 40; full-block should preserve or
improve acceptance at a similar width, so a positive d16K screen (~+2-5 %) is
expected but is a screen only, not the deep acceptance endpoint.

## Test matrix summary

| stage | arms | shape / flags | reps / budget | decisive gates |
|---|---|---|---|---|
| Stage -1 | source only | `$BENCH_SRC/llama-iter36` + raw iter34 logs | ≤20 min CPU | geometry `n_block_tokens`; p_min after forward; last_draft/wrapper/server semantics |
| Stage 0a | baseline binary, p_min 0/0.25/0.50/0.75, n_max15 | d16K, corpus, chat, tg64 | 4 runs, ≤15 min | digests identical; truncation width <13.9; accepted preserved; decode not negative |
| Stage 0b | baseline p_min0 vs qualifying p_min | d64K prompt 65504, corpus/chat/tg64 | 2 runs, ≤30 min | prompt_n 65503±131; digest; accepted preserved not shrink signature; not >1 % slower |
| Stage 1 | candidate build + Tier0 | host/common only; canonical dual; KLD/PPL controls | build CPU, Tier0 ≤25 min | 174/174 objects/static; KLD floor; E4B PPL; off identical; no hardcode |
| Stage 2a | candidate off vs on (FB=1/adapt=1) | shallow real-chat prompts-file reps3 | 4 runs, ≤10 min | digest exact; shallow decode/acceptance guard ≤0.5 %; inactive width expected |
| Stage 2b | candidate off vs FB=1/adapt=0 n_max5, n_max7 | d16K corpus | 3-4 runs, ≤16 min | digest; accepted preserved vs baseline; work reduced; no regression |
| Stage 2c | candidate off a/on a/on b/off b | d16K corpus, FB+adapt on/off | 4 runs, ≤16 min | active width; digest; both directions positive; prompt guard ≤0.5 %; graph/GTT |
| Stage 2c-pre | conditional candidate off vs FB=1/adapt=0 n_max5 | d64K corpus | 2-4 runs, ≤28-56 min | only if Stage 0b flat; accepted preserved; digest; not negative |
| Stage 2d | candidate off/on a/on b/off b (FB+adapt on) | d64K depth65504 corpus chat tg64 reps1 | 4 fills ~56 min + second block if near 0.5 % | Path1/Path2; digest exact; guards; GTT; graphs; lv4 work |

Tier0 KLD shape: Gemma Q4_K_XL `--ctx 512 --chunks 4 --ub 512 --kv q8_0` with
`GGML_CUDA_MMVQ_FQ=2 LLAMA_IDX_K_RAW=1` (control floor only, does not exercise
Muse DFlash); E4B `ppl --ctx 4096 --ub 1 --chunks 1 --kv q8_0`; path exactness
is Muse greedy digest on shallow/d16K/d64K, not KLD. No `test-backend-ops`
matrix is required because no device/kernel code changes; static device proof
must show that. Cumulative-stack rule: comparison is against current cumulative
stack `d830ee1d3` (upstream `075e6c75d9` + 6 patches, build13526); accepted
patch7 is pending next rebuild — if a patch lands before iter36 measurement,
rebuild/re-measure on that updated stack and report paired incremental delta,
never assume additivity.

## Accept criteria

Pre-registered under `bench/docs/TUNING-ROLES.md` §What counts as an accept.
Quality, generic-code, off-path and stack rules apply on every path. A
production patch must clear **Path 1** or **Path 2** (Path 3 capacity is not
claimed: no ≥100 MB return is expected; full-block geometry matches baseline
compute buffers). A Stage -1/Stage 0/Stage 1/Stage 2a-c stop is reject/no-build
or reject/no-patch and does not proceed.

**Common gates (all paths):**
- Host/common only; files `common/common.h`, `common/arg.cpp`,
  `common/speculative.cpp`; no model/layer/shape hardcoding (use `block_size`
  metadata, configured `n_max`, generic DFlash2 code); default env unset/0 path
  identical to baseline with no new log/work/allocations; configured `n_max`
  remains allocation/output bound; non-DFlash2 drafters unchanged (warn once
  if full-block requested there).
- Canonical dual build rc0; 174/174 HIP device objects equal baseline
  metadata/symbols/.text (prefix-map proof) and no kernel/model/CMake change;
  report diff `/tmp/opencode/iter36.diff`, SHAs, objcmp, controlled
  path/CUID equivalence waiver if literal `libggml-hip.so` SHA differs only by
  metadata.
- **Exactness/KLD/PPL:** Muse DFlash2 greedy `message_sha256` identical
  off==on on shallow, d16K, d64K and equal `2e2f13fc...`; Stage 0 p_min digests
  identical; candidate-off identical baseline; Gemma KLD mean −0.000000, max
  ≤0.000038, top-p 100 %, PPL 2409.2726; E4B `ppl --ub 1 --ctx 4096` identical
  45.9449. Any digit/KLD/PPL drift rejects; no approximation/quality trade.
- **Guards:** shallow real-chat run.py `value` and JSONL `predicted_per_second`
  paired mean never worse than 0.5 %; shallow acceptance ratio
  `draft_n_accepted/draft_n` ≥ off −0.01 absolute; d16K decode and prefill
  (`prompt_ms`) guards ≤0.5 % worse in paired mean; deep `prompt_ms` guard
  ≤0.5 % worse; GTT peak ≤ off+100 MiB, no OOM/headroom loss (deep baseline
  ~42.7 MiB headroom); graph `reallocs` not increased and `graphs reused` not
  collapsed; no added kernels/bytes/launches. Any guard >0.5 % worse or GTT/
  graph regression stops/rejects.
- **Strictly less work (for Path 2):** source confirms full-block geometry is
  fixed at `block_size` independent of verify width; lv4/JSONL confirm fewer
  returned draft/verify rows (`draft_n`/mean drafted/round lower, target verify
  batch smaller) while accepted tokens/mean len are preserved; full draft
  forward is the same as baseline (not added work), no new kernels/>=launches,
  graph reallocs not increased. If returned prefix truncation loses accepted
  tokens/raises rounds enough that total work is not lower, reject.
- **Stack incrementally:** measured against current cumulative stack
  `d830ee1d3` (upstream `075e6c75d9` + 6 patches, build13526); if any patch
  lands first, rebuild/re-measure on the updated stack; published numbers later
  use cumulative stack and paired incremental deltas; no assumed additivity.

**Path 1 — Speed bar (pre-registered ≥ +5 % deep steady decode-phase):**
d64K paired `off,on,on,off` steady decode `predicted_per_second`/`predicted_ms`
(server timings; request wall is ~98.6 % prompt and is not the headline) is
**≥ +5 % faster in the paired mean and positive in both order directions**,
with all common guards/exactness/less-work gates. If near the bar or spread
comparable, run second order-reversed block and require combined mean ≥5 % and
both directions positive; report every block/direction/mean/spread.

**Path 2 — Stackable micro-win (pre-registered ≥0.5 %):**
1. quality/exactness common gates (greedy digest shallow+deep, KLD/PPL floor);
2. same-session order-reversed paired `A,B,B,A` deep d64K decode phase has
   **both directions positive and paired mean ≥0.5 %**; if near threshold
   (0.3-0.7 %) or spread comparable, run second block and require combined mean
   ≥0.5 % both directions positive; report all;
3. strictly less work in changed path (source+lv4 fewer verify rows/returned
   draft tokens; no added kernels/graphs; draft forward unchanged not added);
4. every guard cell within paired noise bound and never worse than 0.5 % in
   mean; GTT no growth/no OOM; no capacity return required;
5. generic/default-off common gates; off path identical;
6. measured incrementally on current cumulative stack.
If neither Path 1 nor Path 2 clears: reject/no production patch, keep baseline
unchanged, do not tune constants or invent another path.

## Risks and what would prove the plan wrong

- **p_min proxy may not be selective:** confidence cutoff is content-dependent,
  not a fixed width or the per-position EMA; it may never truncate in [4,12],
  collapse to zero draft, or only truncate accepted tokens. Stage 0 is the
  cheapest falsifier; if no preserving/truncating arm exists, stop before build.
- **Full-block geometry restores predictions but also restores draft cost:**
  the baseline draft forward already uses 15 draft positions; decoupling saves
  only target verify rows (and only if width is below accepted-tail width).
  Observed iter34 per-round total saving was 35.6 ms while draft block also
  shrank; full-block may retain less, making the deep gain 0-5 %. Stage 0b and
  Stage 2c/2d measure this; do not claim the optimistic 14 ms/row projection.
- **Adaptive width can cut below accepted positions or still lose acceptance:**
  at deep d64K accepted positions are only the first 4 (per-position rates
  `0.818,0.455,0.364,0.182`), so a width dropping below 4 on some rounds can
  lose accepted tokens and raise rounds even with full geometry. lv4 mean width
  distribution/per-pos rates must show acceptance preserved; if not, stop.
- **Width non-invariance/exactness:** changing verify batch size has changed
  greedy output on strix (PR #102). Hard digest gates on shallow/d16K/d64K and
  Stage 0 are mandatory; any digest difference rejects, not rationalizes.
- **Graph rebuild/host overhead and GTT:** adaptive width changes target batch
  shape; iter34 had graph reuse 16/18, reallocs 0/0, but any added graph
  rebuilds/graph reallocs, host residual growth, or GTT peak >off+100 MiB with
  only ~42.7 MiB deep headroom stops the run. Deep fills are 13-14 min each;
  no build/CPU-heavy job beside them; thermal/sclk drift >3 % unexplained stops.
- **p_min/adaptive interaction:** p_min default 0 in production arms; if p_min
  early stops inside the verify prefix, record actual returned width for EMA
  (not policy width) and do not count unreturned positions as misses. If
  implementing this edge causes shape/semantics complexity, keep p_min=0 for
  adaptive arms and document p_min as proxy-only.
- **What would prove the plan wrong:** Stage -1 source contradicts full-block
  geometry or p_min-after-forward; Stage 0b p_min either never truncates or
  only destroys acceptance/digest/negative; Stage 2b fixed-width full-block
  still shows acceptance loss at d64K; Stage 2c/2d adaptive inactive, digest/
  KLD/PPL fails, deep paired mean <0.5 % or not both directions positive, or
  guard/GTT/graph regression; then the geometry-decoupling hypothesis is
  falsified for this baseline and no production patch ships.
- **Next if it fails (re-rank; do not improvise or tune):** record raw
  p_min/lv4/deep evidence, preserve diff, no patch. Next high backlog:
  `kvu-hip-kv-rows` (check PR watchlist #35400/#33992 first on gfx1152),
  `batch-serving-throughput`, `adaptive-draft-warmup-schedule` only with a
  width-stability/quality fix and same constants; `muse-dflash-depth-paired`
  remains a medium profiling item. Medium candidates: `qwen4-shortrow-q8-matvec`
  (check carried `_fq` coverage first), `gemma-q8-producer-fq-overlap`,
  `gdn-chunk-fusion-v2`, `strix-decode-fusion-sweep`, `gemma-swa-decode-profile`,
  pending smokes `qwen-config-smoke`, `muse-image-384k-smoke`,
  `llamaswap-timeslice-smoke`, `gate-on-kld-table`, `next-igpu-release`.
  Do not reopen rejected iter29 prefill-attention width/tile, iter30 DFlash
  cache/pipeline paths, or iter34 adaptive shrink without a new mechanism. If
  fixed-width full-block alone shows a lever while the adaptive policy does
  not, return to planner for a new pre-registered policy decision; do not ship
  a fixed-width config hack or retune constants mid-iteration.

## Cleanup / artifacts / worktree

- Implementer works only in `/var/home/fine/llama-swap/bench/direct/src/llama-iter36`
  branch `iter36-dflash2-fullblock-verify` from `d830ee1d3`; scratch in
  `/tmp/opencode/iter36*` only (never write scratch into either repo). Final
  diff `/tmp/opencode/iter36.diff` with sha256, static proof
  `/tmp/opencode/iter36-objcmp.txt` / `iter36-remap*`, build log
  `/tmp/opencode/iter36-build.log`, SHAs `/tmp/opencode/iter36-shas.txt`;
  raw runs `$BENCH_ROOT/results/runs/iter36-*`.
- Reviewer writes only `bench/results/TUNING-VERDICT-iter36.md`; tester writes
  raw rows/logs and `TUNING-EVIDENCE-iter36.md` in the approved form; planner
  checks evidence and decides next target. On reject/no patch preserve diff,
  remove probe worktree/branch after closeout, keep raw runs; baseline
  `/var/home/fine/gitclones/igpu-build` `d830ee1d3` and
  `/var/home/fine/gitclones/llama-cpp-860M/build-igpu/bin` remain untouched.
- If accepted: orchestrator/scribe handles manifest (`no-pr` + one-line
  justification, since no upstream adaptive/full-block patch exists),
  `patches/series`, STACK, HISTORY/HANDOFF/result doc and BENCHMARKS/README per
  AGENTS rules; no PR/comment/push without owner approval; no model/GGUF/binary
  commits; no scratch files in repo.
