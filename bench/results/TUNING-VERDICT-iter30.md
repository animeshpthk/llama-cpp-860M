# TUNING-VERDICT — iter30

Verdict: **accept** (revision ready for Tier-0/Tier-1 GPU testing by tester; no GPU run by reviewer; no code edits by reviewer). Plan is sound; harness (`bench/run.py`, `bench/tools/server_profile.py`, `bench/README.md`) and the temporary host-only probe satisfy the prior REVISE items in substance.

## Prior findings — status
1. Deep `--depth-prompt --slot-cycle` no second fill: **fixed**
   (`bench/run.py:1880-2102`, dispatch `:2130-2141`, `--np 1` guard `:2469`,
   deep call `:2758-2800`, `bench/README.md:121-131`; tests
   `/tmp/opencode/iter30-impl/test_iter30_revise.py:360-427`).
2. Static off-path proof: **fixed in substance** — 174/174 common objects,
   164/164 device metadata/symbols equal, 82/164 raw device `.text` literal,
   82/82 remaining recompiled baseline->candidate with controlled
   `-fmacro-prefix-map` match candidate SHA-256, combined 164/164 device
   `.text` equal, 174/174 outer `.text` literal equal,
   `non_path_disasm_diffs=0` (`/tmp/opencode/iter30-objcmp.txt`,
   `/tmp/opencode/iter30-remap/results.tsv`). Path-string differences are the
   HANDOFF-documented non-codegen artifact.
3. Duplicate `draft_blocks`: **fixed** (`srv_draft_blocks`/`spec_draft_blocks`,
   duplicate detection + warnings in `server_profile.py:169-198,270-291`).
4. Async attribution/labeling: **fixed** (renamed timers, overlap/sync/residual
   notes, activation count once, `spec_accept_ms` noop documented).
5. Target extraction accounting: **fixed** (`spec_extract_proxy_bytes` + fallback,
   `set_rows` trace note, documented limitation).
6. Trace target-vs-draft attribution: **addressed as documented deviation**
   (manual reconciliation with source timers; `server_profile.py:85-89`,
   `bench/README.md:150-154`). Plan text still says labels; do not claim trace
   attribution without reconciliation.
7. Real-server slot semantics: **pending Tier-0/Tier-1 verification** (hard
   `cache_n>0`/`prompt_ms<50%` deep and shallow cache checks remain hard gates).
8. Fixture/CLI: **addressed**; minor fixture key drift (`srv_stat_prompt_ms/
   decode_ms` vs emitted `srv_stat_prompt_tokens/cached/draft_tokens/
   draft_accepted/verify_steps`) — update fixture to exact emit line.

## Non-blocking notes
- Deep slot ratio assumes measured reps are full fills (`cache_prompt=false`);
  if `--cache-prompt` is combined with deep slot, ratio check can spuriously
  fail. Guard/document; README “best (max)” mislabeled (max = slowest).
- README shallow slot description omits enforced cache checks.
- Run `uvx ruff check bench` / `uvx ruff format bench` before commit.

## Required Tier-0/Tier-1 tester checks
- Real-server short slot smoke first (Muse SWA checkpoints): verify restore
  cache checks; if cache hard checks fail while digest/counters match, record
  slot finding and stop per plan.
- Validate `--trace` guard/parser on a short dry run; verify
  `DFlash target features via device buffer`, no context warning.
- KLD/PPL/greedy identity/probe-overhead gates (`TUNING-PLAN-iter30.md:296-300`)
  and the approved measurement matrix remain tester-only; no numeric/speed
  claim is accepted here.

## Next action
Proceed to Tier-0 GPU verification (tester owns GPU) using the approved plan
matrix; planner interprets evidence and updates docs after acceptance.
