# HANDOFF — current state

Updated **2026-12-14**. After a compaction, read this, then `CHECKLIST.md` (open
work). Everything else has an owner: `BENCHMARKS.md` numbers, `bench/docs/STACK.md`
patches, `bench/docs/UPSTREAMED.md` merged PRs, `bench/docs/METHOD.md` protocol and
traps, `bench/docs/TUNING-ROLES.md` loop contract, `bench/HISTORY` +
`bench/docs/HISTORY.md` record, `bench/README.md` harness usage.

## Where we are

- **Series: 7 patches** (`patches/series`), head `fb7c8e979`, replays on
  `upstream/master 467be7e230`. The Vulkan FA KV dequant+transpose is **merged**
  upstream (`51071835c`), so it is no longer carried; the next build is
  new upstream + 7 patches (`SKIP_BUILD=1 bench/igpu_update.sh`).
- **Shipped build** is the 8-patch `fb7c8e979`: decode 22.49 / 22.28 / 20.20 t/s at
  8K / 16K / 64K, prefill 295.7 / 265.7 / 234.3 at 16K / 64K / 128K, both backends
  at the KLD control floor — rows and their commands in `BENCHMARKS.md`.
- **In flight — iter14 / A1** (read q8_0 K/V in the sparse tile): **36 arms, 3
  order-reversed rounds, 2 pairings** → +2.1 % at 8K, +1.2 % at 16K and 64K;
  18/18 estimates non-negative; the `_fq` control reproduced at 8.5-9.6 % every
  round. Accepted by the owner on consistency + work removed + memory (AGENTS
  rule 11). Owed before the verdict: the trace pair, bit-exact `ppl --ub 1`, and
  the 128K GTT sample (`CHECKLIST.md` §1).
- **Overnight order** (owner, 2026-12-14, top of `CHECKLIST.md`): ship A1 → rebase
  → iter15 (J=32, ub 1024, expert-tile access) → harness work → **bench refresh**
  → stop. Multi-stream is out of scope until its bottlenecks are known.
- **Next:** prefill (iter15) — the `J = 32` config row first, ten minutes of
  op-level work — then multi-stream serving. Benchmarks stay deferred to a
  stopping point (`CHECKLIST.md` §10).

## Decisions that are easy to re-open by accident

Open items and the do-not-re-propose list live in `CHECKLIST.md` §2–§9; this is
only the shape of the current position:

- **Decode is capping out.** Matvec is 82 % of the token at 90 % of DRAM and every
  matvec is depth-flat; after A1 nothing on the list clears 2 % except work that
  is not kernel work (a drafter, model bytes, serving).
- **Prefill is not done, but its remaining lever is one config row.** `-ub 512`
  wins today *because* `IQ4_XS J = 32` costs 2× per column; with that fixed the
  prediction is `-ub 1024` ≈ +6 % over 512.
- **Model bytes are frozen** by owner decision (a lower bpw changes every weight,
  so no equivalence proof exists). Same-bits relayout remains allowed.
- **Serving is Vulkan** by deployment choice, and Vulkan already reads quantized
  K/V in-shader — so the HIP decode work is bench parity and upstream material,
  not a serving win.

## Trees

`git worktree list` is the inventory; the ones that matter for measurement:

| tree | role |
|---|---|
| `llama-swap/bench/direct/src/llama-fork-dual` | **the measured build** — 8-patch series (`fb7c8e979`), `build/` is what `run.py` runs |
| `llama-swap/bench/direct/src/llama-upstream-dual` | stock reference, same base + upstream patches |
| `llama-swap/bench/direct/src/llama-strix` | `halo-box/strix-llama.cpp` (`gfx1152-retune`) — source of `_fq` and the chunked GDN |
| `gitclones/llama-cpp-860M` | this repo: harness, docs, `patches/`, no llama.cpp source |

`main` is a harness-only orphan; `igpu` is the release payload and the tags are the
contract (`bench/docs/RELEASE-igpu.md`). The last tag, `igpu-20261213`
(`dc63455b8`), predates patches 6-8.
