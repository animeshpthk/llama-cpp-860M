# HANDOFF — current state

Updated **2026-12-11**. Entry point after a context compaction. Read this, then
`docs/METHOD.md` (stable method), `docs/TUNING-ROLES.md` (loop contract), and
`docs/HISTORY.md` (append-only history).

## Current state

- **Open PR #34371**: https://github.com/ggml-org/llama.cpp/pull/34371
  `vulkan: add dequant+transpose fast path for Q5_1/Q5_0/Q4_1/IQ4_NL KV cache`.
  Open, MERGEABLE, maintainer edits allowed. Base `master` `d3178706c4`; head
  `animeshpthk:kv/fastpath` `c10119e4e5`; 7 files +160/-15.
- **Iteration 4 (FA sparse direct gather): rejected on throughput, reopened for
  root cause.** Numerics are clean (16K PPL identical 1.3573, ctx-512 KLD
  bit-identical, mean 0, max 4.6e-5, top-p 100%, FLASH_ATTN_EXT 6159/6159).
  FA per call: 16K 40.76 vs 36.99 ms (+10.2%), 64K 49.09 vs 45.29 ms (+8.4%),
  128K 53.52 vs 48.42 ms (+10.5%); pp512 -2.0/-3.9/-2.0%. The first verdict
  ("delete") was premature: at a fixed `n_sel` the per-call time still rises
  with depth (37 -> 49 -> 54 ms), so the gather is scatter-latency/sector bound,
  not byte bound, and the probe did not explain the missing gain. The branch is
  retained as `vk/tune4` `fda2f760a` (reconstructed from the implementer session
  diff; the working tree had been removed). Root cause in progress: q4_0/q5_1/
  f16 vs q8_0 sweep at 16K to separate DRAM sector traffic from the 3x
  load-instruction rate of the q8_0 dequant path.
- **Next target**: dense `MUL_MAT q8_0` + `q5_K` (27% of time at ~14% of the
  int8 peak), then the MoE structural change. FA at long context remains a
  target only if the gather probe shows a real depth win.

## Branch model

| branch | role |
|---|---|
| `master` `d3178706c4` | read-only upstream mirror; never commit; `sync-master.yml` fast-forwards |
| `main` | harness + tests + docs; no source patches; this suite lives here |
| `igpu` `63dea6ee9` | release payload: pinned master + accepted patches/PRs; build target; tag it |
| `kv/fastpath` `c10119e4e5` | PR #34371 |
| `sparse-prefill` `c0353ffc9` | local sparse-prefill patch (no upstream PR yet) |
| `vk/tune4` `fda2f760a` | direct-gather experiment; retained for bandwidth root-cause |

Per-PR branches base on the pinned `master`, not on `igpu`, so the upstream PR
does not contain the other patches. `igpu` cherry-picks accepted PRs only.
Worktrees: `llama-igpu`, `llama-tune4`, `llama-kvfast`, `llama-sparse`,
`llama-pr-base` (detached control at `d3178706c4`).

## Bench stack

- Throughput: `llama-bench` pp512/tg128; `llama-server` is only a `/health`
  startup smoke. KLD/PPL: `llama-perplexity` via `kld_upstream.sh`.
- Every model load runs under `systemd-run --scope -p MemoryMax=26G
  -p MemorySwapMax=0`, with `-lm mmap -lzm on -ot per_layer_token_embd=CPU`.
- KLD cap: full-vocab `--save-all-logits` holds `n_ctx * n_vocab * 4` f32
  bytes; on this 30 GiB host with the 19 GiB backbone the practical cap is ~4K
  (512 = 0.47 GiB, 4096 = 4.1 GiB, 8192 = 8.1 GiB borderline, 16384 = 15.2 GiB
  OOM). The sparse gate needs 12,306 KV at the default ratio, so 512/4K/8K do
  not fire it. The 16K sparse path is covered by PPL equality + sparse FA
  cases; a forced sparse KLD is `GGML_VK_FA_SPARSE_PREFILL_RATIO=1 --ctx 4096
  --chunks 1` on both arms.
- Models: split naming `Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf` +
  `-00002-of-00002.gguf`; `--ple` is gone from `config.yaml`, `models.ini`,
  `kld_upstream.sh`, and `prefill_ab.py`.

## Docs map

Canonical copies live on `main`: `AGENTS.md`, `README.md`,
`bench/HANDOFF.md`, `bench/docs/{METHOD,TUNING-ROLES,HISTORY}.md`,
`bench/results/README.md`. The direct suite symlinks these paths, so there is
one editable copy.

```
AGENTS.md                # non-negotiable suite rules
README.md                # what the fork is, build/run
HANDOFF.md               # this file: current state and next
docs/METHOD.md           # rooflines, hardware, KLD cap, harness, references
docs/TUNING-ROLES.md     # planner/implementer/reviewer/tester contract
docs/HISTORY.md          # append-only history (project, plans, iterations)
results/                 # per-iteration evidence and raw logs
results/drafts/          # PR/issue drafts; do not commit to the fork
results/archive/         # older iteration artifacts
```

`main` also carries `.github/workflows/igpu-release.yml`: scheduled + manual;
it rebases `igpu` onto `master`, builds Vulkan, pushes `igpu`, publishes an
`igpu-<sha>` prerelease, and opens an issue on a conflict/build failure. Enable
Actions in the fork; the upstream self-hosted jobs do not run.

The harness scripts/results are still a snapshot under `bench/` on `main`; the
direct tree is the working harness. A physical worktree move is deferred until
after the current probe because the scripts hardcode `ROOT`.

## Next

1. Finish the iter4 root cause (q8_0 direct vs q4_0/q5_1/f16 at 16K). If the
   gather is sector-bound, prototype whole-row wide loads (16 B/lane) instead
   of 16-element strips; if it is instruction/latency-bound, drop the direct
   gather and start the dense int8 MMQ loop (`MUL_MAT q8_0` + `q5_K`, 27% of
   time at ~14% of the int8 peak), then the MoE structural change.
2. Keep watching #34371.
3. `main` now has the `igpu-release` workflow (rebase, Vulkan build, release,
   failure issue); enable Actions and run it once manually to seed the release.
4. Keep the forced 4K sparse KLD for the next sparse change; a 16K full-vocab
   KLD is not feasible on this host.
5. Keep using the target repo's `skills/code-review/SKILL.md` on the committed
   tip before any PR.

## Host

Radeon 860M gfx1152, 8 CU, UMA 22.35 GiB GTT, 30 GiB RAM, secureblue Fedora 45,
kernel 7.3.6, RADV Mesa 26.2.8. Qwen4 IQ4_XS 19.11 GiB + Q8_0 engram
(39.36 GiB combined); Gemma4 QAT 13.27 GiB (Q4_0 tensors, hd=512 global layers).
