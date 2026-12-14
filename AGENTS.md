# AGENTS.md

Instructions for anyone (human or agent) working in this repository.

## What this repo is

A **benchmark-first** fork of llama.cpp for RDNA3.5 integrated GPUs, developed on
an AMD Radeon 860M (gfx1152, Krackan Point):

- 8 CUs (4 WGPs), 2 SIMD/CU, wave32 native, RADV reports subgroup 64
- UMA, 22.35 GiB GTT shared with the host, `uma: 1`, no fp4; **bf16 is
  supported** (`v_dot2_f32_bf16`), but the bf16 *matvec* path converts to f32
  (`HARDWARE-gfx1152.md`)
- int8 dot product yes, FP16 dot2 yes, KHR_coopmat (coopmat1) yes, coopmat2 no

It is not a distribution. It is a patch staging ground + a reproducible harness.

## Read first

`HANDOFF.md` (current state + compaction block), `CHECKLIST.md` (**scratchpad**
of open work only - delete an item when it is done; durable facts belong in
HISTORY/HANDOFF/BENCHMARKS/AGENTS), `BENCHMARKS.md`
(numbers), `bench/docs/METHOD.md` (stable method), `bench/docs/TUNING-ROLES.md`
(loop contract).

## Docs: one purpose each

Every markdown file owns exactly one kind of content. If a fact has no owner in
this table, the topic needs a document or the fact belongs in `HISTORY.md` - it
must never be parked "somewhere so we do not lose it".

| file | owns | must not hold |
|---|---|---|
| `README.md` | what the fork is, build/run quickstart, pointers | numbers, plans, state |
| `AGENTS.md` | rules: language, measurements, gates, roles pointer | state, plans, numbers |
| `CHECKLIST.md` | open work in priority order (scratchpad) | completed items, decisions, numbers |
| `BENCHMARKS.md` | published numbers + how each was measured | plans, pending work |
| `bench/HANDOFF.md` | live state + the compaction block | plans (CHECKLIST), history (HISTORY) |
| `bench/README.md` | harness usage: commands, flags, runtime modes, outputs | protocol, state, numbers |
| `bench/host/README.md` | host/OS configuration the published numbers assume | device facts, numbers |
| `bench/docs/METHOD.md` | measurement protocol: shapes, pairing, KLD cap, traps | command reference (bench/README), state |
| `bench/docs/TUNING-ROLES.md` | planner/implementer/reviewer/tester contract | state |
| `bench/docs/RELEASE-igpu.md` | release policy, tag contract, rebase rules | numbers |
| `bench/docs/HISTORY.md` | append-only record of what happened | anything live |
| `bench/docs/UPSTREAMED.md` | what of ours has landed upstream: merged PRs, merge commits, our role, and the numbers a merge invalidates | plans, state, per-patch mechanism (STACK) |
| `bench/docs/STACK.md` | what this fork changes vs upstream: per patch source, mechanism, env gate, measured effect, numeric status, upstream PR/status | full tables (BENCHMARKS), plans, state |
| `bench/docs/{HARDWARE-gfx1152,ROOFLINE,PROFILING,HIP-RESOURCES}.md` | device and method references | state, plans |
| `bench/results/*.md` | one question = one file, with evidence and a verdict | cross-cutting plans, "current iteration" indexes |

## Language

**Python over bash.** Anything past a handful of lines is a Python script
(`bench/run.py` for measurement, `bench/tools/*.py` for analysis), runnable with
`uv run` and, when it grows dependencies, a PEP 723 inline block at the top. Bash
survives only for (a) thin release gates that already work
(`igpu_update.sh`, `sync_upstream.sh`, `build_igpu.sh`) and (b)
container-side glue that must run where `/opt/rocm` lives. Convert a shell
script when you next touch it rather than rewriting it for its own sake. Two harness bugs came from shell argument
handling (a `pkill` matching its own command line, a nested heredoc); that is the
reason for the rule.

- **Lint is part of the change:** `uvx ruff check bench` and `uvx ruff format
  bench` must pass (config in `pyproject.toml`) before committing Python.
- **Machine paths live in `.env`** (gitignored, template `.env.example`), read
  through `bench/benv.py`. Never hardcode a model, worktree or container path in a
  script; an exported variable of the same name overrides the file.

## Measurements: no throwaway scripts

Do **not** invent a benchmark script per question. That is how we ended up with
50 archived one-off drivers and numbers nobody could reproduce.

- If a measurement is needed more than once, or is a deliverable, it becomes a
  named entry in `bench/`: a subcommand of `bench/run.py` when it is a variant of
  an existing kind (`b`/`p`/`op`/`k`/`bundle`), otherwise a new script there.
- Every such script carries a header docstring saying what it measures, when to
  use it, what it is not for, and a usage example.
- Every published number says which script and which arguments produced it.
  `BENCHMARKS.md` rows name their `run.py` command; result docs name the driver
  and its env.
- Ad-hoc commands are for exploration only and never become evidence: re-run
  through the canonical entry point before quoting a number.
- Nothing is kept "just in case": retired scripts and superseded docs are
  **deleted**, not archived. Git history is the archive - recover a file with
  `git log --diff-filter=D --name-only`, then `git show <sha>^:<path>`.

## Non-negotiable rules

1. **Quality gate first — use the upstream tool.** Any patch that changes
   numerics is measured with **`llama-perplexity --kl-divergence`**
   (`bench/tools/kld_gate.py`, or `bench/run.py k`). Save the reference logits
   once per base build, then compare any build against them:

   ```bash
   llama-perplexity -m base.gguf -f corpus.txt -c 512 --chunks 4 \
     --save-all-logits base.kld
   llama-perplexity -m model.gguf -f corpus.txt -c 512 --chunks 4 \
     --kl-divergence --kl-divergence-base base.kld
   ```

   Keep `-c`, `--chunks` and the corpus identical between the two runs. This is
   full-vocab, reports mean/median/99.9/max and top-p agreement, and is the
   metric llama.cpp's quant PRs use.
   - **Measured 2026-12-10** (Qwen4 IQ4_XS, `-c 512 --chunks 4`): same-binary
     control = **Mean KLD -0.000000, max 4.3e-5, top-p 100.000%**; full vs base
     is **identical**; re-batching (`-ub` 128 vs 512) = **Mean KLD 0.011436 ±
     0.001126, max 0.465, top-p 97.549%**. The gate is "matches the same-binary
     control"; the floor is ~1e-2 mean KLD and ~2.5% top-1 flips.
   - **KLD context cap (measured 2026-12-11).** The upstream tool buffers
     `n_ctx * n_vocab * 4` bytes of f32 logits when `num_batches > 1`; the base
     file is compact, but the in-memory logits are the peak. With Qwen4
     (248,320 vocab, 19.1 GiB backbone, 30 GiB host) the practical full-vocab
     KLD cap is **~4K**: 512 = 0.47 GiB, 4096 = 4.1 GiB, 8192 = 8.1 GiB
     (borderline), 16384 = 15.2 GiB (OOM with the backbone). The cap is
     `(RAM - model - KV) / (n_vocab * 4)` tokens, not a fixed context.
   - **Same configuration on both sides — including the KV type.** A gate
     compares our build against the reference at the *same* KV quant (`q4_0` vs
     `q4_0`, `q8_0` vs `q8_0`, same `-c`, `--chunks`, `-ub`). The `q8_0 → q4_0`
     row in `BENCHMARKS.md` (mean KLD 0.0307) is **context, not a gate**: q4_0
     being worse than q8_0 is an upstream tradeoff that a user chooses, so the
     only question we answer is whether *our* q4_0 path is no worse than
     *upstream's* q4_0. Never gate a q4_0 arm against a q8_0 reference.
   - **Sparse-path numeric check.** The sparse prefill gate starts at
     `KV >= max(4096, ratio*n_kv_max)`. With Qwen4 (`n_kv_max ~ 2051`, default
     ratio 6) that is 12,306, so 512/4K/8K never fire it. For a full-vocab KLD
     on the sparse path, force the gate at 4K on both arms:
     `GGML_VK_FA_SPARSE_PREFILL_RATIO=1 bench/tools/kld_gate.py ... --ctx 4096 --chunks 1`.
     This is a forced numerics gate, not the production 16K shape; the
     production 16K sparse path is covered by 16K PPL equality plus the sparse
     `FLASH_ATTN_EXT` cases. q8_0 is expected bit-identical at control level
     (mean 0, max ~4.3e-5, top-p 100%); q4_1/q5_1 may differ by 1 ulp. A
     full-vocab 16K sparse KLD needs a streaming/per-batch tool patch; do not
     use a top-k approximation.
   - **Ubatch cap on perplexity.** Keep perplexity at `-ub 512`: `-ub 2048` with
     the packed 4-sequence batch (the default `-b 2048` over `-c 512`) tripped a
     **global OOM** on 2026-12-14 (the OOM killer took sway, waybar, tuned; the
     `amdgpu_vm_validate` errors in the log are consequences, not a GPU hang).
     The 20.7 GiB `per_layer_token_embd` is **not** the reason and is **not** an
     anonymous CPU buffer: it is read lazily from the mmap'd file
     (`TENSOR_READ_LAZY`, `-lzm on`; the loader logs
     `per_layer_token_embd.weight (size = 20752 MiB) lazy read enabled` and
     `enabling prefetch`), so it costs reclaimable page cache rather than RSS, and
     `-ot per_layer_token_embd=CPU` is ignored for it. The headroom the OOM ate
     was anonymous (KV plus the packed batch working set); the exact split has not
     been re-derived, so the cap stands on the measurement, not on a budget.
   - **Chunk-path numeric check.** A change inside the chunked GDN prefill is
     gated on `n_tokens >= 256`, but the standard `-c 512 --chunks 4` KLD shape
     packs 4 sequences of 128 tokens (`n_seq = -b/-c`), so it never exercises the
     path and the gate reads the floor for both arms. Use `--chunks 1 --ub 512`
     (one sequence, 512 tokens) for anything inside the chunk path; the chunk
     path's own delta vs the sequential kernel is ~0.012 mean KLD, so compare
     against that, not against a zero self-control.
   - **Decode-path numeric check.** The KLD gate batches 512 tokens, so a change
     that only selects a different kernel when `n_tokens == 1` is invisible to it.
     Gate those with `bench/run.py ppl --ub 1` at a depth where the path is
     active (e.g. `--ctx 12288` for a gate at `n_kv >= 8192`); it decodes every
     token and needs no logits file, so the full-vocab cap above does not apply.
     A 7th-patch example: 12K decode PPL 4.7780 (control) vs 4.7672 (tile).
   - **The custom KLD harness was removed** (2026-12-13; formerly `kld_full.py`,
     `kld_recompute.py`, `kld_corpus.py`, `quality_gate.py`, `noise_floor.py`,
     `run_kld_*`; recover from git history if ever needed). Do not use it as a
     gate. The old top-k path charged ~20.7 nats per top-20 boundary
     swap; `0.669762` was one token at p=0.038. `bench/tools/kld_gate.py` (or
     `run.py k`) is the only KLD runner.
   - A PR claiming a quality *improvement* still goes to a scheduled deep-test
     session; the routine gate only establishes non-regression.
   - Corpus: `bench/results/corpus-large.txt` (never trained on); use a recorded
     seed and the same sample for both arms.
   - CI can only build today. A lavapipe tiny-model run is a smoke test, not the
     real gate.
2. **No `--fit` on ROCm here.** `hipMemGetInfo` on this APU reports the full
   22.35 GiB free while >21 GiB is in use. Size `-c` explicitly from sysfs GTT.
3. **Prefill metric is not TTFT.** `prompt_per_second` excludes tokenization,
   queueing, HTTP and checkpoint restore. Say "prefill", not "TTFT".
   **Headline shape is `pp2048`** at depth, with `tg128` for decode. `pp512`
   spreads the fixed per-prefill cost over a quarter of the tokens and
   over-reports the amortized rate; do not publish it as the headline.
4. **Same-batch comparisons only.** Thermal drift is ±2–3%; A/Bs must be
   interleaved or run back-to-back, and include a same-binary control arm.
   **The one-owner rule covers the whole power package, not just the GPU.** The
   CPU cores and the CUs share a 65 W budget here, so no build, quantizer,
   compressor or other CPU-heavy job may run while a measurement is active:
   `bench/run.py` refuses to start if it sees `ninja`, `cc1plus`, `hipcc`,
   `llama-quantize`, `xz`/`zstd` and friends (override `BENCH_ALLOW_BUSY=1` only
   when the interference is intentional). Unexplained 2–4 % swings in the
   2026-12-14 E4 session were exactly this: a build ran inside the window.
5. **Every patch needs a manifest entry** in `patches/manifest.tsv` with an
   upstream PR/issue ref or `no-pr` plus a one-line justification in the note
   column; the full story goes to `bench/docs/HISTORY.md`.
6. **Do not commit model files, GGUF, or binaries.**
7. **Do not commit PR or issue drafts.** Keep them in the working
   directory, not in the repo's `docs/`.
8. **Prior art before implementation.** Before writing a new kernel or
   mechanism, search for an existing one: open upstream PRs and issues
   (`gh pr list --search`, `gh search issues`), the RDNA3.5 forks
   (`halo-box/strix-llama.cpp` and its PRs), and the merged history
   (`git log`). Put the links and a measured comparison in the plan. If a
   better implementation exists, port or reuse it; a homegrown version has to
   beat it by a measured margin to be worth carrying.
   - **Measured 2026-12-13 (iter9):** our homegrown sparse-MMA enablement got
     231 t/s at 64K; IMbackK's open PR #32741 got 245 t/s and was numerically
     exact where ours was not. Two days of our implementation were discarded
     because the prior-art check ran after the implementation, not before.
   - **"Already merged" is a claim to verify, not a fact** (2026-12-15, iter14):
     a plan asserted that #31234's q4_0/q8_0 tile loader was in our base, so the
     change would be ~100 lines; `git merge-base --is-ancestor fe1563f36
     fb7c8e979` says it is **not** (base `d6affb538` is one day older), and the
     diff became 5 files +248/−31 plus 8 generated TUs. Before citing a merged
     commit as present, run that check **in the worktree you will patch**; a
     document, a `CMakeCache` list or an upstream `git log` is not evidence.
9. **Benchmarks are part of the deliverable.** After any accepted change or tag,
   update `BENCHMARKS.md` and the headline table in `README.md` in the same
   session: number, date, tag/base, flags. A stale row is a bug, not a TODO.

10. **Upstream PR/issue numbers belong in docs, not in commit messages.**
    GitHub backlinks `#<n>` from commit messages into the PR/issue timeline, so a
    local commit that merely mentions someone's PR shows up as a cross-reference
    on their thread. Reference upstream work in a document instead, and write it
    plainly as `#<n>` — the one doc that tracks our own merges is
    `bench/docs/UPSTREAMED.md`. Same reasoning for `@user`: never mention a
    maintainer from this repo's history.

11. **Memory saved counts when it is not small.** A change that is bit-exact,
    strictly removes work, and returns **≥100 MB** of GTT/VRAM is worth carrying
    even when its speed effect is below the bar: it is a slot, a context step, or
    an ubatch at a pool where all three are scarce. Below 100 MB it is a rounding
    error and the speed evidence has to stand on its own.

## Layout

```
bench/run.py      THE measurement entry point (b/p/op/k/bundle)
bench/tools/      trace_bins.py and other analysis
bench/docs/       METHOD, TUNING-ROLES, RELEASE-igpu, HISTORY, device references
bench/results/    one markdown file per question (evidence + verdict)
patches/          format-patch series + manifest.tsv
build-igpu/       gitignored build output of bench/build_igpu.sh (live)
.opencode/        project-local agent setup: skills (llama-bench-workflow, vk-*)
                  and the loop agents planner / implementer / reviewer / tester
```

## Build

Vulkan (the default target):

```bash
cmake -S . -B build-vk -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DGGML_VULKAN=ON -DGGML_NATIVE=ON -DLLAMA_BUILD_SERVER=ON -DLLAMA_CURL=OFF
cmake --build build-vk -j16
```

ROCm/HIP (inside the `steambox` container, ROCm 10.2, native gfx1152):

```bash
export PATH=/opt/rocm/bin:$PATH
cmake -S . -B build-hip -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DGGML_HIP=ON -DGGML_VULKAN=OFF -DAMDGPU_TARGETS=gfx1152 -DGPU_TARGETS=gfx1152 \
  -DLLAMA_BUILD_SERVER=ON -DLLAMA_CURL=OFF
cmake --build build-hip -j16
```

## Benchmark a change

```bash
# prefill at depth, q8_0 KV, 64K and 128K
LLAMA_SERVER_BIN=build-vk/bin/llama-server python3 bench/prefill_ab.py \
  --label my-arm --ctx 131072 --depth 65536 --cold 67000 --reps 3 --cold-reps 1 \
  --ctk q8_0 --ctv q8_0 --ckpt 8 --cache-ram 512 --no-warmup

# decode
python3 bench/decode_bench.py --label my-dec --bin build-vk/bin/llama-server \
  --ctx 131072 --depth 65536 --gen 128

# quality gate (upstream): save base logits once, then compare any build
llama-perplexity -m models/base.gguf -f bench/results/ppl-sample.txt \
  -c 512 --chunks 4 --save-all-logits results/base.kld
llama-perplexity -m models/test.gguf -f bench/results/ppl-sample.txt \
  -c 512 --chunks 4 --kl-divergence --kl-divergence-base results/base.kld

# wrapper: same command, plus a ub floor if asked
bench/tools/kld_gate.py --base build-vk/bin/llama-perplexity \
  --test build-vk/bin/llama-perplexity --tag my-arm --floor

Check `prompt_n` on every arm: it must be ~2052 for an append arm with
checkpoint reuse. If it jumps to the full depth, the prefix cache failed and the
number is meaningless.

## Optional cheap checks (not gates)

- **NIAH / passkey** (`quality_tasks.py --only niah --scale lite`): 4 probes per
  KV (2×8K, 1×32K, 1×64K) ≈ **9–10 min per KV** including load; q8+q4 ≈ 20 min.
  `--scale full` adds positions and a 128K probe: ≈ 23 min per KV without 128K,
  ≈ 35 min with it.
## Adding a patch

1. Add the diff to `patches/` and a line to `patches/manifest.tsv` with its PR.
2. Commit it on `igpu/full` (or `igpu/core` if it is a measured win), never on `main`.
3. Bench it with a same-binary control.
4. Run the KLD gate against master at the same KV.
5. Only if it wins **and** the gate is at or below the measured re-batching
   floor does it move to `igpu/core`.

## Upstream first

The point of this repo is to get changes into llama.cpp, not to outlive them.
`bench/sync_upstream.sh` reports merged/changed/missing PRs. When a patch merges,
delete it from the manifest and rebase. Rebase weekly, not daily.
