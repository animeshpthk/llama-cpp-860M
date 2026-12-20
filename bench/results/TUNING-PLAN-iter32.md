# TUNING-PLAN — iter32

Status: **planned; GPU not yet run.** Active checklist item
`qwen4-ple-host-profile` (high/ongoing, promoted from backlog after the
2026-12-20 host-stage capture). This iteration is narrowed to **one host
mechanism**: replace the unconditional per-row `MADV_WILLNEED` prefetch policy
for host-resident PLE rows with a default-off, adaptive advice policy, and test
whether removing the measured readahead amplification removes enough host gap
to justify carrying it. No production source change before Stage-0; no async
ring or hot-row cache is bundled into the first patch.

Baseline source worktree `/var/home/fine/gitclones/igpu-build` HEAD
`d830ee1d3` (upstream `075e6c75d9` + 6 patches) and binaries in
`/var/home/fine/gitclones/llama-cpp-860M/build-igpu/bin` are untouched by this
plan. Canonical measurement entry point is `bench/run.py`; the `tester`
subagent is the only GPU owner.

## Target

**Qwen4-35B-A3B UD-IQ4_XS PLE host path at d0/d16K/d64K (prefill `pp2048`,
decode `tg128`): synchronous n-gram hash + per-row `MADV_WILLNEED` prefetch +
CPU `ggml_get_rows` on the lazy 20.27 GiB Q8_0 `per_layer_token_embd` table.**

Measured evidence from `bench/results/HOST-STAGE-PROFILE-2026-12-20.md`
(runtime and kernel traces, same baseline `d830ee1d3` build13526, Qwen4
`-fa on -ngl 999 -lm mmap -lzm on -ot per_layer_token_embd=CPU -ctk q8_0
-ctv q8_0`, `gpu-first`, `MemoryMax=27G`):

- **Prefill `pp2048@d0`:** traced wall `1275.6 ms` runtime / `1281.5 ms`
  kernel-only per 512-token ubatch; normal host gap **~11.5–12.3 ms**, while
  the prompt-boundary ubatch is **~134–136 ms** (runtime `idle_host 123.9 ms`;
  persists in kernel-only mode). That is ~**2.6 %** of a d0 `pp2048` run.
  Sampler burst: ~**8.3–8.8k minor faults** and ~**29 MiB reads** per
  512-token ubatch (8,192 PLE rows/ubatch), `rchar=0`; GGUF mapping RSS grows
  only ~229–261 MiB over the 9 s window while reads are ~202–205 MiB.
- **Decode `tg64@d0`:** traced wall **49.29 ms/token** runtime / **50.56
  ms/token** kernel; host gap **7.85 / 7.64 ms/token** (**15–16 %** of traced
  wall), split runtime `idle_api 5.42` + `idle_host 2.44` versus kernel-only
  all `7.64` in `idle_host`. Sampler window: **2.32 MiB read/token** for 16 PLE
  rows/token while GGUF mapping RSS grows only **~120 KiB/token** — **~19×
  readahead amplification**; `minflt 70.7–77.3/token`, `majflt 0.33–0.34/token`,
  sclk median 2862–2887 MHz. Same-session untraced `b abs tg128 -r3` control:
  **21.14 ± 0.59 t/s** (47.30 ms/token implied; ramp/r3-limited, not a
  published number).
- **Why this is the largest active deficit:** the remaining Qwen4 decode
  kernel budget is at the memory ceiling (`DECODE-BUDGET-2026-12-14.md`: IQ4_XS
  matvec ~100 GB/s of 102 measured / 128 vendor roof); the measured
  **7.6 ms/token host gap** is larger than every sub-2 % kernel lever left on
  the active list, and the prefill boundary spike is a separate fixed cost.
  This is currently the highest-priority active checklist item; other recent
  probes (Muse DFlash pipeline, Muse D128 attention spills, Gemma Q4_0 MMQ
  ubatch) closed without a production patch.

**Capacity context for any arm:** host 30 GiB RAM, gfx1152 22.35 GiB GTT,
`MemoryMax=27G`; PLE table is **20.27 GiB Q8_0 `[128, 160003584]`** (136 B/row;
`160,003,584 × 136 = 21,760,487,424 B`), lazy mmap, competing with the 19.1 GiB
backbone and host. Qwen4 full-vocab KLD OOMs the host (iter30 evidence:
`ROCm error: out of memory` with GTT ~19.6 GB) and stock 12K PPL OOMs; Qwen4
is not run at 384K (published max 128K; fit/headroom tight, e.g. Qwen
ctx225280 earlier ~174 MiB headroom; Muse deep64K has only 42.7 MiB headroom in
iter30). No 384K arm is planned; do not quote projections as measurements.

### Baseline code path (inspect exact lines in the probe worktree)

- `src/models/qwen4exp.cpp` (baseline `075e6c75d9` + carried patch 6; class
  `llm_graph_input_qwen4exp_ple` ~lines 1610–1720, `set_input` ~1638–1720,
  `build_inp_ple` ~1764–1785):
  - `load_arch_tensors` creates `per_layer_tok_embd` with `TENSOR_READ_LAZY`
    (baseline ~lines 236–250; verify with `rg -n`); `src/llama-model.cpp`
    inserts it into `can_prefetch` after `ml.done_getting_tensors()` when
    `ml.lazy.has(...)` (~line 2017); `src/llama-model-loader.cpp`
    `TENSOR_READ_LAZY` ~1502 marks the tensor lazy.
  - `llm_graph_input_qwen4exp_ple::set_input` hashes the n-gram indices on the
    host and calls `llama_prefetch_rows(ple, idx.data(), idx.size())` (~lines
    1711–1718), then uploads the **I32 rows** (`ggml_backend_tensor_set`) for
    `ggml_get_rows` in `build_inp_ple`; because `-ot
    per_layer_token_embd=CPU` the get_rows executes on the CPU backend.
- `src/llama-impl.cpp:22–40` `llama_prefetch_rows`: filters to host buffers,
  builds one `llama_memory_range` per row (`row_bytes`), calls `llama_prefetch`.
- `src/llama-mmap.cpp` `llama_prefetch` ~1065–1136: sorts/merges ranges,
  aligns to page boundaries, and issues **one `madvise(..., MADV_WILLNEED)` per
  merged range** on Unix (Windows uses `PrefetchVirtualMemory`). For random PLE
  rows this is effectively a synchronous per-row prefetch burst: 16 calls/token
  in decode, up to 8,192 calls per 512-token prefill ubatch. Skipping the
  advice does **not** change the bytes read by the gather; mmap demand paging
  still maps the rows, with the lazy ranges already carrying `POSIX_MADV_RANDOM`
  (`llama-mmap.cpp` ~746–748).

Prior evidence warns that `idle_host` is an aggregate outside HIP API, not a
named PLE function (`bench/docs/METHOD.md` §Host-stage profiling). Stage-0 must
therefore test the advice policy directly rather than attributing the entire
7.6 ms gap to PLE from the first capture.

## Prior art

Search performed before this plan against upstream open PRs/issues (upstream
master fetched at `cd2112da8` Dec 20), merged history, and
`halo-box/strix-llama.cpp` at `0d74e79f` (same gfx1151/RDNA3.5 family, 40 CU —
do not transfer its absolute microseconds). Full diffs/patches read for the
strix commits below; PR #33976 diff read from GitHub.

1. **Adopt as the prior-art mechanism — strix `LLAMA_PLE_ADVISE=2` adaptive
   `mincore` warm skip**, commit
   [`fd9dde007806816022468595aa96b17bb7bc5bbb`](https://github.com/halo-box/strix-llama.cpp/commit/fd9dde007806816022468595aa96b17bb7bc5bbb):
   - Patch comment/diff: in `qwen4exp_ple_host_gather`, sample residency of 64
     evenly spaced rows with `mincore()`; when ≥94 % resident (`resident >=
     n_s - n_s/16`, `n_rows >= 256`), skip the per-row `madvise(MADV_WILLNEED)`
     pass; when cold, keep the parallel readahead. `LLAMA_PLE_ADVISE`: `1`
     always advise (previous behavior), `0` never, `2` adaptive (strix default
     `2`); `LLAMA_PLE_STATS` logs sample/advise/dequant timing.
   - Mechanism claim in the commit: warm per-row madvise on 32,768 rows is pure
     syscall overhead; first ubatch gather ~120 ms on Flash-Next, cold table
     550+ ms without parallel advice; advice changes only paging, not bytes.
   - **Why adopt, with one deliberate difference:** this is the smallest
     host-only, semantics-preserving mechanism that directly targets the
     measured `MADV_WILLNEED` read amplification. Our default stays **off**
     (`unset`/`1` = today's unconditional advice) so the off path is identical
     until acceptance. Our measured decode gather is only 16 rows/token, so we
     extend the same policy with a small-gather rule (skip advice for `<256`
     rows; see Change) — otherwise decode would still take per-row readahead.
   - **Not blindly portable:** strix's numbers are comments on a different
     40-CU APU model with a disk `ple_disk` path and its own host worker; our
     d0 capture is the authority for Qwen4/d16K/d64K on gfx1152.

2. **Not primary — strix async PLE worker ring**, commit
   [`ace2e7b8c3ec689e2701bcc57931dd48d3883175`](https://github.com/halo-box/strix-llama.cpp/commit/ace2e7b8c3ec689e2701bcc57931dd48d3883175)
   (plus follow-ups `b88509c7` ring moved to context, `14ceb720` model
   prefetch virtuals):
   - `LLAMA_PLE_ASYNC` (strix default on): `llama_decode` starts a worker that
     gathers the whole batch one ubatch ahead into a two-window ring;
     `set_input` consumes only if recomputed indices match, else synchronous
     fallback. `LLAMA_PLE_ASYNC_CHECK=1` asserts byte identity;
     `LLAMA_PLE_STATS` logs hits/misses/wait.
   - **Why not primary here:** the inspected commit returns early for
     `n < 16` decode-sized batches (`!batch.token || n < 16`), so it does not
     overlap the single-token decode path that holds the measured 7.6 ms/token
     gap; it overlaps only intra-`llama_decode` prefill ubatches, and the first
     ubatch of a prompt still waits. It also needs context-level ring/race
     work (`b88509c7` later moved it to the context). Our measured normal
     prefill ubatch gap is only ~11.5–12.3 ms (the boundary spike is ~134 ms),
     not the 100–130 ms per-2048-token comment from strix; an async ring would
     spend complexity on at most the smaller normal gaps. **Do not bundle it
     into this production change.** If advice fails after Stage-0 because a
     phase timer isolates a large intra-prefill gather cost, test the strix
     ring as a separate planned mechanism with exactness/cross-depth race
     checks.

3. **Not primary — upstream open PR
   [#33976](https://github.com/ggml-org/llama.cpp/pull/33976)** “qwen4exp:
   cache hot PLE rows in RAM and upload dequantized embeddings” (head commit
   `fe7cd6e`, diff read):
   - Diff adds a model-level 4-way set-associative row cache
     (`N_SETS = 1<<17`, `WAYS = 4`, 524,288 rows; **36 MiB for IQ4_NL**; **68
     MiB for our Q8_0** at 136 B/row), host dequantization and a direct F32
     `ple_embd` graph input; misses still call `llama_prefetch_rows` (same
     per-row advice) and host dequantizes synchronously. Gate
     `LLAMA_QWEN4_PLE_CACHE` (default on).
   - Reported measurements: author Windows RTX 4070 8 GB, Q3_K_XL lazy
     IQ4_NL table: prompt **13.2→17.4 t/s**, generation **20.5→23.5 t/s
     (+14.6 %)**, identical 64-token greedy. Independent Linux review on RX 580
     8 GB + Ryzen 7 5700X 32 GB (mmap page-cached): prompt **214.61→214.14
     t/s (-0.2 %)**, generation **28.38→28.35 t/s (-0.1 %)**, PPL identical
     (3.7623); M4 review reported generation **5.1→5.3 t/s (+4 %)** with KLD at
     its control floor, and noted the RAM-cache INFO line was absent in
     `-ot per_layer_token_embd=CPU -lm mmap --lazy-mode on`.
   - **Why not primary:** the gain is platform/lazy-path dependent and the
     reviewer's Linux result is neutral; cache capacity is only 524,288 /
     160,003,584 = **0.33 % of rows**, so random n-gram misses retain the
     19× readahead; it adds a synchronous host dequant/upload path and 68 MiB
     host RAM in Qwen's tight 27G budget, with no ≥100 MB capacity return. Our
     primary advice policy removes the read-amplification mechanism on every
     row, including cold misses, at zero persistent memory cost. Keep #33976
     as a separate follow-up only if Stage-0 shows advice does not move the
     measured host gap but direct-F32/graph-split work does; do not mix it.

4. **Checked but not selected:** strix host multithread gather
   (`LLAMA_PLE_HOST_THREADS`, part of the same commits above) uses one thread
   for `n_rows < 2048` and 16 threads for 8,192-row prefill; it addresses
   dequant/fault serialization, not the measured readahead volume, and would
   add a thread pool to a host path that currently has no worker ownership
   (another race/lifetime surface). Strix `LLAMA_PLE_DIRECT` / disk-reader
   path is not in our baseline and is a larger disk-I/O design; not this
   iteration. No other open upstream/merged qwen4exp PLE mechanism was found
   in the prior-art sweep; strix's device-kernel prefetch/fixed-grid work is
   in the separate checklist item `qwen4-decode-smallweight-prefetch`.

## Change

**One mechanism: default-off, generic host row-prefetch advice policy**
(`LLAMA_PLE_ADVISE`) in `src/llama-impl.cpp::llama_prefetch_rows`
(`src/llama-impl.cpp:22–40`), reusing strix `fd9dde00`'s adaptive-warm-skip
idea and keeping the existing `llama_prefetch`/`llama-mmap.cpp` advice code
untouched for the off path.

### Env gate

`LLAMA_PLE_ADVISE` (host-only, cached once; invalid value warns once and
behaves as `1`):

- **unset / `1` — default/off, identical to today:** unconditional current
  `llama_prefetch(mr)` call with per-row `MADV_WILLNEED` (exact existing
  `llama-impl.cpp`/`llama-mmap.cpp` behavior).
- **`0` — diagnostic no-advice arm:** return before building ranges/advice; the
  CPU `get_rows` still demand-faults the same bytes. This is a Stage-0
  bound/ablation, not assumed to be the shipping policy.
- **`2` — adaptive candidate:**
  - for `n_rows < 256` (decode-sized gathers, including our 16-row/token
    decode): skip the per-row advice (no `llama_prefetch` call);
  - for `n_rows >= 256` (prefill-sized gathers): sample up to 64 evenly spaced
    rows with `mincore()` on Linux, page-aligned, checking the page containing
    each row; if ≥94 % of the sample is resident (`resident >= n_s - n_s/16`),
    skip the advice; otherwise keep the current `llama_prefetch` call;
  - on non-Linux or if `mincore`/`sysconf` fails, keep current advice;
  - optional `LLAMA_PLE_STATS=1` (default off) emits one diagnostic line per
    prefetch call: `n_rows`, resident sample, advise yes/no, elapsed µs. This
    is a source-side phase-timer aid, not a harness change; unset has no
    attachment.
- **Genericity:** no model/layer/expert/shape hardcoding. The helper is shared
  by every host row-prefetch caller (`qwen4exp.cpp`, `gemma4.cpp`,
  `deepseek41.cpp`, `hy-v4-flash.cpp`); the `256` threshold is the same
  gather-size split used by strix's sampling condition, not a model shape. If
  a model has no lazy host prefetch, the gate is never reached.

### Probe/worktree contract

- Create fresh worktree `$BENCH_SRC/llama-iter32` branch `iter32-ple-advise`
  from `/var/home/fine/gitclones/igpu-build` HEAD `d830ee1d3`; never modify
  `igpu-build` or `build-igpu/bin`.
- Proposed diff is limited to host code in `src/llama-impl.cpp` (Linux
  `#include <sys/mman.h>`, `<unistd.h>`, `<cstdlib>` as needed; no device
  `.cu`/shader changes) and optionally a couple of headers already included.
  Keep the off path textually identical: only
  `LLAMA_PLE_ADVISE` unset/`1` runs the current body; `0`/`2` are new branches
  after the existing host-buffer/row validation. Device objects must remain
  identical; verify with static object metadata/`.text` equality (or
  equivalent controlled proof) and report the diff path
  `/tmp/opencode/iter32.diff`.
- No harness change is required before this probe: `bench/run.py host` already
  supports d0/d16K captures and `bench/run.py k/ppl/op/server/b` cover the
  matrix. Do **not** extend host traces to d64K or 384K by default: the 16K
  trace cap and multi-minute fill/perturbation make that poor evidence; d0
  host capture + untraced paired d0/d16K/d64K e2e is the plan. `LLAMA_PLE_STATS`
  in the probe supplies per-call attribution only if Stage-0 host capture is
  ambiguous.
- No PR, issue comment, push, `BENCHMARKS.md`/`README.md` update, or
  `patches/`/`manifest.tsv` change before reviewer acceptance.

## Expected gain

Confidence is separated into mechanism and speed because the first capture
measured the read volume but not an isolated PLE timer:

- **Read volume / syscall mechanism (high confidence, ~80–90 %):** under the
  current per-row advice path, every decode token issues 16 `madvise` calls
  and the sampler records **2.32 MiB read/token** for **~64–120 KiB/token**
  mapped PTE/page growth (~19×). If advice is the source of the excess, the
  `=2` small-gather arm reduces decode reads to the demand-fault floor:
  16 rows × 4 KiB page = **64 KiB/token** (≈36× less than 2.32 MiB/token;
  allow up to ~120 KiB/token with page crossing/other host pages). At prefill
  512 tokens, 8,192 rows × 4 KiB = 32 MiB raw demand-fault floor vs the
  measured ~29 MiB read/ubatch; the adaptive warm-skip only removes advice
  when a sample is resident, so it cannot turn a cold prefill into serial
  8,192-page-fault I/O. **This is a hypothesis to verify by Stage-0; do not
  quote the read-byte reduction as an achieved speed.**
- **Decode speed arithmetic:** published baseline `tg128` d0/d16K/d64K =
  **23.74 / 23.21 / 21.99 t/s** (42.1 / 43.1 / 45.5 ms/token). Traced host gap
  is **7.64–7.85 ms/token (15–16 % of traced wall)**; the same-session
  untraced control implied 47.3 ms/token. Even if only the advice/readahead
  share is removed, the **ceiling is up to ~+15 %** if the entire gap is PLE;
  a 1–3 ms/token recovery is **+2.2–7.1 %** at the ~42–47 ms baseline, and
  the 2 % bar requires only ~**0.85–0.95 ms/token** (about 11–12 % of the
  measured gap). Realistic pre-registered estimate: **+1–5 %, central
  ~+2–3 %**, confidence **medium-low (~35–45 %)** of clearing the 2 % bar
  before Stage-0; if only tracing/HIP-API overhead is blamed, the untraced
  control and kernel-only trace already rule that out, but page-fault
  serialization can still offset the win.
- **Prefill speed arithmetic:** boundary spike **134–136 ms per 2048-token
  prompt** is up to **2.6 %** of a d0 run; normal ubatches are 11.5–12.3 ms
  and the boundary is one of four ubatches. At 16K/64K, the same fixed host
  work is a smaller fraction of the longer prefill wall (attention grows), so
  **do not claim 2 % prefill at deep depth**. Adaptive warm-skip may reduce
  the boundary only when sampled rows are resident; the expected prefill
  benefit is **0 to ~2.6 % at d0, decreasing with depth**, and **prefill no
  regression is mandatory** because the primary expected win is decode.
- **Capacity:** expected no GTT change; host page-cache/read volume should
  fall, not rise. No ≥100 MB GTT/RAM capacity return is claimed (AGENTS rule
  11); any capacity benefit is only a measured side effect if observed.
- **Overall confidence:** advice-only semantics are exact by construction
  (advice affects paging, not the bytes handed to the graph); the material
  speed effect is **unproven until Stage-0** and must not be projected from
  this profile.

## Test matrix

All runs through `bench/run.py` by the `tester` subagent, `gpu-first`
(`tuned-adm active`, `platform_profile=performance`), `MemoryMax=27G` /
`MemorySwapMax=0`, no build/CPU-heavy jobs, `BENCH_ALLOW_BUSY` never set,
raw runs under `$BENCH_ROOT/results/runs/iter32-*`. Record binary sha,
`summary.tsv`, logs, and sclk. Fixed model flags (from `run.py`): Qwen4
`-fa on -ngl 999 -lm mmap -lzm on -ot per_layer_token_embd=CPU -ctk q8_0
-ctv q8_0`; fixed shipped env `GGML_CUDA_MMVQ_FQ=2 LLAMA_IDX_K_RAW=1` on both
arms. Candidate binary `$BIN=$BENCH_SRC/llama-iter32/build/bin`; arm `A=1`
(control/current), `B=2` (adaptive candidate); diagnostic `Z=0`.

### Tier 0 — build proof, exactness, controls (no full speed matrix yet)

1. **Static/build proof:** canonical dual build in `steambox` (README
   commands), rc0; `test-backend-ops` and host binaries built; compare
   baseline vs probe device objects (metadata/`.text` unchanged) and verify
   only host-source diff; report `/tmp/opencode/iter32.diff` and candidate
   shas.
2. **Gemma 26B Q4_K_XL generic KLD control** (the shared helper path on the
   established baseline-control model; same binary, KV q8_0, gates fixed):
   ```bash
   BENCH_MODEL=/var/home/fine/gitclones/llama.cpp/models/Gemma4-26B-A4B-QAT-Q4_K_XL.gguf \
   bench/run.py k iter32-t0-gemma-kld "$BIN/llama-perplexity" "$BIN/llama-perplexity" \
     --ctx 512 --chunks 4 --ub 512 --kv q8_0 --dev ROCm0 \
     --env-base GGML_CUDA_MMVQ_FQ=2 --env-base LLAMA_IDX_K_RAW=1 --env-base LLAMA_PLE_ADVISE=1 \
     --env-test GGML_CUDA_MMVQ_FQ=2 --env-test LLAMA_IDX_K_RAW=1 --env-test LLAMA_PLE_ADVISE=2
   ```
   Require mean KLD **0.000000**, max **≤4.3e-5**, 99.9 % at floor,
   top-p **100 %**, PPL identical (expected 2409.2726 class).
3. **E4B safe decode-path PPL control** (same binary arms; safe `ctx4096 ub1
   chunks1`; avoids the known 12K stock full-vocab reserve OOM):
   ```bash
   BENCH_MODEL=/var/home/fine/gitclones/llama.cpp/models/gemma-4-E4B-it-qat-UD-Q4_K_XL.gguf \
   bench/run.py ppl iter32-t0-e4b-adv1 "$BIN/llama-perplexity" \
     --ctx 4096 --ub 1 --chunks 1 --kv q8_0 --dev ROCm0 \
     --env GGML_CUDA_MMVQ_FQ=2 --env LLAMA_IDX_K_RAW=1 --env LLAMA_PLE_ADVISE=1
   BENCH_MODEL=/var/home/fine/gitclones/llama.cpp/models/gemma-4-E4B-it-qat-UD-Q4_K_XL.gguf \
   bench/run.py ppl iter32-t0-e4b-adv2 "$BIN/llama-perplexity" \
     --ctx 4096 --ub 1 --chunks 1 --kv q8_0 --dev ROCm0 \
     --env GGML_CUDA_MMVQ_FQ=2 --env LLAMA_IDX_K_RAW=1 --env LLAMA_PLE_ADVISE=2
   ```
   Require identical printed PPL (full digits) and rc0 (prior safe-control
   value 45.9449 ± 3.84970 class).
4. **Qwen4 path exactness** (Qwen4 full-vocab KLD is not run: documented host
   OOM in iter30; stock 12K PPL is unsafe. Use deterministic greedy server
   digest with the exact Qwen4 lazy-PLE flags, `pp512` exercises a full
   8,192-row prefill gather and `tg64` exercises 16-row decode gathers):
   ```bash
   bench/run.py server iter32-t0-qwen-greedy-adv1 "$BIN/llama-server" \
     --np 1 --ctx 4096 --pp 512 --tg 64 --reps 1 --dev ROCm0 --gtt-trace \
     --env GGML_CUDA_MMVQ_FQ=2 --env LLAMA_IDX_K_RAW=1 --env LLAMA_PLE_ADVISE=1
   bench/run.py server iter32-t0-qwen-greedy-adv2 "$BIN/llama-server" \
     --np 1 --ctx 4096 --pp 512 --tg 64 --reps 1 --dev ROCm0 --gtt-trace \
     --env GGML_CUDA_MMVQ_FQ=2 --env LLAMA_IDX_K_RAW=1 --env LLAMA_PLE_ADVISE=2
   ```
   Compare `content_sha256`, `content_len`, `predicted_n=64`, and
   `tokens_sha256` when emitted; require identical outputs and rc0. (The
   generic Gemma KLD + E4B PPL above cover the CPU get_rows/decode math; Qwen4
   server is the direct path exercising the lazy PLE host gather without an
   OOMing full-vocab buffer.)
5. **`test-backend-ops` guard:** no device kernel changed; run targeted
   GET_ROWS correctness both gates, and record object equality:
   ```bash
   bench/run.py op iter32-t0-getrows-adv1 "$BIN/test-backend-ops" GET_ROWS \
     --test --dev ROCm0 --env GGML_CUDA_MMVQ_FQ=2 --env LLAMA_IDX_K_RAW=1 --env LLAMA_PLE_ADVISE=1
   bench/run.py op iter32-t0-getrows-adv2 "$BIN/test-backend-ops" GET_ROWS \
     --test --dev ROCm0 --env GGML_CUDA_MMVQ_FQ=2 --env LLAMA_IDX_K_RAW=1 --env LLAMA_PLE_ADVISE=2
   ```
   Require equal pass counts, zero failures, rc0. (If the reviewer requests a
   full `FLASH_ATTN_EXT` gate, it is redundant for a host-only no-device diff,
   but can be added without changing this plan's mechanism.)
6. **Invalid env:** one short untraced run with `LLAMA_PLE_ADVISE=abc`:
   ```bash
   bench/run.py b abs iter32-t0-invalid-adv "$BIN/llama-bench" 0 \
     --pp 0 --tg 8 --reps 1 --dev ROCm0 \
     --env GGML_CUDA_MMVQ_FQ=2 --env LLAMA_IDX_K_RAW=1 --env LLAMA_PLE_ADVISE=abc
   ```
   Require rc0, one warning, behaves as off/`1`, no crash; raw log kept.
7. **Stage-0 host capture/ablation (d0; runtime and kernel cross-check):**
   Use `run.py host`, Qwen4, `--reps 2`, `--sample-interval 0.05`, exact flags
   supplied by `run.py` plus fixed env; arms `1`, `2`, diagnostic `0`:
   ```bash
   # prefill pp2048@d0
   bench/run.py host iter32-s0-pp2048-kern-adv1 "$BIN/llama-bench" 0 \
     --pp 2048 --reps 2 --dev ROCm0 --sample-interval 0.05 --trace-mode kernel \
     --env GGML_CUDA_MMVQ_FQ=2 --env LLAMA_IDX_K_RAW=1 --env LLAMA_PLE_ADVISE=1
   # repeat for adv2 and diagnostic adv0; repeat adv1/adv2 with --trace-mode runtime
   # decode tg64@d0: --pp 0 --tg 64 --reps 2, kernel mode adv0/1/2 and runtime adv1/2
   ```
   Collect per-bin `host-bins-*.tsv`, `host-report-*.json`, sampler window
   `read_bytes`, minflt/majflt, GGUF mapping RSS, sclk, host gap split, prompt
   boundary gap; compare `adv2` vs `adv1` in both trace modes (read bytes are
   expected to be trace-mode invariant; never use traced t/s as e2e).
   **Pre-registered Stage-0 stop/continue rules:**
   - **Continue to Tier 1** if `adv2` host trace shows decode `read_bytes/token`
     reduced by **≥2×** (target ≥5×; floor ~64–120 KiB/token) **and** no
     measured e2e regression >1 % in a quick same-binary `tg128@d0` r3
     order-reversed pair, **and** either decode or prefill is directionally
     positive; if `resident` is too low for large gathers, record that prefill
     warm-skip did not fire and still test decode.
   - **Stop with no production patch** if `adv2` read_bytes/token is not
     reduced ≥2×, or kernel-only decode/prefill host gap does not move and
     quick e2e is flat/regressing, or mode `2` causes a >1 % regression from
     serial faults. In that case do not spend the full d16K/d64K matrix; mark
     hypothesis falsified and re-rank (Next if it fails).
   - Optional diagnostic `adv0` only to bound: if `adv0` is dramatically worse
     than `adv1`/`adv2` on prefill, that confirms cold serial faults are real
     and `adv2`'s warm/cold guard is doing its job; if `adv0` is uniformly
     better, record it as a Stage-0 finding for a focused re-plan, do not
     silently change the candidate.

### Tier 1 — same-binary interleaved e2e matrix (only after Stage-0 passes)

All `b abs` via `run.py`, `-r 5`; every cell uses one order-reversed block
`A=1, B=2, B=2, A=1` in the same session (if the two paired directions differ
by >1 % or spread is >1 %, run one extra `A,B,B,A` block and report all;
do not pick the favorable block). Add `--gtt-trace` on the paired runs to
confirm no GTT/headroom change. No baseline/upstream pairing is needed: the
same binary with `LLAMA_PLE_ADVISE=1` is the control; published baseline rows
above are context only, not paired evidence.

- **Prefill headline `pp2048` at d0, d16384, d65536**:
  `bench/run.py b abs <tag> "$BIN/llama-bench" <depth> --pp 2048 --tg 0
  --reps 5 --dev ROCm0 --gtt-trace --env GGML_CUDA_MMVQ_FQ=2 --env LLAMA_IDX_K_RAW=1 --env LLAMA_PLE_ADVISE=<1|2>`
  (tags `iter32-t1-pp-d{0,16k,64k}-{adv1,adv2}-r{1,2}` in `A,B,B,A` order).
- **Decode headline `tg128` at d0, d16384, d65536**:
  `run.py b abs ... <depth> --pp 0 --tg 128 --reps 5 --dev ROCm0 --gtt-trace
  --env ... --env LLAMA_PLE_ADVISE=<1|2>` (same order/tags).
- **Server continuous guard, d0** (exercises `/completion` continuous path;
  same raw request/flags, order-reversed blocks):
  ```bash
  bench/run.py server iter32-t1-srv-d0-adv1 "$BIN/llama-server" \
    --np 1 --ctx 4096 --pp 512 --tg 64 --reps 3 --dev ROCm0 --gtt-trace \
    --env GGML_CUDA_MMVQ_FQ=2 --env LLAMA_IDX_K_RAW=1 --env LLAMA_PLE_ADVISE=1
  bench/run.py server iter32-t1-srv-d0-adv2 "$BIN/llama-server" \
    --np 1 --ctx 4096 --pp 512 --tg 64 --reps 3 --dev ROCm0 --gtt-trace \
    --env GGML_CUDA_MMVQ_FQ=2 --env LLAMA_IDX_K_RAW=1 --env LLAMA_PLE_ADVISE=2
  ```
  Require identical `content_sha256`/`content_len`/predicted tokens, no
  >1 % decode regression; this is a guard, not a substitute for `tg128`.
- **Depth/capacity caveat:** d0/d16K/d64K are the minimum depth matrix; do
  not run d128K/384K in this iteration. Qwen4 384K is not loadable within the
  published context/headroom envelope; record unmeasured, do not project.
  At d64K confirm GTT peak/headroom from `--gtt-trace` stays without a new
  OOM or >1 % regression; if a run OOMs or headroom shrinks unexpectedly,
  stop that cell and report the precondition failure, do not substitute.

### Tier 2 — conditional attribution/harness

No harness extension is required. If Tier 1 is positive but the mechanism is
still ambiguous, add only an already-default-off `LLAMA_PLE_STATS` log in the
probe (no new benchmark script) to print per-prefetch `n_rows`, resident
sample, advise decision, and time at d0; do not add a new driver or change
`run.py` thresholds. Do not run d16K host trace until Stage-0 d0 is
interpretable; if needed, a single `run.py host` kernel-mode d16K capture is
allowed under the existing 16K cap, but is not required for acceptance.

## Accept criteria

1. **Primary speed bar:** at least one headline decode cell (`tg128` at d0,
   d16K, or d64K) shows **≥+2.0 % e2e** for `LLAMA_PLE_ADVISE=2` vs `=1`
   in the same-session order-reversed paired mean, with **no measured cell
   regression >1 %** across `pp2048` d0/d16K/d64K, `tg128` d0/d16K/d64K, or
   d0 server; both paired directions must be directionally consistent (if one
   direction is <0 and the other >2 %, run the extra block; do not accept a
   single-block sign-flip). The headline is `pp2048` prefill at depth / `tg128`
   decode; do not substitute `pp512`.
2. **Pre-registered exception (only if the speed bar is not met):** the
   advice policy may be accepted below the speed bar only if **all** of:
   (a) it is **bit-exact/semantics-exact** — Gemma KLD at the same-binary
   control floor (mean `0.000000`, max `≤4.3e-5`, top-p 100 %, PPL identical),
   E4B PPL identical, Qwen4 greedy `content_sha256`/token digests identical;
   (b) it **strictly removes work** — host evidence shows a large reduction in
   `MADV_WILLNEED` calls/read bytes (pre-registered floor: decode sampled
   `read_bytes/token` reduced ≥2×, with target ~19×) and source review confirms
   only the advice path is skipped, not any math/bytes handed to the graph;
   (c) **no regression** >1 % at any measured depth/shape (including prefill
   no-loss), (d) GTT/host RSS no regression/OOM; **explicitly not a capacity
   claim** (no ≥100 MB return claimed). This is the A1b/iter16-style
   exception variant; if any condition fails, reject the patch and re-rank.
3. **Quality/numerics:** Tier-0 Gemma KLD and E4B PPL above at control floor;
   Qwen4 greedy server identity; `GET_ROWS --test` pass both gates with equal
   counts; invalid env warns once and behaves off; no Qwen4 KLD claim (OOM
   precondition documented); no quality improvement claim.
4. **Generic/off-path contract:** no model/layer/expert/shape hardcoding;
   gate unset/`1` path identical to baseline (reviewer + static proof);
   canonical dual build rc0; device objects unchanged; no harness/new script
   changes beyond any explicitly optional stats; no PR/upstream comment;
   all raw evidence under `$BENCH_ROOT/results/runs/iter32-*`, binaries
   unchanged in `build-igpu/bin`.
5. **Measurement validity:** `gpu-first` verified, `MemoryMax=27G`, busy
   guard idle, no builds/CPU-heavy jobs during runs, order-reversed
   interleaved pairs, sclk recorded, traced throughput never quoted as e2e,
   and d0/d16K/d64K minimum cells attempted; any skipped/OOM cell reported
   as unmeasured (not silently replaced).

## Risks and what would prove the plan wrong

- **Attribution risk (largest):** the first host capture measured a 7.6–7.9
  ms aggregate gap, not a named PLE function; `idle_host` also contains input
  copies/hash/graph splits. If Stage-0 shows advice removal leaves read_bytes
  or host gap unchanged, the PLE madvise hypothesis is falsified; stop and
  re-plan rather than attributing the rest to PLE.
- **Cold-fault serialization:** skipping per-row advice for decode may replace
  parallel readahead with 16 serial mmap faults/token (or 8k serial faults if
  mis-gated on prefill), making decode/prefill slower on this NVMe/30 GiB
  host. `=0` vs `=1` host captures and quick paired `tg128` catch this; any
  >1 % regression rejects `=2` (or requires a revised plan, not an improvised
  threshold).
- **`mincore`/mmap semantics:** sample only valid page-aligned addresses of
  the host tensor; if `mincore` fails, keep advice; no `MADV_WILLNEED` removal
  may alter output bytes (it should not). Verify exact gates and no OOB for
  F32/Q8_0 rows, multi-sequence/image batches, and non-Linux fallback.
- **Memory/headroom:** Qwen4 is already tight under 27G with the 20.27 GiB
  lazy table; 384K is out of scope and stock Qwen KLD/12K PPL are known OOMs.
  Host RSS/GTT growth or an OOM at d64K rejects the arm; no cache/RAM buffer
  is added by this plan (unlike #33976's 68 MiB Q8_0 cache).
- **Trace/thermal bias:** tracing perturbs host timing; d0/d16K/d64K fill
  heats the box and runs are long. Reconcile runtime vs kernel host traces,
  use same-session untraced `b abs` order-reversed pairs with `-r 5`, record
  sclk, never interpret a single traced throughput; abort/redo confounded runs
  rather than patching the result. No builds or CPU-heavy jobs beside a run.
- **Prior-art scope creep:** #33976's hot-row cache/async ring and strix's
  worker thread are not part of this primary change. If Stage-0 fails, do not
  add them mid-iteration or claim the Windows +14.6 % result transfers to
  gfx1152/Linux; any such follow-up needs its own plan, memory/race analysis,
  and exactness gate.
- **What would prove the plan wrong:** Stage-0 shows no ≥2× read-byte
  reduction or no host-gap movement; quick paired `tg128@d0` regresses >1 %;
  d16K/d64K or prefill regresses >1 %; exactness gates fail; or the measured
  speed gain stays below 2 % with no pre-registered exception conditions met.
  Then no production patch is carried; baseline and published docs remain
  unchanged.

## Next if it fails

1. **Stop/no-ship at Stage-0 or Tier-1:** delete probe worktree/branch and
   binaries after preserving `/tmp/opencode/iter32.diff` and raw runs; leave
   baseline `d830ee1d3`/`build-igpu/bin` untouched; record the falsified PLE
   advice attribution in the result/evidence doc. Do not reopen `madvise`
   without a new mechanism.
2. **Re-rank (do not improvise):** the next queued high target is
   **`qwen4-decode-smallweight-prefetch`** — port/evaluate strix commit
   [`e59e505d`](https://github.com/halo-box/strix-llama.cpp/commit/e59e505d24e3bfcf8bf6cd0cd88f1191a600af63)
   / [`28caec64`](https://github.com/halo-box/strix-llama.cpp/commit/28caec6484b312a96eb876beacdb34c52dc05b87)
   side-stream L2 prefetch of small decode weights (prior measured Qwen4 gfx1151
   `tg128` 50.4→54.4 t/s, +7.9 %, read-only), validated on our IQ4_XS with
   paired 0/16K/64K decode, prefill guard, exact outputs/KLD; then
   `muse-adaptive-draft-length` (strix `--spec-draft-adaptive`; deep
   acceptance 12.15 %).
3. **If Stage-0 shows advice lowers read_bytes but e2e is flat/within noise:**
   either reject under the speed bar unless all pre-registered exception
   conditions (including no regression and exactness) are met, or if a
   remaining PLE phase is still large, write a **separate** plan for the
   source-timer + async ring (`ace2e7b8`) or hot-row/direct-F32 arm (#33976)
   with explicit memory/capacity and cross-depth race tests. Do not fold it
   into this patch or quote the Windows result as a gfx1152 measurement.
