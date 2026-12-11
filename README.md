# llama-cpp-860M

A benchmark-first llama.cpp fork for RDNA3.5 integrated GPUs, developed on an
AMD Radeon 860M (gfx1152, Krackan Point): 8 CUs / 4 WGPs, wave32-native, UMA,
22.35 GiB GTT shared with the host.

This is not a distribution. It is a patch staging ground plus a reproducible
measurement harness. Current state lives in `HANDOFF.md`; stable method and
rooflines in `docs/METHOD.md`; history in `docs/HISTORY.md`.

## Branch model

| branch | role |
|---|---|
| `master` | read-only mirror of `ggml-org/llama.cpp`; never commit |
| `main` | harness, tests and docs; no source patches |
| `igpu` | release payload: pinned master + accepted patches/PRs; build target |
| per-PR branch | one branch per patch or upstream PR, based on the pinned master |
| experiment | throwaway tuning branch; deleted on reject |

`igpu` is rebuilt from the pinned master and the accepted patch set; PR branches
are not based on `igpu`, so an upstream PR never drags the other patches.

## Current payload

`igpu` is the local build target. At the time of writing it is pinned to master
`d3178706c4` plus:

- the KV dequant+transpose fast path for `q5_1`/`q5_0`/`q4_1`/`iq4_nl`
  (upstream PR #34371);
- the local sparse-prefill patch (`patches/sparse-prefill.patch`).

Older patch sets (`igpu/core`, `igpu/full`) are historical; see
`docs/HISTORY.md`.

## Docs map

```
AGENTS.md                # non-negotiable suite rules
README.md                # this file
HANDOFF.md               # current state and next target
docs/METHOD.md           # rooflines, hardware, KLD cap, harness, references
docs/TUNING-ROLES.md     # planner/implementer/reviewer/tester contract
docs/HISTORY.md          # append-only history
results/                 # per-iteration evidence and raw logs
```

## Build

Vulkan (the default target):

```bash
cmake -S . -B build-vk -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DGGML_VULKAN=ON -DGGML_NATIVE=ON -DLLAMA_BUILD_SERVER=ON -DLLAMA_CURL=OFF
cmake --build build-vk --target \
  llama-server llama-bench llama-perplexity test-backend-ops -j16
```

Run every model load under
`systemd-run --user --scope -p MemoryMax=26G -p MemorySwapMax=0` and pass
`-lm mmap -lzm on -ot per_layer_token_embd=CPU`; without lazy mode the PLE
loads resident and OOMs the session.

## Measurement rules

- Prefill is the server/`llama-bench` prompt rate, not TTFT. Same-batch
  comparisons only; thermal drift is ±2-3%.
- Throughput: `llama-bench` pp512/tg128. `llama-server` is a startup smoke only.
- Quality: upstream `llama-perplexity --kl-divergence` at the same binary
  control; see `docs/METHOD.md` for the KLD context cap and the forced sparse
  4K check.
- Every patch needs a manifest entry and an upstream PR/issue, or a written
  justification in `docs/HISTORY.md`.
- Do not commit model files, binaries, or PR/issue drafts.

## Upstream relationship

This is a public fork of [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp).
Upstream is tracked as a git remote; `master` is a 1:1 mirror. The payload is
rebased onto a pinned master SHA, not tracked continuously: llama.cpp lands
several commits a day, and a benchmark record is only meaningful against a fixed
base. General llama.cpp documentation lives upstream.
