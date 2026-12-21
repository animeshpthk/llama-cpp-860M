# Muse/Gemma hybrid KV serving state — 2026-12-21

Question: what do the native-HIP hybrid KV configurations and unified-KV
capacity envelope look like for Muse/Gemma serving on the 22.35 GiB GTT APU?

## Muse (`MuseChat`)

Scratch hybrid build `/var/home/fine/llama-swap/muse-kv/bin/llama-server`
(base `d830ee1d3`, PR #35154 SWA-cache-type support + native HIP IQ4_NL
vec/tile FA instances; source worktree
`/var/home/fine/llama-swap/bench/direct/src/llama-iter35`, saved patch
`/var/home/fine/llama-swap/muse-kv/muse-kv-hybrid.patch`).

Live config: `PARALLEL=2`, `KV_UNIFIED=1`, `CTX=393216`, `CTK/CTV=iq4_nl`,
`CTK_SWA/CTV_SWA=f16`, `IMAGE_MAX_TOKENS=4096`, slot
`MuseChat-iq4nl-swa16-np2-kvu.slot`. Muse has 52 layers = 13 global
(global cache scales with context) + 39 SWA (window 2048, ring bounded).

Measured runs (tester, ROCm0):
- `muse-ctx384k-iq4nl-f16swa-img4k` (np1, ctx393216, image cap4096):
  global KV **1404.0 MiB** (13 layers), SWA f16 **97.5 MiB** (2560 cells),
  rotation 1.02 MiB, request compute 594.52 MiB, mmproj compute 1433.81 MiB,
  peak GTT **21,830.0 MiB**, headroom **1,058 MiB**.
- `muse-smoke-hip-iq4nl-f16swa-np2-kvu-img4k` (np2+kvu, ctx393216, cap4096):
  global 393216 cells (1 stream) **1404.0 MiB**, SWA f16 **175.5 MiB**
  (4608 cells = `2*2048+512`), draft SWA 90 MiB, mmproj compute 1433.81 MiB,
  peak GTT **21,957.2 MiB**, headroom **931.0 MiB**; both slots ran, no OOM.
- Capacity slope from lv4/lv5 accounting and measured points: global
  `iq4_nl` 3,744 B/token + F16 mask 1,024 B/token (ubatch 512) =
  **4,768 B/token (0.00455 MiB/token)**. At the live 4K image cap:
  384K headroom 931 MiB; 448K ~760 MiB; 480K ~611 MiB; 512K ~462 MiB.
- SWA f16→q8_0 would save only **42.7 MiB net** (97.5→51.8 MiB plus 3.05 MiB
  rotation), ~9.4K extra context; keep f16 SWA.

Speed smoke `muse-smoke-hip-iq4nl-f16swa-perf` (np1, 256K, cap1024, 188
prompt / 16 decode, DFlash 13/25, identical output hash): on battery with
TuneD `throughput-performance`/`platform_profile=performance`, prompt
**59.98 t/s**, decode **12.95 t/s**, wall **4.30 s**, GTT peak 20,143 MiB.

## Gemma (`GemmaChat`)

Same hybrid binary (`SERVER_BIN=/var/home/fine/llama-swap/muse-kv/bin/llama-server`),
live config `PARALLEL=4`, `CTX=524288` (4×131072), `CTK/CTV=iq4_nl`,
`CTK_SWA/CTV_SWA=f16`, slot `GemmaChat-iq4nl-swa16.slot`. Gemma4-26B has
30 layers = 5 global (D512, GQA2) + 25 SWA (D256, GQA8, window1024);
draft MTP layers share target KV.

Measured `gemma-smoke-hip-iq4nl-f16swa-np4-512k` (ctx524288, q8→iq4_nl
global, f16 SWA, BF16 mmproj, MTP n_max4): main global KV **2880.0 MiB**,
SWA f16 **1200.0 MiB** (4 streams ×1536 cells), peak GTT **19,824.4 MiB**,
headroom **3,063.7 MiB**; all four slots completed.

Earlier q8_0/q8_0 `gemma-np2-262k-full` at total ctx524288 peaked 21,763.6 MiB;
iq4_nl global cuts the context-scaling cache ~47% (10,880→5,760 B/token).
Model `gemma4.context_length=262144` per slot; 4×128K fits with headroom.

## Unified KV observations

- `resolve_fused_ops` on ROCm: `layer 0 assigned ROCm0 but Flash Attention over
  K/V rows assigned CPU → Flash Attention over K/V rows not supported, set to
  disabled`. Unified KV therefore uses the dense mask fallback over
  `[0, used_max_p1)`.
- SWA cache `size_swa = n_swa * (unified ? n_seq_max : 1) + n_ubatch` pads
  from 2560 to 4608 cells for Muse np2+kvu; a single active slot fills the
  slack before ring wrap.
- With one slot active, unified allocator packs from cell 0 (no fragmentation);
  both-slot traffic/clearing creates holes and dense-mask scan cost.
- `KV_UNIFIED` wrapper bug fixed to pass boolean `-kvu` (not `-kvu 1`).

Raw runs under `$BENCH_ROOT/results/runs/`:
`muse-smoke-hip-iq4nl-f16swa-perf`, `muse-ctx384k-iq4nl-f16swa-img4k`,
`muse-smoke-hip-iq4nl-f16swa-np2-kvu`,
`muse-smoke-hip-iq4nl-f16swa-np2-kvu-img4k`,
`gemma-smoke-hip-iq4nl-f16swa-np4-512k`, `gemma-np2-262k-full`.
