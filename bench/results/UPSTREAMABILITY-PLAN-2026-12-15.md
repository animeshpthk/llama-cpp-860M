# Upstreamability plan — series of 2026-12-15 (8-patch snapshot on `330962f16d`; see A1b update at end)

**This is a plan, not PR or issue drafts** (AGENTS rule 7 — no drafts are
committed here). No PRs were opened, no comments posted, no pushes, no code or
patch edits. Prior art was checked 2026-12-15 against public GitHub PR/issue
pages and searches; local state is the clean `fork-dual` at `bb24a6211` on
upstream `330962f16d` (`HANDOFF.md`), with upstream master reported at
`4897f07624` (3 commits later, none in ggml-cuda). The merged Vulkan
dequant+transpose patch (`51071835c`, PR #34371) and dense tile-quant
(`fe1563f36`, PR #31234) are already in the base; the header split
(`6b6061a68`, PR #34513) is also in the base.

## Overview

| # | patch | author / credit | upstreamability verdict | prerequisites | next action |
|---:|---|---|---|---|---|
| 1 | `sparse-prefill` | **f0ld**, gist on issue #33836 (we carry the rebase + gfx1152 validation + one test case) | **WAIT — do not open a PR** | f0ld must choose the direction with maintainers (#33267 already merged, gate line rebased); drop/fix extra env vars only after author decision | Support f0ld with gfx1152 measurements if asked; never open over the gist |
| 2 | `hip-iter6-dsv4-hc-post` | **ours** | **PREPARE — push after isolated re-measure** | Correct stale STACK claim: `dsv4-hc.cu` is in upstream master (used by qwen4exp/DeepSeek V4 op); isolate from iter7 and re-gate at current base on CUDA/HIP | Branch `pr/dsv4-hc-post`; single-patch A/B, KLD/PPL, test-backend-ops on gfx1152 + CUDA build |
| 3 | `hip-iter7-gdn-nofuse` | **ours**, fix on top of merged am17an #33868 (+ #34076) | **PREPARE — second AMD part needed** | Depends on merged #33868; reproduce on gfx1100/gfx1201, isolate from iter6; interaction with patch 5 chunk path | Branch `pr/gdn-nofuse`; reproduce on second AMD part; check whether narrowing/fixing fusion is preferred |
| 4 | `hip-sparse-tile-rdna` | **Carl Philipp Klemm (IMbackK)**, open PR #32741, 9 commits | **WAIT — author's open PR** | Based on #30370 (merged Nov 29); author PR has requested changes/NACK on mask kernel; #34513 conflict already resolved in our carry | Report gfx1152 validation to author only on request/approval; do not modify or open a competing PR |
| 5 | `hip-gdn-chunk-rdna35` | **halo-box/strix-llama.cpp port**, adapted by us | **PREPARE — credit + reconcile gates** | Credit/notify strix authors (MIT); reconcile with upstream's existing chunked GDN gate (>=2048, skips `n_head == 4`); check open #34615 (Volta) / #34133; KLD shape `--chunks 1 --ub 512` | Branch `pr/gdn-chunk-rdna35`; contact/credit strix; upstream selector design; current-base KLD/PPL/tests |
| 6 | `hip-fa-decode-tile-rdna35` | **ours**, 12 lines on #32741's heuristic | **WAIT / PREPARE — ask #32741 author; re-measure vs #31234** | Depends on #32741 merging; changes another author's heuristic; merged #31234 already changed RDNA3/3.5 quantized dense tile selection, so old Dec-13 numbers are stale; patch adds no test case | Re-measure on current base with #31234; add test case; ask #32741 author to fold or agree to follow-up |
| 7 | `hip-mmvq-fq-rdna35` | **halo-box/strix-llama.cpp port** (`mul_mat_vec_q_fq`), two corrections by us | **PUSH FIRST (prepare now)** | Credit/notify strix; new files, no #32741 dependency; drop/compile-time the stage env gate (ship stage 2); current-base re-gate with decode-shaped gate-on KLD/PPL; gfx1151 validation desirable | Branch `pr/mmvq-fq-rdna35`; clean gate, attribution, full re-gate, tests, numbers |
| 8 | `hip-fa-sparse-quant-kv` (A1) | **ours**, sparse complement of merged #31234 and #33682 | **PREPARE — push right after #32741** | #31234 already in base; #32741 must land for sparse tile on RDNA2/3/4 and our RDNA3.5 GQA-8 decode needs patch 6 (or GQA >= 12); `61-virtual` compile check for float sibling; gate dropped or compile-time; check overlap with open #30792 and #34513 resolved | Branch `pr/fa-sparse-quant-kv`; compile check, strip gate, decode-shaped KLD/PPL, open after #32741 |

**No series patch is fully dead or redundant today.** Partially superseded:
patch 8 is now sparse-only (dense half merged as #31234), patch 6's shallow
depth benefit is partly overlapped by #31234 and must be re-measured, patch 3
now targets the merged #33868 fusion rather than a new feature, and patch 2's
STACK description ("op family is not upstream") is wrong — `dsv4-hc.cu` exists
on upstream master. Patch 1 and patch 4 are still unmerged. Nothing should be
dropped from `patches/series` yet.

## Per-patch notes

### 1. `sparse-prefill` — f0ld's gist on issue #33836 (Vulkan)

- **Ownership/credit:** **f0ld**, gist
  `gist.github.com/f0ld/58f26e85f63f32e26327a22406d0b47e` on f0ld's issue #33836.
  The local commit's `From: animeshpthk` is the rebase/carry, not authorship.
  Our contribution is the gfx1152 validation posted to the issue and the
  prompt-shaped `test-backend-ops` case (`N=512, kv=8192, n_kv_max=512`).
- **Upstream state:** issue #33836 still open, no PR. f0ld asked the direction
  (small Vulkan-only PR vs Vulkan `TOP_K_ROWS`); #33172 (Vulkan kv rows) and
  #33267 (Vulkan FA split_k/GQA rewrite of the same gate line) are merged.
  No competing open PR found. Other testers on the issue: Radeon 890M, 780M
  (gfx1103), RX 7900 XTX (gfx1100), Arc Pro B70 (Intel), plus our gfx1152;
  numbers are positive at depth everywhere (e.g. +34% at 64K on 780M,
  +30–46% on 7900 XTX from 33K/66K/118K, +13.7% at 64K on our gfx1152
  q8_0). One discrete tester reports a real 0.008 KLD vs dense on long prompts
  (their dense-vs-dense is 0), whereas 780M and our control are at noise floor;
  the numerical claim needs to be stated as "within batch-size/QSA noise" not
  "bit-exact" for all GPUs.
- **Scope/value:** Vulkan-generic host-side selection (GQA layout for `N > 8`
  with a sparse mask hint, f16 effective K/V; q8_0/q4_0 prompt batches take it
  through the existing f16 conversion). No shader change; 18 lines + test.
  Affects all Vulkan devices, not just AMD. Maintenance tiny.
- **What a submission needs:** f0ld as author and PR opener. Strip the two
  test-only env vars (`GGML_VK_FA_SPARSE_PREFILL_RATIO` and the extra
  `GGML_VK_FA_SPARSE_PREFILL_DISABLE`) or keep only the existing switch —
  note the existing `getenv() != nullptr` means `DISABLE=0` also disables, a
  review comment already raised on the issue. The prompt-shaped test is
  already in the patch. KLD shape that exercises the path is a forced-sparse
  full-vocab run (`GGML_VK_FA_SPARSE_PREFILL_RATIO=1 --ctx 4096 --chunks 1`
  on both arms, labeled a forced numerics gate); standard `-c 512 --chunks 4`
  never fires the gate.
- **Action:** **WAIT on f0ld.** Do not open a PR over the gist; report our
  numbers only with approval.

### 2. `hip-iter6-dsv4-hc-post` — ours (HIP; existing upstream op)

- **Ownership/credit:** **ours**. Correction to `STACK.md`: `dsv4-hc.cu` is
  present on upstream master today and `dsv4_hc_post` is used by qwen4exp /
  DeepSeek-V4-style hyper-connection graphs, so this is a normal kernel
  optimization for an existing upstream op, not an un-upstream op family.
- **Mechanism/value:** new `dsv4_hc_post_fused` kernel, one thread per
  `(i0, token)` loading `x` once and writing all `hc` outputs; old kernel kept
  for small grids (`fuse = blocks >= 4*nsm && n_tokens <= 65535`). Same
  arithmetic/order per output (no new rounding), 74 lines + four eval cases
  (including bf16 and the comb loop). Generic CUDA/HIP, not arch-gated.
  Existing evidence is +2.13% @16K **jointly with iter7** at an old base; the
  op was 1.84–2.37x in the iter6/7 measurements (`TUNING-VERDICT-iter9`).
- **What a submission needs:** isolate patch 2 alone on current base
  (`330962f16d`) — same-binary A/B at `pp2048` 16K/64K and decode guard, plus
  KLD/PPL at `-c 512 --chunks 4` (op runs every token, so this shape covers
  it) and `test-backend-ops` on both AMD and a CUDA build/NVIDIA CI; current
  patch has four new cases. Check the `4*nsm` threshold on low-CU and high-CU
  parts. No conflicts in `dsv4-hc.cu` at this base. No env gate (off path is
  the old kernel for small grids); upstreamable as always-on if the heuristic
  is justified.
- **Action:** **PREPARE.** One of the easiest PRs once the joint-with-iter7
  attribution is resolved; branch `pr/dsv4-hc-post`.

### 3. `hip-iter7-gdn-nofuse` — ours, on merged am17an #33868

- **Ownership/credit:** **ours**. The code it changes is the GDN prologue
  fusion merged as am17an's PR #33868 (2026-12-08) and extended by #34076;
  yes, it relies on another author's merged base, not an open PR. A submission
  should reference #33868/#34076 and ideally be reviewed by their author.
- **Mechanism/value:** under `#ifdef GGML_USE_HIP`, skip
  `ggml_cuda_try_fuse_gdn_prologue` for `src[6] == nullptr && n_tokens > 1`
  (multi-token non-replay); the fused kernel recomputes scale/q/k/gate per
  warp/token and the unfused ops are faster on HIP. 7 lines + one eval case;
  bit-exact (fusion removal, no math change); no env gate. Measured +2.13% @16K,
  +1.72% @8K, +0.24% decode at old base, jointly with iter6 (group 1.29x).
- **What a submission needs:** isolate from iter6 at current base; note that
  our tree also carries patch 5's RDNA3.5 GDN chunk path (>=256 tokens), so
  state the range (`n_tokens` 2..255 / verify/spec-decode) where this still
  applies and confirm the fusion still fires with the chunk path hook;
  reproduce on a second AMD part (gfx1100 or gfx1201) — #33868 tested
  gfx1102 correctness only, not performance. Consider whether upstream wants
  a narrower condition or a fixed fused conv (LDS-staged `x`) instead of a
  blanket HIP disable. Tests: the added `test_gdn_prologue(16, 1, 512, 1, ...)`
  calls the op path, not graph fusion, so add/keep a graph-level or at least
  document the coverage gap. KLD/PPL is bit-exact; use `-c 512 --chunks 4`
  plus current-base `test-backend-ops`.
- **Action:** **PREPARE after second-part reproduction**; branch
  `pr/gdn-nofuse`. Lower priority than _fq/GDN-chunk/A1.

### 4. `hip-sparse-tile-rdna` — Carl Philipp Klemm (IMbackK), PR #32741

- **Ownership/credit:** **Carl Philipp Klemm (IMbackK)**, 9 commits, open PR
  #32741; our local carry is faithful (same 27 hunks, +335/−224, four
  combine-results hunks re-applied at the #34513 new home). Its prerequisite
  #30370 (GCN HIP sparse fattn, thelittlefireman, merged Nov 29 `bb5aacd`) is
  already in the base; **do not modify the author's code or open a competing
  PR**.
- **Upstream state:** still open; latest commits Dec 12 (`f0265dd`, `6ab15bc`).
  Review is blocked: JohannesGaessler NACKed the mask→sparse-indices rewrite and
  asked for am17an (original mask-kernel author) to review; thelittlefireman
  requested changes; ggerganov review pending. There are peer test datapoints
  on the PR: gfx1151 FLASH_ATTN_EXT passes and sparse perf is faster except
  near-noise q4_0 at 4K/16K; Pascal data from another commenter is unsolicited.
- **Our validation:** gfx1152 `64K pp512` 152 → 245 t/s (+61%); 4K KLD max
  4e-6, 8K PPL equal to dense, d0 unchanged; `FLASH_ATTN_EXT` tests pass on
  our base; 128K prefill curve is this patch plus sparse prefill. This is the
  largest prefill lever in the series and also gates patches 6 and 8 on RDNA.
- **What a submission needs:** nothing from us to open; if the author asks,
  provide gfx1152/gfx1151 numbers, exactness data and the #34513 rebase note
  on the PR with approval. Do not post now.
- **Action:** **WAIT on author/maintainer.** Keep carrying patch 4.

### 5. `hip-gdn-chunk-rdna35` — port of halo-box/strix-llama.cpp

- **Ownership/credit:** **halo-box/strix-llama.cpp** (`gfx1152-retune`
  branch, MIT), adapted to our tree; not our design. Credit the strix authors
  explicitly and check/contact the strix maintainers (their README asks
  non-Strix-Halo-specific changes to go through halo-box/llama.cpp/upstream);
  do this with owner approval, no comment now. We changed minBlocks from
  strix's 6 to 4 (gfx1152 codegen measurement).
- **Upstream state:** upstream already has a chunked GDN MMA path in
  `gated-delta-net-mma.cu` (per STACK gated >= 2048 tokens and skips
  `n_head == 4`). No open PR found for the RDNA3.5 WY/WMMA port. Related open
  PR #34615 (cameron, Volta HMMA.884 chunked GDN, CUDA-only, 1.65x prefill) and
  #34133 (use GDN MMA path for per-device heads of `-sm tensor`) are same area
  but not this kernel. A submission must reconcile with the existing chunk
  path rather than add a third overlapping selector.
- **Mechanism/value:** new `gated-delta-net-chunk.cu/.cuh` (664+31 lines),
  6-line hook in `gated_delta_net.cu`, test NMSE threshold change
  (`head_size==128 && n_seq_tokens>=256 && !kda` → 1e-6). Gate:
  `GGML_USE_HIP` + `RDNA3_5` + S_v 128 + non-KDA + `n_tokens >= 256` +
  `n_seqs >= 1` + `K == 1`/no replay + `H%Hk == 0 && H/Hk <= 4` + 16 B
  alignment; `GGML_GDN_CHUNK=0` disables. Note the source comment says
  "gfx1152" but the raw check is the RDNA3.5 family; fix the comment in the PR.
  Op 3925 → 1176 µs (3.3x); pp2048 +4.8% @16K, +4.0% @64K; KLD mean −9e-6,
  max 1e-6, top-p 100% (measured against sequential recurrence).
- **Numerics/test shape:** not bit-exact (fp16 WMMA operands, NMSE ~2e-7).
  The standard `-c 512 --chunks 4` KLD packs 4×128 tokens and **never
  exercises the chunk path**; use `-c 512 --chunks 1 --ub 512` (or equivalent
  >=256-token sequence) on both arms, plus `test-backend-ops` GATED_DELTA_NET.
  The patch only relaxes `max_nmse_err`; verify the existing grid actually
  contains a `head_size 128, n_seq_tokens >= 256, !kda` case and add one if
  not, with a CPU reference. Gate removal/always-on on RDNA3.5 (or compile
  time) for upstream; keep an off switch only if maintainers want parity with
  other GDN paths.
- **Action:** **PREPARE.** Branch `pr/gdn-chunk-rdna35`; attribution/contact,
  selector reconciliation, chunk-shape KLD at current base, gfx1151/gfx1150
  check if possible.

### 6. `hip-fa-decode-tile-rdna35` — ours, extends #32741's heuristic

- **Ownership/credit:** **ours**, 12 lines in `fattn.cu` on top of #32741's
  `gqa_ratio >= 12` quantized-decode heuristic; changes another author's
  heuristic, so **ask the #32741 author before proposing** and never edit
  their PR. Env `GGML_CUDA_FA_TILE_DECODE` overrides the RDNA3.5 threshold
  (12 reproduces old choice); other parts keep 12.
- **Important stale-evidence warning:** the original measurement (tg128 8K
  18.3→20.3, 16K 15.8→20.2, 64K 8.5→18.2; 12K PPL 4.7780→4.7672) was taken
  on Dec 13 before #31234 merged (Dec 14). #31234 now selects the native
  q8_0/q4_0 dense tile ahead of vec/WMMA on RDNA3/3.5 for tuned GQA shapes
  (author untested on RDNA3.5); the refresh shows upstream HIP 8K/16K
  20.72/19.78 t/s, so patch 6's shallow-depth delta is probably smaller and
  must be re-measured at `330962f16d` with patch 4 only as control. The depth
  curve may still be a win (sparse tile vs dense O(n_kv) tile); measure.
- **What a submission needs:** re-measure current base with and without the
  patch (control `GGML_CUDA_FA_TILE_DECODE=12`), prefill guard, decode-shaped
  PPL (`run.py ppl --ub 1 --ctx 12288`; standard `-c 512 --chunks 4` KLD is
  blind to this decode-only gate). The patch adds **no test case**: add a
  `FLASH_ATTN_EXT` eval/perf case at head 256, GQA 8, q8_0/q8_0, nb 1,
  kv >= 8192 (the patch's existing A1 test cases cover related shapes, not this
  selector gate). Numerics are not bit-exact (PPL 4.7780→4.7672; tile is the
  more accurate arm) — state that. Gate should be removed/compile-time on
  RDNA3.5; if #32741 refuses GQA-8, propose as a separate follow-up PR after
  #32741 lands. Ideally check gfx1151/gfx1150 (RDNA3.5) for the threshold.
- **Action:** **WAIT / PREPARE.** Re-measure on #31234 base; ask #32741 author
  whether to fold the RDNA3.5 GQA-8 threshold into their PR or take it as a
  follow-up; do not push now.

### 7. `hip-mmvq-fq-rdna35` — port of halo-box/strix-llama.cpp

- **Ownership/credit:** **halo-box/strix-llama.cpp port** (`mul_mat_vec_q_fq`),
  adapted and corrected by us (integer block sum matching `quantize_q8_1`; HIP
  DPP reduction order for the K-quant wide kernel). Credit/notify the strix
  authors with approval. No open upstream PR or issue for this mechanism was
  found (searches for MMVQ/quantized activation/matvec/RDNA); #34122
  (producer-side q8_1) is a different mechanism, a no-op on Qwen4, tracked
  upstream; #34495/#28613 are MMVQ warp/threshold tuning.
- **Scope/value:** new `mmvq-fq.cu/.cuh` (+891/+26), 7-line hook in
  `mmvq.cu`, 8 test cases; new files avoid conflicts. Device-gated to
  `GGML_CUDA_CC_IS_RDNA3_5`, one output column (decode), declines on
  multi-column/prefill and on non-RDNA3.5, wave32/DDP order. It compiles in
  CUDA builds too (no HIP-only `#ifdef` in the new files), so a CUDA/NVIDIA
  build check is needed even though the device gate never selects it there.
  Decode +9.9/10.6/8.0% at 8K/16K/64K (three order-reversed rounds, same
  binary), bit-exact (`ppl --ub 1 --ctx 12288` 6.3359 both arms, identical
  per-chunk values), prefill unchanged; `quantize_q8_1` launches 57946→20595,
  kernels/token 2204→1912. Ship stage 2; stage 1 gave no gain, stage 3 no gain.
- **What a submission needs:** clean the gate: upstream should not ship the
  `0/1/2/3` env matrix — make the shipped stage 2 device-gated behavior
  compile-time/always-on for RDNA3.5 (keeping the existing two-launch path for
  other GPUs/types/shapes), or at most a single compile-time option. Current
  tests already cover all served types plus `MUL_MAT_ID` negative ids; run
  them at the gate-on config. Quality shape that exercises the path: `_fq`
  declines at `ncols_dst != 1`, so standard `-c 512 --chunks 4` (prefill
  columns) is blind; use `-c 512 --chunks 4 --ub 1` or decode-shaped
  `ppl --ub 1 --ctx 12288` gate-on vs gate-off (the refresh's published KLD
  pair runs gates off by default, so it does not exercise `_fq`). Numbers:
  use `BENCHMARKS.md` shipped-gate rows (`cfg1215r5-ship-tg128-*`) and
  `STACK.md`; add a gfx1151/gfx1150 datapoint because `nwarps` is derived from
  `nsm` and strix tuned gfx1151. No #32741 dependency; maintenance is a
  sizable RDNA3.5-only kernel that already exists in strix, but upstream may
  question a third MMVQ path; the bit-exact + launch-count argument is strong.
- **Action:** **PUSH FIRST (prepare now).** Branch `pr/mmvq-fq-rdna35`;
  attribution, gate cleanup, current-base full re-gate/tests/KLD shape, then
  open.

### 8. `hip-fa-sparse-quant-kv` (A1) — ours, sparse complement of #31234/#33682

- **Ownership/credit:** **ours**. Dense `q4_0/q8_0` tile loader is now upstream
  #31234 (clarkbox, merged Dec 14, "Sparse attention stays FP16 only") and
  sparse q8_0 for the MMA kernel is upstream #33682 (milescoviello /
  ServeurpersoCom, merged Dec 7, rows-conversion path). Our patch is the
  sparse-tile variant: the sparse loader reads `block_q8_0` rows where the
  index list points, dequantizing into the tile; 5 files, +169/−18, 5 test
  cases. Builds on #31234's loader; coordinate/review with the #31234 author
  and the #32741 author (touches their sparse/ncols logic only via hooks).
  Open #30792 (old native q8_0 KV tile PR) edits overlapping lines; check its
  status/rebase before submission. No open PR found for sparse quant tile.
- **Prerequisites/dependencies:** `GGML_USE_HIP` only; requires sparse tile
  support on HIP, which on upstream master is #30370's GCN path — **on RDNA3.5
  it requires #32741** (patch 4), and on Qwen4's GQA 8 decode the sparse tile
  is only selected with patch 6; on a GQA >= 12 model A1 could be exercised
  with #32741 alone. A submission after #32741 (and ideally patch 6) lands is
  the clean path; do not modify #32741.
- **Numerics/scope:** q8_0/q8_0 only, `Q->ne[1] <= 2` (decode), block-aligned
  head sizes, no indexed bias, mirrors sparse launch ncols2/may_use/shall_use,
  `get_alloc_size` OR for need_f16. Half2 path reproduces the FP16 row
  converter (same `__hmul2` operands/rounding) → bit-exact; the float sibling
  (`!FAST_FP16_AVAILABLE`) multiplies in f32 and **rounds differently**, so it
  needs the compile-only `61-virtual` check (Pascal/CUDA `sm_61` virtual arch
  or equivalent float-tile build) before submission and a stated numerics
  caveat (or restrict the float sibling). Gain +1.1–2.5% decode (3 order-reversed
  rounds, two pairings), null KLD at standard `-c 512 --chunks 4` because the
  gate does not fire there
  (mean −0.000009, max 1e-6, top-p 100% is a null test, not a decode-path
  gate); decode-shaped `ppl --ub 1 --ctx 12288` is bit-identical (4.7672 both
  arms) and the 5 `FLASH_ATTN_EXT` eval cases include the sparse q8_0 path,
  partial list tail, row-list rejection and dense twin. A full-vocab KLD at
  12K does not fit this host's logits cap; the streaming perplexity tool patch
  (CHECKLIST §7) is the prerequisite for a true decode-path full-vocab KLD.
- **What a submission needs:** drop `GGML_CUDA_FA_SPARSE_QUANT_KV` env gate or
  make it compile-time (predicate is already exact; default-off was a fork
  safety rule, not an upstream need); `61-virtual` compile check for the float
  sibling; verify `test-backend-ops FLASH_ATTN_EXT` at both old/new
  configurations on current base; include the decode-shaped PPL equality and
  the 5 cases; state bit-exactness is half2-only; check #34513 header split
  (already rebased here) and #30792 overlap.
- **Action:** **PREPARE.** Branch `pr/fa-sparse-quant-kv`; open right after
  #32741 merges (or coordinate a follow-up gated on it).

## Ranked push sequence (our work, with dependencies)

1. **`hip-mmvq-fq-rdna35` (_fq)** — prepare now and submit first. Largest
   self-contained decode win (+8–10% at depth, bit-exact, tests included),
   new files, no dependency on #32741. Needs only attribution/credit to strix,
   env-gate cleanup to compile-time/always-on stage 2 on RDNA3.5, and a
   current-base re-gate including a gate-on decode-shaped KLD/PPL. Branch
   `pr/mmvq-fq-rdna35`.
2. **`hip-fa-sparse-quant-kv` (A1)** — prepare now, open **after #32741 lands**
   (it completes #31234's "sparse stays FP16 only" gap and #33682's MMA-only
   sparse quant). Small (+169/−18), bit-exact on half2, tests already present.
   Needs `61-virtual` float-sibling compile check, gate removal/compile-time,
   decode-shaped PPL/KLD, and a check against open #30792; if #32741 stalls,
   this is blocked for our hardware (do not open a competing sparse-tile PR).
   Branch `pr/fa-sparse-quant-kv`.
3. **`hip-gdn-chunk-rdna35`** — prepare after/during #1: +4.8%/+4.0% pp2048 at
   16K/64K and 3.3x op, new files, no #32741 dependency, but it is a strix
   port needing explicit attribution and a reconciliation with upstream's
   existing chunked GDN gating (>=2048, `n_head == 4` exclusion), plus KLD at
   `-c 512 --chunks 1 --ub 512` (standard chunks-4 never exercises it).
   Branch `pr/gdn-chunk-rdna35`.

Then, once the above are in flight/prepared:

4. **`hip-iter6-dsv4-hc-post`** — small, generic optimization for an existing
   upstream op; isolate from iter7, re-measure and submit. Branch
   `pr/dsv4-hc-post`.
5. **`hip-iter7-gdn-nofuse`** — fix for merged #33868 on HIP; needs second AMD
   part and interaction check with the GDN chunk path. Branch
   `pr/gdn-nofuse`.
6. **`hip-fa-decode-tile-rdna35`** — re-measure after #31234; ask #32741 author
   before proposing; best folded into #32741 or submitted as a follow-up only
   after #32741 merges. Do not push independently now.

Parallel/blocking external actions (not ours to open):
- **#32741** (`hip-sparse-tile-rdna`): author's open PR, blocked in review;
  report gfx1152 validation only on request. Its merge unblocks our patches 6
  and 8 and simplifies the stack.
- **issue #33836** (`sparse-prefill`): f0ld's gist/issue; support with numbers
  and the prompt-shaped test; never open over the gist.
- **#33868/#34076** (GDN prologue fusion, merged): reference for patch 3.
- **#31234, #33682** (merged): base for patch 8; **#34513** (merged): header
  split already reconciled in patches 4/7/8.

## Do NOT push now (and why)

- **`sparse-prefill`** — **f0ld's gist/issue #33836**; `AGENTS.md`/`STACK.md`
  forbid opening over it; f0ld is asking maintainers whether Vulkan should get
  a small gate PR or `TOP_K_ROWS`. Local commit `From:` is a rebase artifact,
  not authorship. Wait for direction; contribute validation only with
  approval.
- **`hip-sparse-tile-rdna`** — **Carl Philipp Klemm's open PR #32741**; do not
  modify or open a competing PR. It has a maintainer NACK/requested changes on
  the mask kernel and depends on review of the mask-kernel author. Offer our
  gfx1152 validation only if asked/approved.
- **`hip-fa-decode-tile-rdna35`** — changes **#32741's heuristic**; ask the
  author first; depends on #32741 merging; its old measurement predates the
  merged #31234 dense tile selection; patch adds no test case and has a
  decode-only numerics difference. Not ready to open.
- **`hip-iter7-gdn-nofuse`** — needs reproduction on a second AMD part
  (gfx1100/gfx1201) and isolation from iter6; it disables a merged upstream
  fusion, so a blanket HIP disable without a second-part number is likely to
  be rejected or asked for a narrower fix.
- **`hip-iter6-dsv4-hc-post`** — do not push yet: current evidence is only
  +2.13% @16K jointly with iter7 at an old base; isolate and re-measure
  first. (Its upstreamability is good once isolated — the op is in upstream
  master.)
- **`hip-gdn-chunk-rdna35`** — do not push before crediting/contacting the
  strix authors, reconciling with upstream's existing chunked GDN selector,
  and re-running the chunk-path KLD shape (`--chunks 1 --ub 512`); it is a
  large new kernel, not a drop-in PR without those.
- **`hip-mmvq-fq-rdna35`** — push first, but not before attribution to strix,
  gate cleanup, and a current-base full re-gate; do not submit the 0/1/2/3
  env-stage matrix as-is.
- **`hip-fa-sparse-quant-kv`** — do not open before the `61-virtual` float
  sibling compile check and the env-gate cleanup; on RDNA3.5 it also waits on
  #32741 (and patch 6) for the sparse tile selection to be present. Do not
  open a competing sparse-tile PR over #32741.
- **No PR/issue drafts have been committed** (AGENTS rule 7); no GitHub
  comments or pushes were made by this assessment.

## 2026-12-15 update — A1b (`get-rows-raw-idx-k`) added

After this plan was written, iter16 A1b (`get-rows-raw-idx-k`: generic
`GGML_OP_GET_ROWS_RAW` + QSA pooled K gather) was accepted locally and added as
`patches/series` entry 9 (STACK entry 9). It is not in the table above (which is
the 8-patch snapshot). Upstreamability: new generic core op; no upstream PR yet
(prior-art search found no same-type gather op); it needs a cross-backend story
(Vulkan/Metal/SYCL implementation or fallback) before proposing. Evidence:
`bench/results/TUNING-EVIDENCE-iter16.md`; gate shipped via `bench/suite.json`
(`LLAMA_IDX_K_RAW=1`).
