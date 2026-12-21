# TUNING-EVIDENCE — iter36

Raw evidence for `dflash2-fullblock-verify-truncation`. Tester is the only GPU
owner; all GPU rows use `bench/run.py` under `gpu-first` / `performance` with
no build or CPU-heavy job concurrent. Baseline binary unchanged
(`build-igpu/bin/llama-server` sha256
`3e67cae615cb7b991331d6967e2ebeb102845087ef7eacfa517b98651758f145`),
base `d830ee1d3`/build13526. This file records Stage 0 baseline proxy evidence
and the Tier-0 static proof/controlled-equivalence exception before Stage 1
GPU work.

## Stage 0a — baseline full-block p_min proxy, d16K (no source change)

Command shape per `TUNING-PLAN-iter36.md` Stage 0a: baseline `llama-server`,
Muse Glimmer 1.5 30B Q4_K_XL + Q4 mmproj + DFlash2 Q4_K_M, `--spec-type
draft-dflash2 --spec-draft-n-max 15 --np 1 --ctx 393216 --kv q8_0 --chat
--ignore-eos --tg 64 --reps 1 --depth-prompt 16384 --prompt-source
bench/results/corpus-large.txt --lv 4 --spec-profile --gtt-trace --dev ROCm0
--env GGML_CUDA_MMVQ_FQ=2 --env LLAMA_IDX_K_RAW=1 --env
LLAMA_ARG_SPEC_DRAFT_P_MIN=<P>`; tags `iter36-s0-pmin{0,025,050,075}-d16k`;
wall 183.65/181.19/187.30/178.79 s; all exit 0; prompt_n 16389 all.

| tag | p_min | prompt_ms | predicted_ms | pps | draft_n | accepted | drafted/round | mean len | acc_rate_per_pos |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| iter36-s0-pmin0-d16k | 0 | 174240.008 | 9336.457 | 6.74774 | 306 | 40 | 13.909 | 2.82 | .818,.455,.318,.136,.091 |
| iter36-s0-pmin025-d16k | .25 | 172510.237 | 8622.933 | 7.30610 | 195 | 41 | 9.286 | 2.95 | .810,.476,.381,.190,.095 |
| iter36-s0-pmin050-d16k | .50 | 178675.629 | 8553.811 | 7.36514 | 76 | 39 | 3.619 | 2.86 | .905,.476,.333,.095,.048 |
| iter36-s0-pmin075-d16k | .75 | 170764.916 | 7962.181 | 7.91240 | 52 | 39 | 2.600 | 2.95 | .950,.500,.350,.100,.050 |

All four greedy digests identical `2e2f13fc45c4be4bee74d4842962da4c664086f3dd112c88bfb4c65f03cb722f`.
Graph reallocs 0/0 all; GTT peaks 22871.3/22304.3/22884.4/22092.9 MiB (single
transient samples; no OOM). Logs under `$BENCH_ROOT/results/runs/iter36-s0-*`.

## Stage 0b — baseline p_min d64K decisive pair

Same config with `--depth-prompt 65504 --prompt-source
bench/results/corpus-large.txt`; tags `iter36-s0-pmin0-d64k` and
`iter36-s0-pmin075-d64k`; prompt_n 65503 both; wall 794.36/815.50 s; both
exit 0; checkpoint logs `/tmp/opencode/iter36/s0b.log`.

| tag | p_min | prompt_ms | predicted_ms | pps | draft_n | accepted | drafted/round | mean len | acc_rate_per_pos | digest |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| iter36-s0-pmin0-d64k | 0 | 783345.724 | 10866.101 | 5.79785 | 306 | 40 | 13.909 | 2.82 | .818,.455,.364,.182,0... | `2e2f13fc...` |
| iter36-s0-pmin075-d64k | .75 | 805830.093 | 9508.609 | 6.62557 | 40 | 35 | 1.905 | 2.67 | .952,.476,.190,.048,0... | `2e2f13fc...` |

Decode **+14.3 %** (predicted_ms −12.5 %); digest identical; no OOM; graph
reallocs 0/0 (reused 16 vs 7); GTT peaks 22867.8 vs 22782.3 MiB (single-sample
transients; headroom 20.4 vs 105.9 MiB). Prompt phase was 2.6 % slower in this
single unpaired order (likely run/thermal drift; Stage 2 paired prompt guard
will check). Proxy confidence cutoff lost 5 accepted tokens (mean len 2.82 →
2.67) while cutting mean drafted/round 13.909 → 1.905; this is a probe for the
full-block/truncated-prefix lever, not the adaptive policy and not acceptance
evidence.

## Tier-0 static proof and controlled-equivalence exception (before Stage 1 GPU)

Candidate worktree `/var/home/fine/llama-swap/bench/direct/src/llama-iter36`,
branch `iter36-dflash2-fullblock-verify` at `d830ee1d3`; host/common diff only
(`common/common.h`, `common/arg.cpp`, `common/speculative.cpp`), diff
`/tmp/opencode/iter36.diff` sha256
`d01cf56aec3680cedbefb99345906084ecad5cc02747241d05fc7bdda33d4de3`
(3 files, +210/−11); no model/kernel/server/CMake/harness/GGUF change. Build
canonical dual Vulkan+HIP in `steambox` rc0 (`/tmp/opencode/iter36-build.log`,
`DUAL_OK`). Candidate `llama-server` sha256
`e427d4ea2beb3211c2012da19596025a407dd32d9b329778bc357df0b43370aa`.
Static proof `/tmp/opencode/iter36-objcmp.txt` sha256
`15988839da4e16f7566b237306d73e85fb2d76a5d77426e259e866dc86e6bf33`:
object set 174/174, device objects 164/164 metadata/symbols equal, device
`.text` 164/164 equal (82 raw + 82 exact `-fmacro-prefix-map` recompiles,
fails=0 in `/tmp/opencode/iter36-remap/`; 0 controlled CUID-layout exceptions),
outer `.text` 174/174 equal, no missing/extra, `device_text_fail=0
symbols_fail=0`.

**Tier-0 controlled-equivalence exception:** literal candidate
`libggml-hip.so.1.3.0` SHA differs from baseline
`1db9ef3d3268b67b4f12b67a5b37e246252aabbe11e1d0f3503d282f983a5aeb` (candidate
`dc542233bb21bf560cd5e262a5b95ad2eca747a6004970d713504e18f9a2c3b3`, size
134,907,656 vs 134,907,416 B). Cause is embedded absolute source path/CUID
metadata (candidate worktree path differs; `/tmp/opencode/iter36-libggml-hip.txt`);
the 174/174 object proof establishes unchanged device code/metadata/symbols/
`.text`. Accepted as controlled Tier-0 equivalence for Stage 1; no source
change.

## Tier 0 + Stage 2a-c candidate screens (raw, before Stage 2d)

Tier 0 (candidate PPL `86975d9c...`): Gemma KLD baseline-vs-off, baseline-vs-on,
same-binary off-vs-on all mean **-0.000000**, max/99.9% **0.000038**, top-p
**100%**, PPL **2409.272613**; E4B PPL off/on both **45.9449 ± 3.84970**.
Tags `iter36-t0-{gemma-kld-*,e4b-ppl-*}`; all rc0.

Stage 2a shallow (`iter36-t2-shallow-{off,on}-{a,b}`): digests identical all
arms (`ddcd4fff...`/`1345decc...`); lv4 identical (326 gen drafts, 162 accept,
mean drafted 12.074, width 15 inactive); summary value off 10.555 → on
10.590 (+0.33%), JSONL pps -0.30% (within 0.5% guard); GTT steady p90 equal
(single sample transient on-a 22814.6 MiB); INFO lines only on on.

Stage 2b d16K full-block fixed widths (`FB=1 ADAPTIVE=0`): off mean 6.745 t/s,
accepted 40, mean len2.82, drafted/round13.909; fb5 7.779 t/s (+15.3%),
accepted **41**, mean len **2.95**, drafted/round **5.000**; fb7 7.710 t/s
(+14.3%), accepted **41**, mean len **2.95**, drafted/round **6.905**; all
digests identical `2e2f13fc...`, reallocs0/0, GTT p90 equal. Full-block
geometry preserves/increases acceptance at shorter verify widths (no iter34
shrink signature).

Stage 2c d16K adaptive full-block (`iter36-t2-d16k-{off,on}-{a,b}`):
off mean pps 6.7613 → on 7.0104 (**+3.68%**, directions +3.43%/+3.94%);
drafted/round **13.909 → 8.522**, accepted **40 both**, mean len2.82→2.74;
digests identical `2e2f13fc...`; graph reuse17/reallocs0 all; GTT p90 equal
22044.5 MiB; INFO lines only on on. **Known tag collision:** Stage 2c off
arms reused Stage 2b `iter36-t2-d16k-off-a/off-b`, overwriting their
gtt-trace/sys-server sidecars (JSONL/log/spec-profile intact; Stage2b decision
evidence in summary/JSONL). **Prompt guard exception (owner-approved
2026-12-21, option 2):** Stage2c `prompt_ms` paired mean was +0.674% vs off
(171330→172484 ms; on-a outlier +1.46%, reverse on-b -0.11%), above the plan's
0.5% bound. Changed code runs only in decode draft/accept, prompt unaffected
by construction; owner chose to waive this as noise and proceed directly to
Stage 2d deep (no Stage 2c rerun).

## Stage 2d — deep d64K paired block, first block

Order `off-a, on-a, on-b, off-b`, tags `iter36-t2-deep-{off,on}-{a,b}`;
candidate `llama-server` sha256 `e427d4ea...`; `--depth-prompt 65504
--prompt-source bench/results/corpus-large.txt --chat --ignore-eos --tg 64
--reps 1 --np 1 --ctx 393216 --kv q8_0 --lv 4 --spec-profile --gtt-trace`,
env `GGML_CUDA_MMVQ_FQ=2 LLAMA_IDX_K_RAW=1 LLAMA_ARG_SPEC_DRAFT_FULL_BLOCK=<0|1>
LLAMA_ARG_SPEC_DRAFT_ADAPTIVE=<0|1>`; all rc0; prompt_n 65503 all; wall
792.1/792.3/789.3/791.8 s. Logs under
`$BENCH_ROOT/results/runs/iter36-t2-deep-*/`.

| tag | prompt_ms | predicted_ms | pps | draft_n | accepted | mean len | drafted/round | digest |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| off-a | 781331.001 | 10666.169 | 5.90653 | 306 | 40 | 2.82 | 13.909 (306/22) | `2e2f13fc...` |
| on-a | 781553.491 | 10602.574 | 5.94195 | 194 | 38 | 2.58 | 8.083 (194/24) | `2e2f13fc...` |
| on-b | 778910.218 | 10214.742 | 6.16756 | 194 | 39 | 2.70 | 8.435 (194/23) | `2e2f13fc...` |
| off-b | 780977.025 | 10665.267 | 5.90703 | 306 | 40 | 2.82 | 13.909 (306/22) | `2e2f13fc...` |

- Decode paired mean **5.90678 → 6.05475 t/s (+2.505 %)**; directions
  **+0.600 %** (off-a→on-a) and **+4.410 %** (off-b→on-b), both positive.
- `prompt_ms` mean 781154.0 → 780231.9 ms = **−0.118 %** (on faster; no guard
  regression).
- lv4 on `acc_rate_per_pos`: on-a `[.750,.417,.333,.083]`, on-b
  `[.783,.435,.348,.130]` vs off `[.818,.455,.364,.182]`; accepted 40→38/39,
  mean len 2.82→2.58/2.70; draft rows 306→194; rounds 22→24/23; `dur_draft_ms`
  off 1673/1683 vs on 1771/1682 (full block compute unchanged); adaptive and
  full-block INFO lines only on on arms; all digests identical.
- Graph reuse off16 / on18,17; reallocs 0/0 all. GTT peaks 22814.6/22814.6/
  22110.4/22814.6 MiB, all under total 22888.2; p90 identical 22044.5 MiB;
  no OOM. Prompts/tags clean? Note tester process ended after completing all
  four raw runs; raw outputs parsed directly.
- Paired directional spread (0.600 % vs 4.410 %) is comparable/larger than the
  2.505 % mean, so the plan's second-block rule triggers: run second
  `off,on,on,off` full-fill block (`iter36-t2-deep2-*`) and require combined
  mean ≥0.5 % with both directions positive.

## Stage 2d — second deep d64K block and combined decision

Second order-reversed block `iter36-t2-deep2-{off,on}-{a,b}` (owner/plan
second-block rule; candidate `llama-server` sha256 `e427d4ea...`; all rc0;
prompt_n 65503; wall 805.23/788.91/806.74/790.85 s; logs under
`$BENCH_ROOT/results/runs/iter36-t2-deep2-*/`; session
`/tmp/opencode/iter36/t2_deep2.log`).

| tag | prompt_ms | predicted_ms | pps | draft_n | accepted | mean len | drafted/round | digest |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| off-a | 794382.186 | 10681.540 | 5.89803 | 306 | 40 | 2.82 | 13.909 | `2e2f13fc...` |
| on-a | 778579.881 | 10183.530 | 6.18646 | 194 | 39 | 2.70 | 8.435 | `2e2f13fc...` |
| on-b | 796325.568 | 10258.573 | 6.14121 | 194 | 39 | 2.70 | 8.435 | `2e2f13fc...` |
| off-b | 780155.607 | 10538.924 | 5.97784 | 306 | 40 | 2.82 | 13.909 | `2e2f13fc...` |

- Block 2 decode: off mean 5.93793 → on 6.16383 t/s **+3.804 %**; directions
  +4.890 % (off-a→on-a) and +2.733 % (off-b→on-b), both positive.
- Block 2 prompt mean 787268.9 → 787452.7 ms +0.023 % (no guard issue).
- Block 2 lv4 on: `gen_tokens=194`, `gen_drafts=23`, drafted/round 8.435,
  accepted 39, mean len 2.70, `acc_rate_per_pos`
  `[0.783,0.435,0.348,0.130]`; off unchanged 306/22=13.909, accepted40, mean
  len2.82, rates `[0.818,0.455,0.364,0.182]`. Adaptive/full-block INFO only
  on on; graph reuse 16 off /17 on; graph reallocs 0/0 all; GTT p90 22044.5
  MiB all, peaks off 22814.6 vs on 22110.4 MiB (no peak > off+100 MiB; single
  samples; no OOM).
- **Combined four-arm (blocks 1+2):** off mean **5.92235** → on **6.10929
  t/s = +3.157 %**; combined pair-direction means **+2.745 %** (a) and
  **+3.572 %** (b), both positive; prompt_ms combined off 784211.5 → on
  783842.3 ms (−0.047 %).
- Second-block rule satisfied: combined mean ≥0.5 % and both directions
  positive; all digests identical `2e2f13fc45c4be4bee74d4842962da4c664086f3dd112c88bfb4c65f03cb722f`.

## Outcome — ACCEPT under Path 2 stackable micro-win

- Path 1 speed bar (+5 % deep) not met; **Path 2 passes**: deep d64K paired
  mean +3.157 % with both directions positive after the pre-registered second
  block; exactness/KLD/PPL at floor; shallow guard within 0.5 %; d16K
  fixed-full-block acceptance preserved/increased (+15 % decode); deep
  prompt guard −0.047 %; shallow/d16K/deep digests identical; graph reallocs
  0/0; GTT p90 identical and no peak growth; strictly fewer returned/verified
  draft rows (306→194, drafted/round 13.909→8.08–8.44 per round, ~34 % fewer
  target verify rows) with full-block draft geometry unchanged and no new
  kernels.
- Owner-approved exception: Stage 2c d16K prompt_ms paired mean +0.674 %
  (above the 0.5 % guard; on-a outlier +1.46 %, on-b reverse −0.11%) waived
  as noise on 2026-12-21 option 2 because the changed code runs only in
  decode draft/accept after prompt; recorded before Stage 2d.
- Accepted as production patch (`dflash2-fullblock-adaptive-verify.patch`,
  default off `LLAMA_ARG_SPEC_DRAFT_FULL_BLOCK` + `LLAMA_ARG_SPEC_DRAFT_ADAPTIVE`,
  `no-pr` manifest entry); baseline `d830ee1d3`/build13526 and accepted pending
  patch7 are unchanged until next rebuild; cumulative stack measured on
  d830ee1d3 (075e6c75d9 + 6 patches, build13526), release rebuild includes
  all 8 patches. Candidate worktree/branch removed after diff extraction;
  raw runs retained.
