# RDNA3.5 ISA/objdump roofline diagnostics — Gemma then Qwen (2026-12-18)

Status: **CPU-side diagnostic pass, no GPU run and no code change.** Fresh
baseline build `build-igpu` from `igpu-build` HEAD `98ab422e0` (upstream
`c000059b` + 7-patch series). Device code was extracted from the build objects'
`.hip_fatbin` and disassembled with `llvm-objdump`; kernel resource figures are
from the `.note` metadata (`vgpr_count`, `vgpr_spill_count`, `sgpr_spill_count`,
`group_segment_fixed_size`, `private_segment_fixed_size`, `max_flat_workgroup_size`).
ISA interpretation uses RDNA3.5 ISA section numbers only (§§3.3.2, 3.3.4, 4.1.1,
5.2, 7.9.1, 9.1, 12.5.2, 16.10); no text was copied.

Caveat: instruction counts below are **static instructions in the compiled
function** (all branches and fully unrolled paths included), not dynamic counts.
They are used for instruction-mix and resource diagnosis together with the
existing measured profiles (`GEMMA4-PREFILL-PROFILE-2026-12-16.md`,
`FA-BACKEND-GAP-2026-12-12.md`, `PP2048-0-16K-PROFILE-2026-12-15.md`,
`GDN-GAP-2026-12-13.md`, `ROOFLINE.md`), not as standalone timing evidence.

## Gemma-4 E4B (first)

| kernel (role) | VGPR / SGPR | LDS | Scratch / spills | Static instr | Instruction mix highlights |
|---|---|---:|---|---:|---|
| `flash_attn_tile<512,512,8,4,Q8_0,Q8_0>` deep full attention | 167 / 41 | 59,392 B | 0 spills, 0 B | 12,999 | 2,048 `v_dot2_f32_f16`, 4,096 `v_pk_fma_f16`, 659 LDS ops, 537 `s_waitcnt`, 228 `s_delay_alu`, 26 `s_barrier`; **0 WMMA** |
| `flash_attn_ext_f16<256,256,16,4>` SWA (20 layers) | 256 / 107 | 0 B | **246 VGPR spills, 10 SGPR spills, 676 B/thread, 451 static scratch ops** | 19,862 | 384 WMMA, 2,084 LDS ops, 1,582 `s_waitcnt`, 1,474 `s_delay_alu`, 1,389 `v_mov_b16_e32` |
| `mul_mat_q<Q4_0,128,...>` shallow prefill | 229 / 40 | dynamic/0 fixed | 0 spills, 0 B | 2,482 | 32 WMMA, 128 `v_fma_mix_f32`, 170 FMA-class, 237 mem, 1,287 other VALU, 288 scalar |

### Gemma findings

1. **D=512 Q8_0 tile is not a WMMA kernel.** The static stream has no WMMA;
   its main arithmetic is `v_dot2_f32_f16` (KQ) plus `v_pk_fma_f16` (VKQ) and
   659 LDS operations. Comparing its ~1.66 TF directly with the 4.3 TF GEMM
   roof mixes two instruction classes: the GEMM roof is WMMA/matrix-core work,
   while this tile runs scalar-vector dot2/packed-half math. A dot2/LDS issue
   roof is the relevant denominator.
2. **Q8_0 dequant is instruction-heavy but not spill/LDS-heavy.** Against the
   same-shape F16 tile (`flash_attn_tile<512,512,8,4,F16,F16>`, 11,118 static
   instructions, VGPR 176, same 59,392 B LDS, 0 spills), Q8_0 adds 1,881 static
   instructions (~+17 %) and changes VGPR 176→167, while the 2,048 `v_dot2` and
   4,096 `v_pk_fma` and 659 LDS ops are essentially unchanged. The extra cost
   is integer/dequant/convert work, not extra LDS traffic or spills.
3. **Stack/register pressure lives in the D=256 WMMA path, not D=512.**
   Gemma's SWA `flash_attn_ext_f16<256,256,16,4>` is at the 256-VGPR cap with
   246 spills and 451 static scratch ops (676 B private segment). This is a
   much stronger static signal than anything in the D=512 tile. It is also
   the exact D256 WMMA shape shared with Qwen (below).
4. **Q4_0 MMQ has no spill problem.** 229 VGPR, 0 scratch, 0 spills; 32 WMMA
   instructions; a large share of static instructions is integer/addressing
   work. That is consistent with the existing `q4-mulmat-ubatch` L2/grid
   hypothesis rather than a register-spill explanation.

## Qwen-4 35B-A3B (second)

| kernel (role) | VGPR / SGPR | LDS | Scratch / spills | Static instr | Instruction mix highlights |
|---|---|---:|---|---:|---|
| `mul_mat_q<IQ4_XS,16,...>` dense/MoE prefill at `-ub 512` | 175 / 42 | dynamic/0 fixed | 0 spills, 0 B | 1,168 | 16 WMMA, 96 `v_perm_b32`, 68 `v_cvt_f32_i32`, 78 `v_add_nc_u32`; no `v_dot2` |
| `flash_attn_tile<256,256,1,8,F16,F16,use_sparse=true>` sparse prefill | 160 / 53 | 21,504 B | 10 VGPR spills, 40 B, 16 scratch ops | 3,566 | 512 `v_dot2_f32_f16`, 512 `v_pk_fma_f16`, 330 LDS ops, 276 `s_waitcnt` |
| `flash_attn_ext_f16<256,256,8,8,F16,F16>` dense WMMA attention | 256 / 107 | 0 B | **273 VGPR spills, 10 SGPR spills, 812 B/thread, 503 static scratch ops** | 19,692 | 384 WMMA, 2,078 LDS ops, 1,580 `s_waitcnt`, 1,409 `s_delay_alu`, 1,398 `v_mov_b16_e32` |
| `lightning_indexer_kernel_tile<8,64,128,4,F32>` | 66 / 38 | 33,152 B | 0 spills | 900 | 130 `v_fma_mix_f32`, 167 FMA-class, 322 scalar; no WMMA |
| `lightning_indexer_kernel_tile<8,64,128,4,Q8_0>` | 66 / 38 | 33,152 B | 0 spills | 1,149 | 130 `v_fma_mix_f32`, 178 FMA-class; extra 249 static instructions vs F32 |
| `gdn_chunk_prep_kernel<32>` | 174 / 70 | 31,104 B | 0 spills | 5,028 | 8 WMMA, 692 FMA-class, 1,286 scalar, 296 mem |
| `gdn_chunk_scan_kernel<32>` | 246 / 52 | 34,176 B | 0 spills | 4,343 | 54 WMMA, 245 FMA-class, 571 cvt/mov, 112 `v_permlanex16_b32`, 287 LDS ops |

### Qwen findings

1. **The largest static red flag is the same D=256 WMMA raw kernel as Gemma
   SWA.** `flash_attn_ext_f16<256,256,8,8>` sits at VGPR 256 with 273 spills,
   812 B/thread private segment and 503 static scratch operations. Every other
   Qwen kernel in this sample has 0 spills (aside from the sparse tile's small
   10 spills/40 B). This is a concrete, generic hypothesis for the dense WMMA
   path: reduce per-block query width (ncols halves accumulator pressure) or
   retune its config row and verify whether spills disappear and attention
   time/rate improves. Prior-art check and a plan are required before changing
   dispatch; iter21 only closed the D=512 WMMA config, not D=256.
2. **IQ4_XS MMQ is clean.** Production `J=16` has 175 VGPR, no spills, 16 WMMA
   and 96 `v_perm_b32`; no scratch pressure. The earlier ubatch penalty
   (`UBATCH-PENALTY-2026-12-14.md`) was the other config row, not this one.
   Any remaining deficit is scheduling/L2/issue, matching
   `q4-mulmat-ubatch`'s planned single-op sweep.
3. **Qwen sparse tile is much lighter than dense WMMA.** 160 VGPR, 10 spills
   (40 B), 512 `v_dot2` + 512 `v_pk_fma`, 21.5 KiB LDS; its instruction class
   matches Gemma's direct Q8_0 tile (dot2 + packed half FMA, no WMMA). The
   static audit does not suggest a new spill problem there.
4. **Indexer and GDN are near their resource limits without spilling.**
   Indexer has only 66 VGPR and 33 KiB LDS, with FMA/convert and scalar work
   consistent with the previously measured instruction-mix roof (~40–46 % of
   f32 peak). GDN scan is high-VGPR (246) but spill-free; prep is 174 VGPR.
   Neither outranks the D256 WMMA spill finding.
5. **Cache modifiers were not explicit in the disassembled loads** of these
   kernels (no visible GLC/SLC/DLC operands), so the cache-hint probe stays a
   low-priority follow-up unless an op-level test shows a specific need.

## Roofline conclusions / proposed next probes

- **Gemma D512 tile (existing urgent item):** static evidence keeps the
  config/occupancy/LDS path open (167 VGPR, no spills, 58 KiB LDS, no WMMA);
  it does not support a spill explanation. Interpret its ceiling using scalar
  dot2/packed-half math, and use the F16 sibling to isolate q8 dequant cost.
- **New high-signal candidate:** D256 WMMA dense attention spills at VGPR 256
  in both Gemma SWA (`<256,256,16,4>`) and Qwen dense (`<256,256,8,8>`). Probe
  smaller ncols/config on a decisive single-op first; exact KLD/PPL gate and
  no regressions. This is independent of the D512 tile iteration.
- **Qwen MMQ / indexer / GDN:** no spill signal; the MMQ ubatch/grid probe and
  indexer/GDN remain as already ranked in CHECKLIST.
