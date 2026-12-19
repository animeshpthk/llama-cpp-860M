# Model ISA/objdump audit — Groot, Nanbeige, Inkling-2, Gemma4-26B (2026-12-19)

Status: **Phase 1 CPU-only static audit + Phase 2 trace inventory + Phase 3
candidate ranking COMPLETE (2026-12-19).** Audit outcomes are tracked as atomic
checklist items (`nanbeige-q5-1-kv-decode` active; `groot-bf16-kv-decode-trace`,
`inkling-attn-indexed-spill`, `inkling-nvfp4-moe`, `wmma-d256-spill-probe`
backlog); the previous broad audit checklist item was retired 2026-12-19.
Candidate 1 (Nanbeige D128 attention width) was subsequently tested in iter26
and rejected at Stage-0 (`TUNING-EVIDENCE-iter26.md`). Candidate 2 (Nanbeige
Q6_K forced-MMQ at ub512) was tested in iter27 and rejected at Stage-0 (up
1.10x, down 0.88x slower; `TUNING-EVIDENCE-iter27.md`). Phase 1 made no GPU run,
benchmark, build, source edit, patch edit or checklist edit. Phase 2 ran
`run.py p` traces through the tester on the baseline build (`build-igpu/bin`);
raw runs under `$BENCH_ROOT/results/runs/phase2-*` and `phase3-nanbeige-ub*`.

## Scope and method

Audited the baseline `build-igpu` HIP objects built from `igpu-build` HEAD
`98ab422e0` (172 `.cu.o` files under
`build-igpu/ggml/src/ggml-hip/CMakeFiles/ggml-hip.dir/__/ggml-cuda/`):

- `llvm-objcopy --dump-section .hip_fatbin=...` -> `clang-offload-bundler
  --unbundle --type=o --targets=hip-amdgcn-amd-amdhsa--gfx1152`.
- Per-kernel resource metadata from `llvm-readobj --notes` (`.note`
  `NT_AMDGPU_METADATA`: `vgpr_count`, `sgpr_count`, `vgpr_spill_count`,
  `sgpr_spill_count`, `group_segment_fixed_size`, `private_segment_fixed_size`,
  `max_flat_workgroup_size`).
- Static instruction mix from `llvm-objdump -d` per function; names demangled
  with `llvm-cxxfilt`. A kernel with <=20 static instructions is treated as a
  stub (`NO_DEVICE_CODE`/abort config) and excluded from comparisons.
- Reproducible script/results: `/tmp/opencode/model-isa-audit/scan.py` and
  `/tmp/opencode/model-isa-audit/results.json` (10,340 kernels; 7,595 non-stub).
- 10 of 172 TUs have no `.hip_fatbin` (host-only/empty TUs):
  `batch-copy`, `fattn-tile`, `fp8`, `fusion`, `ggml-cuda`, `mmf`, `mmq`,
  `set`, `sleep`, `sum`; all 162 device objects contributed kernels and none had
  missing disassembly. These skips are recorded in `results.json`.

Validation on the known object
`template-instances/fattn-tile-instance-q8_0-q8_0-dkq512-dv512.cu.o`
(sha256 `74d17cd44c0badc5...`): `flash_attn_tile<512,512,8,4,false,false,Q8_0,Q8_0,false,false>`
reproduced the existing doc exactly: VGPR 167, SGPR 41, 0 spills, fixed LDS
59,392 B, 12,999 static instructions, 2,048 `v_dot2_f32_f16`, 4,096
`v_pk_fma_f16`, 659 LDS ops, 537 `s_waitcnt`, 228 `s_delay_alu`, 26
`s_barrier`, **0 WMMA**.

Caveats:

- Instruction counts are **static** (all branches and unrolled paths); they are
  not dynamic counts or timing evidence. No performance gain is claimed from a
  static count.
- `LDS` is `group_segment_fixed_size`. Kernels using dynamic shared memory
  (notably `flash_attn_ext_f16`, `mul_mat_q` and some vec kernels) report 0
  there even though their ISA contains `ds_*` ops. Dynamic sizes are noted in
  footnotes where computed; do not read `LDS 0` as "no LDS".
- Kernel-to-model mapping is a **static-dispatch hypothesis** from the source at
  `98ab422e0` (dispatch thresholds, compiled template instances, GGUF header
  inventory, and `/home/fine/llama-swap/config/config.yaml`). Phase 2 traces are
  required to confirm the actual launched names, counts and shares.
- GGUF tensor-type inventory below was read from the GGUF header's tensor
  infos, not inferred from the filename. It disagrees with two filenames in
  useful ways (Inkling uses NVFP4/Q8_0/BF16; Gemma4-26B uses Q4_0/F32).

Key object hashes (sha256 prefix; full per-object hashes and combined manifest
`503a332c78d905bfe7445c49b85f149000cee9af054a48778aa39f873bddcf8e` in `results.json`):
`fattn.cu.o` `6be2f4e62866f536`, `gated_delta_net.cu.o` `3cb6410715749b18`,
`gated-delta-net-chunk.cu.o` `3bc69781574035e6`,
`gated-delta-net-mma.cu.o` `efe8f4e5760280be`,
`ssm-conv.cu.o` `eb1b4daa5a084629`, `inkling2.cu.o` `1b66f2eed3405755`,
`topk-moe.cu.o` `804067accae0cbe9`, `mmid.cu.o` `921af272464ac962`,
`mmvq.cu.o` `a8e4684fa1a112e5`, `mmvq-fq.cu.o` `5e6a8d83eb22705b`,
`convert.cu.o` `e3aa839c1b24bc32`, `template-instances/mmq-instance-q4_k.cu.o`
`5ca293a8ae435eaf`, `mmq-instance-q6_k.cu.o` `305ac4d280556134`,
`mmq-instance-q8_0.cu.o` `9e0972a35c602d0c`, `mmq-instance-q4_0.cu.o`
`510189417f528490`, `mmq-instance-nvfp4.cu.o` `99335853b8d03d4a`.

## Model architecture and tensor-type table

| model | arch / shape | attention / recurrent blocks | FFN / MoE | GGUF tensor types observed | audit KV/config |
|---|---|---|---|---|---|
| `Groot-19B-A3B-Q4_K_M.gguf` | `qwen35moe`, 41 blocks | 10 full dense D256 Q16/KV2 **GQA8**, 31 GDN (`d_state=128`, conv 4, groups 16, dt_rank 32, inner 4096) | 128 experts used 8, expert ff 512 + shared ff 512 | Q4_K 379, Q6_K 64, F32 310 | GrootChat: **BF16 KV**, b512/ub512, `MMVQ_FQ=2`, `FA_SPARSE_QUANT_KV=1` |
| `Nanbeige4.3-3B-Q6_K.gguf` | `nanbeige`, 22 physical x 2 loops = 44 logical dense layers | pure dense attention D128 Q48/KV8 **GQA6**, no SWA/recurrent | dense FFN 10752, no MoE | Q6_K 132, Q8_0 24, F32 45 | recommended **K=q8_0 / V=q5_1**; `run.py` currently only single `--kv` |
| `Inkling-2-Mini-UD-Q4_K_XL.gguf` | `inkling2_loop`, 24 physical; loop core [6,18) x3 -> 48 logical visits | 20 SWA window 1024 + 4 global; D128 Q24/KV8 **GQA3**; indexed relative bias K=16/extent 1024; no RoPE; shortconv cache 4 | MoE 128 used 8, ff 1152, fused gate_up | Q8_0 154, **NVFP4 40 (20 layers)**, BF16 32, F32 518 (no Q4_K tensors in header) | chosen KV not specified; audit both F16 and Q8_0 KV |
| `Gemma4-26B-A4B-QAT-Q4_K_XL.gguf` | `gemma4`, 30 blocks | 25 SWA window 1024 D256 Q16/KV8 **GQA2** + 5 global D512 Q16/KV2 **GQA8**; `shared_kv_layers=0` | 128 experts used 8, expert ff 704 + shared MLP 2112 | **Q4_0 266**, F32 392 (no Q4_K tensors in header) | GemmaChat: **q8_0 KV**, b2048/ub512; final logit softcap 30 |

Common model graph notes from source: Groot/Gemma4/Inkling all route MoE through
`topk_moe_cuda<128, has_bias>` (Groot/Gemma4 no `exp_probs_b`, Inkling has bias
so `has_bias=true`) and `mm_ids_helper<8,...>` (used 8). Gemma4 precomputes
router logits with its own RMSNorm/scale + `ffn_gate_inp` F32 matmul before
`build_moe_ffn`; Groot/Inkling use `build_moe_ffn`'s own router matmul.
Groot/Inkling/Gemma4 all have `n_expert_used=8`, so the small `mm_ids_helper<8>`
specialisation is the likely one.

## Likely active kernel families (static-dispatch hypothesis)

FA compiled set in this build: `GGML_CUDA_FA_QUANTS=q4_0-q4_0;q8_0-q8_0;f16-f16;bf16-bf16;f8_e4m3-f8_e4m3`.
There is **no compiled `q5_1` FA template** (neither vec, tile nor MMA); see
Nanbeige. The four model mappings below assume `flash_attn=on`, `max_bias=0`,
shared mask with `mask->ne[2]==1`, and `n_kv % 256 == 0` (GQA optimisations
apply) for typical prefill/decode batches, with `Q->ne[1]` = query tokens in the
ubatch/sequence. Phase 2 must confirm the actual branch.

| model | phase | hypothesised kernels (exact object display names) | dispatch reason / uncertainty |
|---|---|---|---|
| Groot | decode Q=1 | `convert_unary_cont_vec4<__hip_bfloat16,__half>` (or scalar `convert_unary<__hip_bfloat16,__half>`) -> `flash_attn_tile<256,256,1,8,false,false,F16,F16,false,false>` | BF16 KV not quant; D256 GQA8, Q=1; gqa_opt true so non-quant path returns TILE, then converts BF16->F16. If `gqa_opt_applies=false`, would instead take `flash_attn_ext_vec<256,1,BF16,BF16,false,false,false>` (no conversion). |
| Groot | prefill Q=512 + | BF16->F16 conversion -> `flash_attn_ext_f16<256,256,8,8,false,false,false,false,F16,F16>` | AMD WMMA fast path `Q*ncols2 > 16`, ncols2=8 (GQA8), ncols1=64/8=8; MMA only consumes F16, so whole-cache BF16->F16 copy is launched first. |
| Groot | GDN decode | `gated_delta_net_cuda<float,128,false,false,false,4,true>` (normal) or `...,true,4,true>` (rs-replay variant) | n_tokens<256 so chunk not eligible; n_tokens<2048 so RDNA3.5 GDN MMA returns `ar`; prologue-fused variant preferred when supported. |
| Groot | GDN prefill ub>=256 | `gdn_chunk_prep_kernel<32>` + `gdn_chunk_scan_kernel<32>` | Eligible if F32 q/k/v, S_v=128, H/Hk=2<=4, gfx1152, n_tokens>=256, aligned, no keep_rs. If ub=2048 and n_tokens>=2048, GDN MMA path `ggml_cuda_gated_delta_net_mma::gdn_single<float,16,64,1>` is possible instead/branch-dependent. |
| Groot | conv / MoE | `ssm_conv_long_token<float,true,128,4,32>` (prefill n_t>32) / `ssm_conv<float,true,128,4>` (decode); `mul_mat_q<Q4_K,128,...>` / `mul_mat_q<Q6_K,128,...>` (prefill); `mul_mat_vec_q_kq_wide<Q4_K,true/false>`, `<Q6_K,true/false>` (decode with `MMVQ_FQ=2`); `topk_moe_cuda<128,false>`; `mm_ids_helper<8,F32>` | MoE experts A=8 tokens -> MMVQ/MoE path; prefill uses MMQ J=128. Groot has separate gate/up/down expert tensors (no fused gate_up). |
| Gemma4-26B | SWA decode Q=1 | `flash_attn_ext_vec<256,1,Q8_0,Q8_0,false,false,false>` | D256 GQA2, q8_0 KV: decode quant path picks VEC (Q<=2); no conversion. |
| Gemma4-26B | SWA prefill Q=512 | q8_0->F16 dequant (`dequantize_block_q8_0_f16<false,false>`) -> `flash_attn_ext_f16<256,256,32,2,false,false,false,false,F16,F16>` | tile_quant not chosen for GQA2 at large Q; WMMA path, ncols2=2, ncols1=64/2=32. |
| Gemma4-26B | global D512 decode | `flash_attn_tile<512,512,1,8,false,false,Q8_0,Q8_0,false,false>` | D512 has no WMMA implementation (all D512 `flash_attn_ext_f16` instances are 8-instr stubs); tile ncols2=8, Q<=1 -> ncols1=1. |
| Gemma4-26B | global D512 prefill | `flash_attn_tile<512,512,4,8,false,false,Q8_0,Q8_0,false,false>` | tile ncols2=8, Q>2 -> cols/block=32 -> ncols1=4; reads q8_0 directly (no f16 conversion). |
| Gemma4-26B | matmul / MoE | `mul_mat_q<Q4_0,128,false,(ggml_prec)30,false,false,(mmq_iter_order)0>` prefill; `mul_mat_vec_q<Q4_0,1,false,false,false>` decode; `mul_mat_vec_q_moe<Q4_0,2,true,F32>` multi-token MoE; `topk_moe_cuda<128,false>` | All linear weights Q4_0. Router logits precomputed; topk fusion expected. Shared MLP separate from fused gate_up experts. |
| Nanbeige | decode q8_0/q8_0 | `flash_attn_ext_vec<128,1,Q8_0,Q8_0,false,false,false>` | pure dense D128 GQA6 (ncols2=2), quantized decode Q<=2 -> VEC. |
| Nanbeige | decode q8_0/q5_1 | `dequantize_block_q8_0_f16<false,false>` + `dequantize_block<32,2,&dequantize_q5_1,...,__half>` -> `flash_attn_ext_vec<128,1,F16,F16,false,false,false>` | **no q5_1 FA instance compiled**; best kernel is VEC, `get_fattn_vec_case(128,Q8_0,Q5_1)==nullptr`, fallback converts both whole-cache K and V to F16. |
| Nanbeige | prefill q8_0 KV | q8_0->F16 dequant -> `flash_attn_ext_f16<128,128,32,2,false,false,false,false,F16,F16>` | WMMA path for large Q; `ncols2=2` from GQA6 (even, divisible by 2, not 4/8), ncols1=64/2=32. For f16 KV same MMA kernel without conversion. |
| Nanbeige | matmul | `mul_mat_q<Q6_K,128,false,(ggml_prec)30,false,false,(mmq_iter_order)0>`, `mul_mat_q<Q8_0,...>` prefill; `mul_mat_vec_q<Q6_K,1,false,false,false>`, `mul_mat_vec_q<Q8_0,...>` decode | dense Q6_K/Q8_0 weights (attention q/k/v: 15 layers Q6_K / 7 layers Q8_0; FFN down 21 Q6_K / 1 Q8_0; embd+output Q8_0); no MoE. |
| Inkling | decode | `flash_attn_ext_vec<128,1,{F16,Q8_0},{F16,Q8_0},false,true,false>` if `n_kv%256==0`; else `flash_attn_tile<128,128,2,1,false,true,{F16,Q8_0},{F16,Q8_0},false,false>` | indexed relative bias forces `bias_indexed=true`; GQA3 is odd so `gqa_opt` is false; decode bias-indexed path prefers VEC when aligned, else TILE ncols2=1 (2-col block). |
| Inkling | prefill | `flash_attn_tile<128,128,8,1,false,true,{F16,Q8_0},{F16,Q8_0},false,false>` | indexed bias forces tile ncols2=1 and `max_cols=8`; GQA3 does not enter WMMA MMA (`gqa_opt_applies=false` because indexed bias). Q8_0 KV quant tile reads Q8_0 directly; F16 KV uses F16 tile. |
| Inkling | special / MoE | `short_conv_f32<dyn,res>`, `rel_bias_f32`, `depth_mix_f32<192,4>`, `loop_ctrl_down_f32<256>`, `loop_ctrl_up_f32`, `situ_f32`; `topk_moe_cuda<128,true>`; `mul_mat_q<NVFP4,128,...>` / `<Q8_0,...>` prefill; `mul_mat_vec_q<NVFP4/Q8_0,1,...>` decode; `mul_mat_vec_q_moe<NVFP4/Q8_0,2,true,F32>` | layers 0–19 expert weights NVFP4, layers 20–23 Q8_0; attention/embd Q8_0; BF16 small projections; 48 logical visits via loops. |

## Static resource/mix findings and candidates

### Groot-19B-A3B (`qwen35moe`, BF16 KV, Q4_K/Q6_K weights)

Source mapping hypothesis: 10 full-dense D256 GQA8 layers use flash attention;
31 recurrent layers use GDN + `ssm_conv`; all 41 layers use MoE (`128 used 8`)
plus shared expert. GrootChat sets BF16 KV (`-ctk bf16 -ctv bf16`) and
`GGML_CUDA_MMVQ_FQ=2`.

| kernel (role, hypothesis) | VGPR/SGPR | spills / priv | LDS fixed | static instr | mix highlights |
|---|---:|---|---:|---:|---|
| `flash_attn_ext_f16<256,256,8,8,false,false,false,false,F16,F16>` (dense FA prefill after BF16->F16) | 256 / 107 | **273 V / 10 S spills**, 812 B/thread | 0 (dynamic) | 19,692 | 384 WMMA, 2,078 LDS ops, 1,580 `s_waitcnt`, 1,409 `s_delay_alu`, 3,415 `mov` (`v_mov_b16_e32` 1,398 + `v_mov_b16_e64` 906), 545 `cvt`, **503 scratch ops** |
| `flash_attn_tile<256,256,1,8,false,false,F16,F16,false,false>` (dense FA decode Q=1) | 160 / 41 | 3 V / 0 S, 16 B | 21,504 | 2,074 | 256 `v_dot2_f32_f16`, 256 `v_pk_fma_f16`, 167 LDS ops, 130 `s_waitcnt`, 136 `s_delay_alu`, 52 `cvt`, **0 WMMA** |
| `convert_unary_cont_vec4<__hip_bfloat16,__half>` / scalar sibling (BF16 KV conversion) | 8 / 8 (or 8/38) | 0 / 0 | 0 | 34 (vec4) / 129 (scalar) | 4/1 `v_cvt`; whole-cache pass launched before each tile/MMA FA when KV is BF16 |
| `gdn_chunk_prep_kernel<32>` (GDN prefill) | 174 / 70 | 0 / 0 | 31,104 | 5,028 | 8 WMMA, 367 `v_fma_f32` + 254 `v_fmac_f32`, 106 LDS ops, 163 wait, 727 delay_alu |
| `gdn_chunk_scan_kernel<32>` (GDN prefill) | 246 / 52 | 0 / 0 | 34,176 | 4,343 | 54 WMMA, 287 LDS ops, 112 `v_permlanex16_b32`, 258 `cvt`, 526 delay_alu |
| `gated_delta_net_cuda<float,128,false,false,false,4,true>` (GDN decode prologue) | 70 / 62 | 0 / 0 | 0 | 728 | 53 `global_load_b32`, 53 `v_mul_f32`, 43 `s_add_f32`, 39 `v_fmac_f32`; replay sibling `...,true,4,true>` 70/84, 1,154 instr |
| `ssm_conv_long_token<float,true,128,4,32>` (prefill) / `ssm_conv<float,true,128,4>` (decode) | 59 / 20 / 20 / 25 | 0 / 0 | dynamic (~17.9 KiB long-token) | 1,084 / 258 | 37 LDS ops, 183 delay_alu; short conv 38 delay_alu, 0 LDS ops |
| `mul_mat_q<Q4_K,128,false,(ggml_prec)30,false,false,(mmq_iter_order)0>` / Q6_K sibling (prefill/MoE) | 239 / 39; 211 / 36 | 0 / 0 | 0 fixed (~40.4 / 38.7 KiB dynamic) | 2,689; 2,742 | 32 / 16 WMMA, 124 / 123 LDS ops, 138 / 129 `cvt`, 94 / 105 wait; no spills |
| `mul_mat_vec_q_kq_wide<Q4_K,true>` / `<Q6_K,true>` (decode `MMVQ_FQ=2`) | 64 / 46; 82 / 46 | 0 / 0 | 0 | 1,213; 1,389 | 64 `v_dot4_i32_i8`, 48/43 FMA-class, 174/197 delay_alu; no spills |
| `topk_moe_cuda<128,false>` / `mm_ids_helper<8,F32>` (router/routing) | 31 / 20; 26 / 40 | 0 / 0 | 0 | 1,943; 1,338 | 392 delay_alu, 160 `v_add_f32`, 144 `v_sub_f32`; helper is address/int-heavy, 0 spills |

**Groot red flags / candidates**

1. **D256 GQA8 prefill WMMA spill cliff (high-confidence static).** The exact
   dense full-attention prefill kernel `<256,256,8,8>` is the same spilled
   family already listed in the existing `wmma-d256-spill-probe` (Qwen dense)
   and the Gemma SWA spill: VGPR at the 256 cap, 273 VGPR + 10 SGPR spills,
   812 B/thread private, 503 static scratch ops, 384 WMMA and ~19.7k static
   instructions. Runtime share is **uncertain**: only 10 of 41 blocks are dense
   attention; at shallow prefill MoE/GDN likely dominate, at long context the
   10 dense layers can grow while GDN is recurrent. Phase 2 trace must measure
   the `flash_attn_ext_f16<256,256,8,8>` share before prioritizing.
   - Stage-0 single-op shape: `FLASH_ATTN_EXT`, D256, Q16/KV2 (GQA8), Q=512,
     `n_kv=8K/16K`, F16 KV (or BF16 KV with conversion). Compare compiled
     `<256,256,8,8>` against `<256,256,4,8>` (149 spills/436 B),
     `<256,256,2,8>` (221/692 B), and the tile fallback `<256,256,4,8,F16,F16>`
     (166 VGPR, 0 spills, 4,931 instr) on op time. Note every compiled D256
     WMMA variant spills (149–480 VGPR spills), so **smaller ncols alone is not
     expected to produce a spill-free compiled row**; this probe measures
     whether spill cost matters and whether tile is competitive.
2. **BF16 KV whole-cache conversion hypothesis (dispatch-certain, cost
   unknown).** GrootChat uses BF16 KV, but tile/MMA have only F16 templates;
   decode tile and prefill MMA therefore launch a BF16->F16 conversion before
   attention. Do not overclaim: the earlier `FA-BACKEND-GAP-2026-12-12` test
   found the HIP whole-cache q8_0->f16 conversion hidden at 16K/64K prefill on
   Qwen4. Confirm with trace whether `convert_unary*` / `dequantize*` kernels
   appear before each FA and what share they take; falsify if negligible.
   - Stage-0 comparison: same D256 GQA8 FA shape with BF16 KV vs F16 KV (same
     2-byte row width), plus trace of conversion kernel. No source change
     needed to test the hypothesis.
3. **GDN/SSM have no static spill cliff.** Chunk prep/scan are 174/246 VGPR
   with 31/34 KiB fixed LDS and 0 spills (same kernels as the existing Qwen4
   GDN audit); decode GDN variants are 70–77 VGPR, 0 spills; `ssm_conv` is
   <=59 VGPR, 0 spills. GDN chunk prefill is only eligible at `n_tokens>=256`
   with `H/Hk=2<=4` and no keep_rs; Phase 2 trace should confirm chunk vs
   decode/prefill branch (and whether `gdn_single` is selected at ub>=2048).
4. **MoE matvec/matmul are clean at the static level.** Q4_K/Q6_K MMQ J=128
   have 0 spills (239/211 VGPR near the cap but no spill), decode `MMVQ_FQ`
   wide kernels are 60–82 VGPR with 0 spills, and router/topk is 0-spill.
   Static data does not support a register-spill explanation for MoE; existing
   `q4-mulmat-ubatch` grid/L2 work is the relevant prior item.

### Gemma4-26B-A4B (`gemma4`, q8_0 KV, Q4_0 weights)

Source mapping hypothesis: 25 SWA layers D256 GQA2 + 5 global layers D512
GQA8; all linear weights are Q4_0; 30 MoE layers (`128 used 8`) with fused
`ffn_gate_up_exps` Q4_0 and a separate shared MLP; router logits computed
before `build_moe_ffn`; final logit softcap 30 (output-only).

| kernel (role, hypothesis) | VGPR/SGPR | spills / priv | LDS fixed | static instr | mix highlights |
|---|---:|---|---:|---:|---|
| `flash_attn_ext_f16<256,256,32,2,false,false,false,false,F16,F16>` (SWA D256 GQA2 prefill, q8_0->F16) | 256 / 107 | **270 V / 10 S spills**, 792 B/thread | 0 (dynamic) | 19,858 | 384 WMMA, 2,096 LDS ops, 1,544 wait, 1,463 delay_alu, 3,472 `mov`, 545 `cvt`, **460 scratch ops** |
| `flash_attn_ext_vec<256,1,Q8_0,Q8_0,false,false,false>` (SWA decode Q=1) | 140 / 46 | 0 / 0 | 2,304 | 3,688 | 0 `v_dot2`, 128 `v_pk_fma_f16`, 193 LDS ops, 171 wait, 414 delay_alu, 353 `cvt`, 256 `v_bfe_i32`; inline q8_0 dequant (F16 sibling: 134 VGPR, 8,448 LDS, 1,743 instr, 128 `v_dot2`) |
| `flash_attn_tile<512,512,4,8,false,false,Q8_0,Q8_0,false,false>` (global D512 GQA8 prefill) | 168 / 41 | 0 / 0 | 59,392 | 13,033 | 2,048 `v_dot2_f32_f16`, 4,096 `v_pk_fma_f16`, **0 WMMA**, 659 LDS ops, 546 wait, 226 delay_alu, 26 barrier, 550 `cvt` |
| `flash_attn_tile<512,512,1,8,false,false,Q8_0,Q8_0,false,false>` (global D512 GQA8 decode) | 67 / 41 | 0 / 0 | 18,432 | 4,160 | 512 `v_dot2`, 512 `v_pk_fma`, 370 LDS ops, 357 wait, 301 `cvt`; F16 sibling 70 VGPR / 2,953 instr |
| `mul_mat_q<Q4_0,128,false,(ggml_prec)30,false,false,(mmq_iter_order)0>` (prefill/MoE) | 229 / 40 | 0 / 0 | 0 fixed (~40.4 KiB dynamic) | 2,482 | 32 WMMA, 124 LDS ops, 132 `cvt`, 126 `mov`, 70 wait; no spills |
| `mul_mat_vec_q<Q4_0,1,false,false,false>` / `mul_mat_vec_q_moe<Q4_0,2,true,F32>` (decode) | 18 / 34; 30 / 40 | 0 / 0 | 0 | 319; 588 | decode matvec scalar/address-heavy, no spills |
| `topk_moe_cuda<128,false>` (router topk) | 31 / 20 | 0 / 0 | 0 | 1,943 | 392 delay_alu, 160 `v_add_f32`, 144 `v_sub_f32`, 0 spills |

**Gemma4-26B red flags / candidates**

1. **SWA D256 GQA2 prefill WMMA spill cliff.** `<256,256,32,2>` is another
   D256 64-column WMMA spill row (270 V/10 S, 792 B private, 460 scratch ops),
   slightly worse than the existing E4B `<256,256,16,4>` (246/676 B) and in
   the same family as Groot `<256,256,8,8>` and Qwen dense. It runs on 25 SWA
   layers with fixed window 1024, so its runtime share should be roughly flat
   with depth; for E4B the analogous 20-layer SWA kernel was ~124–127 ms per
   2048-token prefill (5–6 % at d0, less at deep context). For 26B the exact
   share is **unverified**; Phase 2 trace must measure it.
   - Stage-0 shape: `FLASH_ATTN_EXT`, D256, Q16/KV8 (GQA2), Q=512,
     `n_kv=2048/8K` (SWA window relevant) with q8_0 KV (and F16 KV to separate
     dequant cost); compare `<256,256,32,2>` (270 spills) against
     `<256,256,16,2>` (243 spills), `<256,256,8,2>` (264 spills), and tile
     `<256,256,16,2,F16,F16>` (182 VGPR, 0 spills, 4,960 instr). Again every
     compiled D256 WMMA row spills; this is a generic D256 WMMA probe row.
2. **Global D512 GQA8 tile is a dot2/packed-half kernel, not WMMA.** Prefill
   `<512,512,4,8,Q8_0,Q8_0>` (168 VGPR, 0 spills, 59,392 B LDS, 13,033 instr)
   is nearly identical in resource and instruction mix to the E4B GQA4
   `<512,512,8,4>` kernel in the prior doc (167 VGPR, 59,392 B, 12,999 instr,
   2,048 dot2 + 4,096 pk_fma, 0 WMMA): changing GQA grouping 4->8 just swaps
   ncols1/ncols2 at the same total 32 columns. It has **no spill issue**; the
   existing D512 config/occupancy/LDS path remains the open question (iter21/
   iter24 history), not a new register cliff. Its static ceiling should be
   compared against the dot2/LDS issue roof, not WMMA peak.
   - Stage-0 shape: `FLASH_ATTN_EXT`, D512, Q16/KV2 (GQA8), Q=512,
     `n_kv=8K/16K`, q8_0 KV (exact 26B global shape, not E4B GQA4), comparing
     tile rows and, only if a real hypothesis exists, other compiled tile
     configs; keep KLD/PPL gate and decode checks if dispatch changes.
3. **SWA decode q8_0 vec is static-instruction-heavy but spill-free.** The
   q8_0 vector kernel is 140 VGPR / 3,688 instr with 353 `cvt` and `v_bfe_i32`
   dequant in the loop, versus F16 vec 134 VGPR / 1,743 instr with 128
   `v_dot2` + 128 `v_pk_fma`. No spills; decode may be memory-bound, so static
   inflation is not proof of loss. Trace SWA decode share and run a Stage-0
   single-op Q=1, D256, GQA2, q8_0 vs F16 vec comparison before considering
   changes.
4. **Q4_0 matmul is clean and already covered by `q4-mulmat-ubatch`.** J=128
   prefill has 229 VGPR, 32 WMMA, 0 spills; decode MMVQ and MoE rows are
   <=30 VGPR, 0 spills. Static data rules out a spill cause for the existing
   Q4_0 ubatch/grid sensitivity. The GGUF header has Q4_0 (not Q4_K) linear
   weights; Phase 2 traces should look for Q4_0 kernels, not Q4_K.

### Nanbeige4.3-3B (`nanbeige`, Q6_K/Q8_0 weights, pure dense attention D128 GQA6, 44 logical layers)

Source mapping hypothesis: 22 physical blocks repeated twice -> 44 logical
dense attention + FFN layers; every layer is full attention D128 Q48/KV8
(GQA6), no SWA/MoE/recurrent. Recommended KV is K=q8_0 / V=q5_1; this build
only compiles FA quant combinations `q4_0-q4_0`, `q8_0-q8_0`, `f16-f16`,
`bf16-bf16`, `f8_e4m3-f8_e4m3` (no `q5_1` object).

| kernel (role, hypothesis) | VGPR/SGPR | spills / priv | LDS fixed | static instr | mix highlights |
|---|---:|---|---:|---:|---|
| `flash_attn_ext_vec<128,1,Q8_0,Q8_0,false,false,false>` (decode q8_0/q8_0) | 190 / 89 | 0 / 0 | 1,280 | 2,412 | 0 `v_dot2`, 64 `v_pk_fma`, 44 LDS ops, 189 `cvt`, 165 `mov`, 257 delay_alu; no spills (F16 vec sibling 94/43 VGPR, 4,352 LDS, 1,413 instr, 64 dot2) |
| `flash_attn_ext_vec<128,1,F16,F16,false,false,false>` (decode q8_0/q5_1 fallback target) | 94 / 43 | 0 / 0 | 4,352 | 1,413 | 64 `v_dot2`, 64 `v_pk_fma`, 41 LDS ops, 88 wait; requires conversion kernels below |
| `dequantize_block_q8_0_f16<false,false>` (K q8_0 -> F16) | 64 / 8 | 0 / 0 | 2,176 | 617 | 64 `v_bfe_i32`, 64 `v_cvt_f16_i16_e32`, 85 `v_mov_b16`; whole-cache pass |
| `dequantize_block<32,2,&dequantize_q5_1,...,__half>` (V q5_1 -> F16) | 14 / 38 | 0 / 0 | 0 | 155 | generic scalar block dequant; whole-cache pass |
| `flash_attn_ext_f16<128,128,32,2,false,false,false,false,F16,F16>` (prefill q8_0/f16 KV) | 256 / 107 | **70 V / 18 S spills**, 232 B/thread | 0 (dynamic) | 19,562 | 384 WMMA, 1,927 LDS ops, 1,509 wait, 1,918 delay_alu, 3,160 `mov`, 830 `cvt`, **171 scratch ops** |
| `flash_attn_tile<128,128,32,2,false,false,F16,F16,false,false>` (spill-free tile sibling) | 228 / 42 | 0 / 0 | 33,792 | 5,972 | 1,024 `v_dot2` + 1,024 `v_pk_fma`, 0 WMMA, 320 LDS ops, 271 wait |
| `flash_attn_tile<128,128,1,2,false,false,F16,F16,false,false>` (f16 decode if gqa_opt false / tile path) | 77 / 41 | 0 / 0 | 5,248 | 1,035 | 64 dot2 + 64 pk_fma, 76 LDS ops, 0 spills |
| `mul_mat_q<Q6_K,128,false,(ggml_prec)30,false,false,(mmq_iter_order)0>` (prefill Q6_K) | 211 / 36 | 0 / 0 | 0 fixed (~38.7 KiB dynamic) | 2,742 | 16 WMMA, 123 LDS ops, 129 `cvt`, 105 wait; no spills |
| `mul_mat_q<Q8_0,128,false,(ggml_prec)30,false,false,(mmq_iter_order)0>` (prefill Q8_0) | 230 / 42 | 0 / 0 | 0 fixed (~61.9 KiB dynamic) | 2,360 | 32 WMMA, 122 LDS ops, 132 `cvt`, 75 wait; near LDS ceiling (2x61,952=123,904 <128 KiB/WGP) |
| `mul_mat_vec_q<Q6_K,1,false,false,false>` / `mul_mat_vec_q<Q8_0,1,...>` (decode matvec) | 27 / 34; 15 / 34 | 0 / 0 | 0 | 367; 309 | scalar/address-heavy, 0 spills |

**Nanbeige red flags / candidates**

1. **Recommended K=q8_0 / V=q5_1 has no compiled native FA kernel and falls
   back to F16 conversion + F16 vector kernel at decode.** `GGML_CUDA_FA_QUANTS`
   excludes `q8_0-q5_1`; `FATTN_VEC_CASES_ALL_D(Q8_0,Q5_1)` is compiled out, and
   no tile/MMA instance accepts q5_1. Source confirms
   `ggml_cuda_get_fattn_vec_case(128,Q8_0,Q5_1)==nullptr`, so
   `ggml_cuda_flash_attn_ext_vec` selects `<128,1,F16,F16>` and
   `get_alloc_size` requests F16 scratch for **both** K and V, launching
   `dequantize_block_q8_0_f16<false,false>` and the q5_1 block dequant before
   every attention call. For prefill, the F16 MMA path also needs F16 K/V, so
   q8_0/q5_1 conversion happens there as well; q8_0/q8_0 decode, by contrast,
   reads q8_0 directly in `flash_attn_ext_vec<128,1,Q8_0,Q8_0>` (190 VGPR,
   2,412 instr, no conversion). This is the most concrete Nanbeige candidate,
   but the runtime cost is **unmeasured** (decode may be memory-bound and the
   conversion pass could be partially hidden, as prior Qwen4 FA-gap tests
   found for q8_0->f16 prefill).
   - Stage-0/Phase-2: single-op `FLASH_ATTN_EXT` D128 GQA6 Q=1, `n_kv=8K`,
     compare K/V `q8_0/q5_1` vs `q8_0/q8_0` vs `f16/f16` (op time and trace).
     Also trace decode with the recommended mixed KV (requires `--ctk/--ctv`
     plumbing) to confirm dequant kernels + F16 vec are active. Candidate
     follow-up (Phase 3, needs build/test decision): add `q8_0-q5_1` to
     `GGML_CUDA_FA_QUANTS` so the already-present `FATTN_VEC_CASES_ALL_D(Q8_0,Q5_1)`
     template can be compiled, or choose a compiled KV pair; check template
     build impact and KLD/PPL. No code change in Phase 1.
2. **D128 GQA6 prefill WMMA spills 70 VGPR/18 SGPR.** The `<128,128,32,2>`
   MMA kernel has 70 VGPR + 18 SGPR spills, 232 B/thread private, 171 scratch
   ops, 384 WMMA and 19,562 static instr. Because Nanbeige has 44 logical
   attention layers, prefill attention share could be significant; runtime
   share is **unverified**. A spill-free tile sibling
   `<128,128,32,2,F16,F16>` (228 VGPR, 0 spills, 5,972 instr, 1,024 dot2/1,024
   pk_fma) is already compiled; also `<128,128,8,2,F16,F16>` MMA is spill-free
   (256 VGPR, 0 spills, 10,116 instr) while `<128,128,16,2>` spills 13/8.
   - Stage-0 shape: `FLASH_ATTN_EXT`, D128, Q48/KV8 (GQA6), Q=512,
     `n_kv=8K/16K`, F16 KV (and q8_0 KV to include dequant conversion): compare
     `<128,128,32,2>` MMA vs `<128,128,32,2>` tile and, if a dispatch/config
     probe is available, `<128,128,8,2>` MMA; measure op time; KLD/PPL if
     switching dispatch.
3. **Q6_K/Q8_0 MMQ/MMVQ are clean.** J=128 Q6_K/Q8_0 have 0 spills (211/230
   VGPR) and decode MMVQ 15–27 VGPR, 0 spills. Static data gives no spill
   rationale for matmul; Nanbeige is a weight-matmul-dominated pure dense
   model (Q6_K 132 tensors, FFN 10752), so Phase 2 should measure Q6_K MMQ and
   MMVQ share and efficiency against the ~5.8 TF practical ceiling. Q8_0 J=128
   uses 61,952 B dynamic shared + 230 VGPR at 256 threads; watch its occupancy
   but no spill.
   - Stage-0 op shapes (if trace shows matmul is dominant): Q6_K MUL_MAT at
     m=10752, n=512, k=3072 (gate/up) and m=3072, n=512, k=10752 (down), and
     n=1 decode; Q8_0 at similar shapes for the 7 Q8_0 layers.

### Inkling-2-Mini (`inkling2_loop`, 24 physical / 48 logical visits, D128 GQA3 indexed relative bias, shortconv, MoE 128/8)

Source mapping hypothesis: 48 logical layer visits (core [6,18) repeated 3
passes); 20 physical/typical layers SWA window 1024, 4 global; attention D128
Q24/KV8 (GQA3) with indexed relative bias (K=16, extent 1024) and no RoPE;
shortconv cache 4; MoE 128 used 8 with fused gate_up; layer expert tensor types
are **NVFP4 for layers 0–19 and Q8_0 for layers 20–23**; attention/embedding
Q8_0; BF16 small projections. Recommended KV in task notes is not explicit;
both F16 and Q8_0 KV are shown.

| kernel (role, hypothesis) | VGPR/SGPR | spills / priv | LDS fixed | static instr | mix highlights |
|---|---:|---|---:|---:|---|
| `flash_attn_tile<128,128,8,1,false,true,F16,F16,false,false>` (indexed-bias prefill F16 KV) | 128 / 59 | **65 V / 0 S spills**, 256 B/thread | 12,288 | 4,576 | 512 `v_dot2`, 512 `v_pk_fma`, 282 LDS ops, 336 wait, 493 delay_alu, 159 scratch ops, 143 `mov`, 69 `cvt`; 0 WMMA |
| `flash_attn_tile<128,128,8,1,false,true,Q8_0,Q8_0,false,false>` (indexed-bias prefill Q8_0 KV) | 160 / 58 | 23 V / 0 S, 96 B/thread | 12,288 | 5,452 | 512 dot2, 512 pk_fma, 282 LDS ops, 313 wait, 330 delay_alu, 64 scratch, 325 `cvt`, 450 `mov` |
| `flash_attn_ext_vec<128,1,F16,F16,false,true,false>` (indexed-bias decode, aligned) | 110 / 59 | 0 / 0 | 4,352 | 1,436 | 64 dot2, 64 pk_fma, 44 LDS ops, 82 wait, 176 delay_alu |
| `flash_attn_ext_vec<128,1,Q8_0,Q8_0,false,true,false>` (indexed-bias decode q8_0) | 191 / 93 | 0 / 0 | 1,280 | 2,446 | 0 dot2, 64 pk_fma, 45 LDS ops, 190 `cvt`, 234 delay_alu; no spills |
| `flash_attn_tile<128,128,2,1,false,true,F16,F16,false,false>` (decode fallback if n_kv%256!=0) | 101 / 58 | 0 / 0 | 5,248 | 2,159 | 128 dot2, 128 pk_fma, 150 LDS ops, 275 delay_alu; Q8_0 sibling 103 VGPR, 3,344 instr |
| `short_conv_f32<true,true>` / `<true,false>` / `<false,true>` / `<false,false>` (conv cache 4, fused bias/silu/residual variants) | 39/67, 37/65, 35/56, 33/53 | 0 / 0 | 0 | 868, 856, 672, 661 | scalar/control-heavy: e.g. 125 delay_alu, 58 cselect, 46 `s_mul_i32`; no spills |
| `rel_bias_f32` (fused relative-position bias K=16) | 28 / 50 | 0 / 0 | 544 | 581 | 73 delay_alu, 52 `s_and_b32`, 48 `s_cselect_b32`; no spills |
| `depth_mix_f32<192,4>` (residual depth mix, aligned) / `<192,1>` | 64 / 98; 64 / 94 | 0 / 0 | 432 | 2,419; 2,158 | 374 delay_alu, 168 cselect, 160 `v_add_f32_e32`, 87 LDS ops; no spills |
| `loop_ctrl_down_f32<256>` / `loop_ctrl_up_f32` (loop controller) | 17/34; 17/34 | 0 / 0 | 512; 0 | 273; 247 | 32 `v_add_f32_dpp`; 35/33 delay_alu; no spills |
| `situ_f32` (fused SITU activation) | 14 / 65 | 0 / 0 | 0 | 778 | 96 delay_alu, 85 `s_mul_i32`, 60 `s_addc_u32`, 59 `s_mul_hi_u32`; no spills |
| `topk_moe_cuda<128,true>` (router bias) | 35 / 22 | 0 / 0 | 0 | 1,981 | 394 delay_alu, 160 `v_add_f32`, 142 `v_sub_f32`; no spills |
| `mul_mat_q<NVFP4,128,false,(ggml_prec)30,false,false,(mmq_iter_order)0>` (layers 0–19 experts prefill) | 177 / 40 | 0 / 0 | 0 fixed (~61.9 KiB dynamic) | 4,190 | 16 WMMA, 96 `v_perm_b32`, 94 LDS ops, 554 delay_alu, 238 `v_mul_f32_e32`, 209 wait; software FP4 unpack, no spills |
| `mul_mat_q<Q8_0,128,false,...>` (layers 20–23 experts / attention prefill) | 230 / 42 | 0 / 0 | 0 fixed (~61.9 KiB dynamic) | 2,360 | 32 WMMA, 122 LDS ops, 75 wait; no spills |
| `mul_mat_vec_q<NVFP4,1,false,false,false>` / `mul_mat_vec_q_moe<NVFP4,2,true,F32>` (decode) | 36/34; 57/44 | 0 / 0 | 0 | 468; 1,178 | 24 / 96 `v_perm_b32`; no spills; Q8_0 siblings 15/34, 309 instr and 28/40, 550 instr |

**Inkling red flags / candidates**

1. **Indexed-bias + GQA3 forces TILE on prefill and spills there.** Because
   `bias_indexed=true` disables `gqa_opt_applies`, and GQA3 is odd, the AMD
   WMMA MMA path is not selected; prefill falls to `flash_attn_tile` with
   `ncols2=1` and the bias-indexed `max_cols=8`, producing
   `<128,128,8,1,false,true,...>`: 65 VGPR spills / 256 B private on F16 KV and
   23 spills / 96 B on Q8_0 KV. The smaller compiled tile
   `<128,128,4,1,false,true,F16,F16>` has 9 spills / 64 B (Q8_0 variant 0
   spills, 4,016 instr), and decode vec is spill-free. Runtime share is
   **unknown**; Inkling has 48 logical attention visits (loop core repeated 3x),
   so even a modest per-call cost matters, but relative bias and repeated
   shortconv/loop controllers also consume time.
   - Stage-0 shape: `FLASH_ATTN_EXT` D128 GQA3 Q=512 with indexed bias
     (relative bias K=16) and F16 KV, `n_kv=8K`; compare `<128,128,8,1,bias>`
     vs `<128,128,4,1,bias>` vs `<128,128,2,1,bias>` on op time and trace the
     actual indexed-bias path. If a single-op indexed-bias shape is awkward,
     Phase 2 model trace is the gate first. Also confirm no WMMA FA kernel is
     launched for Inkling prefill (falsifier: if a `flash_attn_ext_f16` WMMA
     kernel appears with bias, dispatch differs from this hypothesis).
2. **Architecture-specific kernels have no spill/occupancy cliff, but launch
   inventory is large.** `short_conv_f32` (4 variants, 661–868 instr, 33–39
   VGPR), `rel_bias_f32` (581 instr, 544 B LDS), `depth_mix_f32<192,4>`
   (2,419 instr, 374 delay_alu), `loop_ctrl_*` (247/273 instr), and `situ_f32`
   (778 instr) all have 0 spills and low VGPR; their mixes are scalar/control
   heavy. The 48 logical layer visits make their **launch count / runtime
   share** the important unknown, not registers. `depth_mix` and `situ` may be
   nontrivial elementwise work over many tokens/experts. Phase 2 should count
   launches and time for each of these; falsify if their combined share is
   small.
3. **Actual GGUF types are Q8_0/NVFP4/BF16, not Q4_K.** Header inventory:
   Q8_0 154, NVFP4 40 (layers 0–19 expert `ffn_gate_up_exps` + `ffn_down_exps`,
   with per-expert scale F32), BF16 32 (small conv/sink projections), F32 518.
   NVFP4 MMQ/MMVQ are spill-free but static instruction-heavy: NVFP4 J=128 has
   4,190 instr and 96 `v_perm_b32` vs Q8_0 J=128 2,360 instr / 0 `v_perm`;
   decode NVFP4 468 instr (or 1,178 MoE) vs Q8_0 309/550. On gfx1152 there is
   no fp4 hardware, so this is the generic software-unpack/dequant path. No
   code change is implied; Phase 2 trace must confirm NVFP4 kernels are active
   for 20 layers and measure their share vs Q8_0 layers and attention/architecture
   kernels.
   - Stage-0 op shape if trace shows NVFP4 share: `MUL_MAT`/`MUL_MAT_ID`
     NVFP4 at gate_up `m=2304, n=512, k=2304` and down `m=2304, n=512, k=1152`
     (and n=1 decode, 128 experts used 8), comparing against Q8_0 at the same
     output/input dims; check quantization-scale handling and KLD/PPL if any
     numeric change is proposed later.

## Top ranked Phase-2 trace targets (confirm / falsify)

1. **Nanbeige recommended q8_0/q5_1 vector fallback.** Trace `run.py p` at d0
   and 16K with `--ctk q8_0 --ctv q5_1` (after main context adds mixed-KV
   plumbing) and decode `tg128` with the same KV; record per-kernel counts and
   shares. Confirm: `dequantize_block_q8_0_f16` + q5_1 block dequant +
   `flash_attn_ext_vec<128,1,F16,F16>` appear in place of native q8_0 vec;
   quantify their share across 44 logical layers. Falsify: conversion time is
   tiny/hidden, or a native `q8_0/q5_1` kernel unexpectedly exists (static
   scan says it does not). Also trace prefill to confirm
   `flash_attn_ext_f16<128,128,32,2>` share and Q6_K/Q8_0 MMQ share.
2. **Groot D256 GQA8 dense attention prefill spill + BF16 KV conversion.**
   Trace `run.py p` pp2048 at d0 and 16K with GrootChat config (`-ctk bf16
   -ctv bf16`, ub512, Groot GGUF). Confirm: `flash_attn_ext_f16<256,256,8,8>`
   is launched and its time share at depth; whether
   `convert_unary_cont_vec4<__hip_bfloat16,__half>` runs before each tile/MMA
   and its share; decode kernel is `flash_attn_tile<256,256,1,8,F16,F16>`, not
   vec. Falsify: attention share is small vs GDN/MoE, or conversion is
   negligible (consistent with the earlier hidden-conversion result), or a
   different FA branch (e.g. vec BF16) runs. Also confirm GDN chunk vs
   `gated_delta_net_cuda`/`gdn_single` branch and `ssm_conv_long_token` share.
3. **Gemma4-26B SWA vs global attention split.** Trace pp2048 at d0, 16K and
   32K with GemmaChat config (`q8_0` KV, ub512). Confirm: SWA kernel
   `flash_attn_ext_f16<256,256,32,2>` (270 spills) has a flat per-batch share,
   global kernel `flash_attn_tile<512,512,4,8,Q8_0>` share grows ~linearly with
   depth and uses no WMMA, and decode uses `flash_attn_ext_vec<256,1,Q8_0,Q8_0>`
   for SWA plus `<512,512,1,8,Q8_0>` for global. Falsify: Q4_0 matmul dominates
   at all depths or SWA share is negligible. Confirm `mul_mat_q<Q4_0,128>` is
   the matmul kernel (not Q4_K) and compare its shallow share with E4B.
4. **Inkling indexed-bias / GQA3 attention and architecture-kernel inventory.**
   Trace pp2048 and decode `tg128` at d0 and 16K with the chosen Inkling KV
   config. Confirm: prefill launches
   `flash_attn_tile<128,128,8,1,false,true,...>` (or the Q8_0 variant), decode
   launches bias-indexed vec `<128,1,...,false,true,...>`; **no** WMMA
   `flash_attn_ext_f16` kernel is active. Inventory time/counts of
   `short_conv_f32*`, `rel_bias_f32`, `depth_mix_f32`, `loop_ctrl_*`,
   `situ_f32`, `topk_moe_cuda<128,true>` and NVFP4/Q8_0 MMQ/MMVQ; confirm
   NVFP4 kernels appear for layers 0–19 and Q8_0 for 20–23. Falsify: indexed
   bias does not force tile, or architecture kernels are negligible.
5. **Nanbeige D128 GQA6 prefill spill + Q6_K/Q8_0 matmul share.** Trace pp2048
   d0/16K and decode `tg128` with `q8_0/q8_0` (a compiled KV pair) to isolate
   the non-KV-mix baseline. Confirm: `flash_attn_ext_f16<128,128,32,2>` share
   and spill cost candidate; `mul_mat_q<Q6_K,128>` and
   `mul_mat_vec_q<Q6_K,1>` share vs Q8_0 and elementwise/rope. Falsify: Q6_K
   dense matmul dominates so heavily that D128 attention spill is secondary
   (then Stage-0 Q6_K matmul efficiency is the target).
6. **Groot/Gemma MoE and GDN/Q4_0 matmul baselines.** Trace decode and prefill
   to rank the remaining share: Groot GDN chunk/scan + `ssm_conv` +
   Q4_K/Q6_K MMQ/MMVQ (`MMVQ_FQ=2` wide kernels) + `topk_moe_cuda<128,false>`;
   Gemma4 Q4_0 MMQ/MMVQ + MoE + router topk. Static scan says neither family
   has active spill cliffs (only Q2_K MMQ rows in the whole build spill, and
   those are not used by these models); the purpose is to rank runtime share,
   not to justify a spill fix.

## Phase 2 runtime trace results (2026-12-19)

All nine `run.py p` traces completed rc 0 with `gpu-first`, ROCm0, baseline
`build-igpu/bin/llama-bench` (`98ab422e0`, libggml-hip SHA
`3a59622f...`, summary git HEAD `3e325e339ef6`), shipped gates
`GGML_CUDA_MMVQ_FQ=2 LLAMA_IDX_K_RAW=1`, pp2048 `-r 3`. Groot used BF16 KV
with `--no-bins`; Gemma4-26B/Inkling used q8_0 KV with `softcap_f32` marker
bins; Nanbeige used recommended `q8_0/q5_1` (`--no-bins`) plus `q8_0/q8_0` d0
comparison. Marker traces have one bin per 2048-token batch (d0: warmup bin 0
+ timed bins 1-3; d16k: 8 depth-fill bins + warmup + timed bins 9-11); no-bin
traces aggregate depth fill + warmup + timed reps (d0 is 4 batches; d16k
includes 16K fill). Shares below are from raw kernel sums in each trace CSV;
timed-bin shares use the marker class table.

### Groot-19B-A3B (`qwen35moe`, BF16 KV)

| trace | total | top runtime shares |
|---|---:|---|
| d0 | 15.29 s (4 batches) | `mul_mat_q<Q4_K,32>` 28.1%, `<Q4_K,128>` 22.7%, `Cijk` 8.6%, `mul_mat_q<Q6_K,32>` 8.1%, `dequantize_block_q6_K` 1.3%, `flash_attn_ext_f16<256,256,8,8>` **3.7%**, GDN chunk 3.3%, `ssm_conv_long_token` 2.3% |
| d16k (incl fill) | 55.33 s | `mul_mat_q<Q4_K,32>` 23.2%, `flash_attn_ext_f16<256,256,8,8>` **20.7%** (11.456 s), `mul_mat_q<Q4_K,128>` 18.6%, `Cijk` 7.3%, `mul_mat_q<Q6_K,32>` 6.7%, GDN chunk 2.7%, `ssm_conv_long_token` 2.0% |

- The dense D256 GQA8 prefill kernel is confirmed as the spilled
  `flash_attn_ext_f16<256,256,8,8,F16,F16>`: 3.7% at d0 and 20.7% of the
  whole d16k trace (timed-at-depth share is at least this); it is a real
  deep-context target, but every D256 WMMA ncols row spills (149-480 spills).
- **BF16 KV conversion is negligible/falsified:** `convert_unary_cont_vec4<__hip_bfloat16,__half>`
  is 10.6 ms (0.07%) at d0 and 251.9 ms (0.46%) at d16k. Do not carry the
  conversion-removal hypothesis without another workload showing cost.
- Groot's Q6_K weights also show `Cijk` + `dequantize_block_q6_K` (~10% d0)
  matching the Nanbeige `should_use_mmq` threshold path below (MoE with
  `n_experts>=64` still takes MMQ).

### Gemma4-26B-A4B (`gemma4`, Q4_0 weights, q8_0 KV)

| trace | timed-bin total | timed shares |
|---|---:|---|
| d0 (bin 1-3 mean) | 4.54 s | flash 15.8% (SWA D256 `flash_attn_ext_f16<256,256,32,2>` + global D512 `flash_attn_tile<512,512,4,8,Q8_0>`), matmul 66.1% (`mul_mat_q<Q4_0,32>` 36.8%, `<Q4_0,128>` 19.1% overall), elemwise 8.4%, other 9.7% |
| d16k (bin 9-11 mean) | 8.02 s | flash **52.3%** (global D512 tile grows ~5.5×; SWA flat), matmul 37.3%, elemwise 4.9%, other 5.5% |

- Whole d16k trace kernel split: global `flash_attn_tile<512,512,4,8,...>` =
  25.75 s (33.0%), SWA `flash_attn_ext_f16<256,256,32,2>` = 5.76 s (7.4%),
  `flash_attn_combine_results<512>` 0.23 s.
- The deep winner is the already-closed D512 global tile (spill-free, scalar
  dot2/pk_fma). SWA D256 spills 270 VGPR/10 SGPR but is small/flat at depth;
  low priority.

### Inkling-2-Mini (`inkling2_loop`, Q8_0/NVFP4/BF16, q8_0 KV)

| trace | timed-bin total | timed shares |
|---|---:|---|
| d0 | 12.58 s | matmul 69.3%, **flash 10.9%**, elemwise 10.2%, other 8.9%, gdn 0.7% |
| d16k | 16.15 s | matmul 53.4%, **flash 30.2%**, elemwise 8.7%, other 7.2%, gdn 0.5% |

- **Actual prefill attention kernel is MMA, not tile:**
  `flash_attn_ext_f16<128,128,64,1,false,true,false,false,F16,F16>` (indexed
  bias, GQA3) is called 192× per 2048-token batch. Static metadata: 256 VGPR,
  **90 VGPR spills, 224 B private, 33,621 static instr, 384 WMMA**. Smaller
  compiled indexed-bias variants `<128,128,32,1>` (29 spills, 20,763 instr)
  and `<128,128,16,1>` (4 spills, 14,365 instr) exist; Phase-1 tile hypothesis
  is superseded by this trace.
- **Largest single runtime cost is NVFP4 MoE MMQ:**
  `mul_mat_q<(ggml_type)40,32>` (NVFP4, 103 VGPR, 0 spills, 2,180 static
  instr, 6 WMMA, 96 `v_perm`) is **51.9%** of whole d0 trace and **44.0%** of
  d16k (26.08 s / 77.98 s); Q8_0 MMQ layers are 11.0% d0 / 9.3% d16k.
- Custom architecture kernels total ~8-9% of trace: `rel_bias_f32` 2.5/2.1%,
  `depth_mix_f32<192,4>` 1.8/1.6%, `situ_f32` 1.6/1.4%, shortconv ~0.7%,
  `ssm_conv` 0.7/0.6%; all spill-free. Relative-bias/GQA3 attention spill and
  NVFP4 MoE MMQ are the real runtime targets.

### Nanbeige4.3-3B (`nanbeige`, Q6_K/Q8_0 weights, 44 logical layers)

| trace | total | kernel shares |
|---|---:|---|
| d0 q8_0/q5_1 | 37.37 s (4 batches) | `Cijk_...HB` hipBLAS GEMM **62.9%**, `dequantize_block_q6_K<__half>` **10.7%**, half/float convert 3.8%, `flash_attn_ext_f16<128,128,32,2>` **12.4%**, `mul_mat_q<Q8_0,128>` 3.3%, KV fallback dequant q8_0 0.08% + q5_1 0.2% |
| d16k q8_0/q5_1 | 207.21 s incl 16K fill | `flash_attn_ext_f16<128,128,32,2>` **51.2%** (106.108 s), `Cijk` 34.3%, `dequantize_block_q6_K` 5.8%, half/float convert 2.1%, Q8_0 MMQ 1.8%, KV fallback q8_0+q5_1 1.2% |
| d0 q8_0/q8_0 | 34.88 s | `Cijk` 63.8%, `dequantize_block_q6_K` 9.7%, convert 3.8%, flash 12.9%, Q8_0 MMQ 3.5%, KV q8_0 dequant 0.18% |

- **Q6_K prefill is dominated by dequant-to-F16 + hipBLAS, not MMQ.**
  `ggml_cuda_should_use_mmq` on RDNA3.5 returns `ne11 <= 256` for Q6_K
  (`ggml/src/ggml-cuda/mmq.cu:502`); at ub512, `ne11=512` selects the
  dequant + `Cijk` path. Static Q6_K MMQ is clean (211 VGPR, 0 spills).
- **Quick Phase-3 ub sweep (same binary, d0 pp2048, q8_0/q5_1, reps 3,
  order-interleaved 512/256/128/128/256/512):** ub512 **406.62 / 393.42 t/s**,
  ub256 **377.50 / 372.19 t/s**, ub128 **312.17 / 309.79 t/s**. Smaller
  ubatches are slower, so `-ub 256` (which crosses the Q6_K MMQ
  threshold) is not an easy win; a direct forced-MMQ/threshold probe at
  **ub512** is required before claiming/refuting the Q6_K path.
- **Native q8_0/q5_1 FA fallback cost is small at prefill:** KV dequant is
  0.3% d0 and 1.2% d16k, so the missing vec pair (`FATTN_VEC_CASES_ALL_D(Q8_0,Q5_1)`
  compiled out by `GGML_CUDA_FA_QUANTS`) is a **decode-depth** hypothesis, not
  a prefill win; decode remains untraced. D128 GQA6 prefill attention is the
  much larger Nanbeige share at depth (51.2%), with 70/18 spills in
  `<128,128,32,2>`; smaller ncols variants `<128,128,16,2>` (13 spills) and
  `<128,128,8,2>` (0 spills) exist, plus spill-free tile sibling.

## Phase 3 candidate ranking after runtime shares (2026-12-19; outcome 2026-12-19)

1. **CLOSED — Nanbeige D128 GQA6 prefill attention width (iter26).**
   `flash_attn_ext_f16<128,128,32,2>` was 51.2% d16k with 70/18 spills; the
   exact Stage-0 probe of already-compiled `<128,128,16,2>` / `<128,128,8,2>`
   MMA and dense tile was rejected: gate1 **1.249x slower**, gate2 **2.243x**,
   gate3 **1.872x** on D128 GQA6 q8_0 (F16 consistent). Spill removal on
   narrower widths does not pay; evidence `TUNING-EVIDENCE-iter26.md`. Do not
   reopen without a materially different mechanism.
2. **Nanbeige Q6_K dequant+hipBLAS vs forced MMQ at ub512 — CLOSED by iter27.**
   62.9% of d0 and ~40% of d16k (Cijk+dequant+convert); ub256/128 slower is
   not decisive with smaller ubatch. The generic env-gated threshold probe
   (`ne11=512` on RDNA3.5 Q6_K, default off) passed correctness and won gate/up
   (1.10x) but lost down (0.88x, 13.3% slower) in Stage-0 `MUL_MAT`, so a
   blanket forced-true threshold fails the dual-shape bar and is rejected
   (`TUNING-EVIDENCE-iter27.md`). Do not reopen without a new generic mechanism.
3. **Inkling — two independent high-priority items.**
   - `inkling-attn-indexed-spill`: indexed-bias D128 attention spill is 10.9%
     d0 / 30.2% d16k (actual kernel `<128,128,64,1,false,true>`, 90 spills,
     224 B private, 33.6k instr); test compiled `<128,128,32,1>` (29 spills) /
     `<128,128,16,1>` (4 spills) via generic dispatch probe.
   - `inkling-nvfp4-moe`: NVFP4 MoE MMQ is 51.9% d0 / 44.0% d16k (0 spills,
     2,180 instr, 96 `v_perm`, 6 WMMA); active kernel already fuses E2M1->int8
     LUT decode + int8 WMMA. Separate F16 dequant+hipBLAS ruled out on memory/
     traffic (full F16 ~40.8 GB > 22.35 GiB GTT; hundreds of GB per pp2048);
     requires prior-art/Stage-0 kernel probe, do not assume a large win.
4. **Groot/D256 — `wmma-d256-spill-probe`.** Groot D256 GQA8 is 20.7% of
   whole d16k trace, kernel `<256,256,8,8>` 273/10 spills; existing item now
   covers Groot/Qwen dense/Gemma SWA. All compiled D256 WMMA variants spill
   (149-480), so smaller ncols alone is unlikely to fix. Groot BF16 prefill
   conversion is negligible (0.07%/0.46%) but decode conversion is untraced
   (`groot-bf16-kv-decode-trace`); Groot Q6_K path remains baseline after the
   iter27 forced-MMQ reject.
5. **Gemma4-26B lower priority.** SWA D256 `flash_attn_ext_f16<256,256,32,2>`
   (270 spills) is ~8.7% d0 / ~7.4% whole d16k (covered by
   `wmma-d256-spill-probe`); global D512 tile dominates deep prefill (52.3%
   timed d16k) and is the closed D512 scalar tile route
   (`gemma-d512-tile`). Q4_0 MMQ is clean (66% d0, 37% d16k).
6. **Active/other open atomic items:** `nanbeige-q5-1-kv-decode` (next decode
   trace for mixed q8_0/q5_1 whole-cache F16 fallback; prefill only
   0.3%/1.2%) and `groot-bf16-kv-decode-trace` (decode conversion share),
   followed by `q4-mulmat-ubatch` (Gemma shallow prefill Q4_0 efficiency) and
   the serving/ISA/upstream backlog.

## Blocked / skipped items

- 10 host-only TUs had no `.hip_fatbin`/device kernels (listed above); this is
  expected for dispatch/empty TUs, not an extraction failure.
- 2,745 of 10,340 kernels are <=20-instruction stubs (mostly unselected
  MMQ/MMF/FA config rows, `has_fusion=true` MMQ on HIP, and unsupported FA
  shapes such as all D512 `flash_attn_ext_f16` instances, which are 8-instr
  stubs). They stay in `results.json` with `stub: true` and are excluded from
  comparisons.
- **Nanbeige mixed `q8_0/q5_1` KV was traced in Phase 2** after adding
  `run.py --ctk/--ctv`; prefill fallback dequant is only 0.3% d0 / 1.2% d16k.
  Decode-depth conversion was not traced yet.
- Inkling used q8_0 KV for the Phase-2 trace (chosen KV was not specified in
  config); F16 and Q8_0 static hypotheses were both included. Its GGUF
  tensor-type inventory (NVFP4/Q8_0/BF16, no Q4_K) is confirmed by the Phase-1
  header scan, and the actual prefill attention kernel is the MMA
  `flash_attn_ext_f16<128,128,64,1,...>` rather than the hypothesized tile.
- No source/patch edit was made in this Phase-1/2 pass; `run.py` mixed-KV and
  `trace_bins.py --no-bins` plumbing is the only harness change.
