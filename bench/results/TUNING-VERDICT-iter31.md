# TUNING-VERDICT — iter31

**Verdict: accept (probe build/static review only; final Stage-0b outcome: REJECT / no-ship)**

## Review scope and result

Reviewed `/var/home/fine/llama-swap/bench/direct/src/llama-iter31` (branch
`iter31-q4-dense-grid`, base `d830ee1d3`), `bench/results/TUNING-PLAN-iter31.md`,
the two-file diff (`ggml/src/ggml-cuda/mmq.cuh`,
`tests/test-backend-ops/gemm.cpp`), the static/object proofs, and the
completed controlled `-fmacro-prefix-map` evidence.

The only blocking finding from the first review was the missing controlled
off-path proof. That proof has now run successfully:

- `/tmp/opencode/iter31-remap-run.py`: rc=0, 82/82 remapped baseline-source
  objects compiled (`fails=0`) under `/tmp/opencode/iter31-remap/obj`.
- `/tmp/opencode/iter31-remap-compare.py`: rc=0
  (`raw_device_.text_match_after_path_remap=81/82`,
  `existing_func_diffs_or_missing=0`).
- `/tmp/opencode/iter31-remap/results.tsv`: all 81 non-`mmq-instance-q4_0`
  objects are `PASS` with byte-identical raw device `.text` SHA-256 after path
  remap; `template-instances/mmq-instance-q4_0.cu.o` is `COMMON_FUNCS_OK`
  (`candidate_funcs=132`, `remap_funcs=131`, `common=131`,
  `existing_missing=[]`, `existing_diffs=0`; only extra symbol is
  `_ZL24mul_mat_q_dense_rowinner...`), with zero `FAIL`/`MISSING` rows.
- The q4_0 raw `.text` size delta (`991396` vs `975012` bytes) is explained by
  the single added `mul_mat_q_dense_rowinner` kernel; all 131 existing
  functions match exactly after path remap.

Combined with `/tmp/opencode/iter31-objcmp.txt`:

- object set unchanged `174/174`, no added/removed objects;
- existing device kernel metadata diffs `0`, removed kernel metadata `0`;
- only added metadata/symbol is the scoped
  `mul_mat_q_dense_rowinner<Q4_0,128,false,Q8,false>` in
  `template-instances/mmq-instance-q4_0.cu.o` (plus its `.kd` symbol);
- target kernel metadata matches baseline: 229 VGPR / 40 SGPR / 0 spills /
  0 private / 2483 static instructions;
- existing device function disassembly has `non_path_disasm_diffs=0`;
- outer host `.text` diff is limited to the q4_0 instance (expected host
  dispatch code for the new gate; no other objects, including `mmq.cu.o`,
  changed).

No source edits were introduced by the proof run: `/tmp/opencode/iter31-remap-run.py`
and `iter31-remap-compare.py` write only under `/tmp/opencode/iter31-remap/`;
the worktree diff remains the previously reviewed `mmq.cuh`/`gemm.cpp` change.
Probe binaries are unchanged: `test-backend-ops`
`f44e51d3f556e441cd0d27929986304a295c08994e845aba5fbca8422c7550a9`,
`llama-server`
`901c7f196e434050dbd9ec5248236cdf833be539cdeb01a03f489231b1ca1329`,
`llama-perplexity`
`452ccc7e4e57ddd6ef5c2c6efbe4b9c5b620e092ee1a83e8f5b123d4c48118ec`,
`llama-bench`
`1e4df9d4416e3ff61a39e4386e30199acc3cd1f34b2ca96f510e33d97a3f9c90`,
`libggml-hip.so.1.3.0`
`d808ecc0d6bd8d37732a7a22c5b1031776b4c57de2c9e471b9bf3faeb38a6adf`,
`libggml-vulkan.so.1.3.0`
`25dff31e4d2e9eaa52836e11edfc8b6ef99ef94f42d0c422bb81563bd9f67e7b`.
Build rc=0, 174 objects, version `d830ee1d3`.

## Code/contract checks (accepted)

- **Gate-on grid mapping:** `mmq.cuh:1386-1387` swaps `jt/it` only; eligible
  launches pass `ids_dst == nullptr`, so `jt = blockIdx.y`, `it = blockIdx.x`;
  launch grid is `dim3(nti, args.ntj, ntzw)` at `mmq.cuh:1631`, matching
  baseline dense `dim3(args.ntj, nti, ntzw)` at `:1072`. `args.ntj <= 65535`
  assert at `:1620` covers `gridDim.y`. No arithmetic/tile/order change; no
  stream-K/fixup path entered (`!config.stream_k`, `!has_fusion`, fallback
  false). Non-eligible calls remain on baseline.
- **Eligibility:** `mmq.cuh:1085`/`:1616-1619` restrict to `GGML_USE_HIP`,
  `GGML_TYPE_Q4_0`, `J == 128`, `!fallback`, `!has_fusion`,
  `args.ids_dst == nullptr`, `!config.stream_k`, `GGML_CUDA_CC_IS_RDNA3_5(cc)`.
  No model/layer/shape constants. MoE, Q8_0, Q4_K, fallback, other J/type
  unaffected.
- **Env gate:** `mmq.cuh:1596-1608` is cached host-only, default
  unset/empty/`0` off, `1` on, invalid warns once via function-local static
  and behaves off. Only the q4_0 instance calls it in this build (outer
  `.text` of other instances unchanged), so warn-once holds for this binary.
- **Test fixture:** `tests/test-backend-ops/gemm.cpp:244-253` appends
  regex-safe `,iter31_tag=<tag>`; default fields match plan (`bs={1,1},
  nr={1,1}, per={0,1,2,3}, ...`). Eval siblings at `:1972-1978`
  (`m=128/129`, `k=256`, `n=256..2048`, plus `m=64,n=256,k=256`); perf shapes
  at `:2075-2088` (`m=10240,k=2560`; `m=2560,k=10240`; `m=4096,k=2560`;
  `n=256/512/1024/2048`). Existing tests untouched. `run.py op` passes
  `--case` as `-p` regex and filters printed `MUL_MAT(` rows by literal tag
  (`bench/run.py:919-956`), so the fixture filters work.
- **Static proof:** accepted as complete; no unresolved off-path
  codegen/symbol difference.

## Non-blocking retained notes

- `mmq.cuh:1620`: `GGML_ASSERT(args.ntj <= 65535)` is plan-conforming, but
  under gate-on could abort in the hypothetical `ntj > 65535` case where
  baseline dense would have run; optional hardening is to make that an
  eligibility decline rather than assert. Not reachable by the probe matrix.
- `mmq.cuh:1596-1608`: `static inline` parser state is per-TU; currently only
  q4_0 TU calls it, so once-per-process warning is satisfied; if dispatch is
  later moved to multiple TUs, use an out-of-line definition.
- `mmq.cuh:1316-1593`: duplicated kernel copy is probe-only and preserves
  baseline symbols/codegen; do not carry the duplication into a production
  patch without a shared/template implementation.
- `bench/results/TUNING-PLAN-iter31.md:74`: fallback wording says divisible by
  64; actual `ggml_cuda_mmq_needs_fallback()` is `nrows_x % 128 != 0`
  (`ggml/m.cuh:41-43`). E4B shapes are divisible by 128, so the plan
  conclusion is unaffected; `m=64` eval sibling is a fallback=true case, not
  gate-on.
- Tester command tag mapping must use actual fixture tags, not the plan's
  placeholder `<N>`:
  - `m=10240,k=2560`: `--case iter31_tag=ffnup_n<N>`
  - `m=2560,k=10240`: `--case iter31_tag=ffndown_n<N>`
  - `m=4096,k=2560`: `--case iter31_tag=attnq_n<N>`

## Tester preconditions (accept -> test)

1. **One GPU owner:** tester subagent alone; use `bench/run.py` only; verify no
   busy llama/rocm processes and `tuned-adm active` = `gpu-first`
   (`platform_profile=performance`), maintain `MemoryMax=27G`/`MemorySwapMax=0`,
   no concurrent build/compiler/quantizer/CPU-heavy job. Do not use
   `BENCH_ALLOW_BUSY`. Probe binary: `/tmp/opencode/iter31-dist/bin` (or the
   packaged tree's `test-backend-ops`, `llama-perplexity`, `llama-bench`); keep
   `/var/home/fine/gitclones/llama-cpp-860M/build-igpu/bin` untouched.
2. **Stage-0a first (D1/D2 gate; no GPU arm yet beyond baseline/gate0):**
   shapes above, `n=256,512,1024,2048`, interleaved order
   `256,512,1024,2048,2048,1024,512,256`. Use unique run tags including
   cycle/order (e.g. `iter31-s0a-<shape>-n<N>-o<K>-c<cycle>`) so `run.py` logs
   are not overwritten. Command pattern:

   ```bash
   bench/run.py op "iter31-s0a-ffnup-n256-o2560-c0" \
     "/tmp/opencode/iter31-dist/bin/test-backend-ops" MUL_MAT --dev ROCm0 \
     --case "iter31_tag=ffnup_n256" \
     --env GGML_CUDA_MMVQ_FQ=2 --env LLAMA_IDX_K_RAW=1
   ```

   Ensure `GGML_CUDA_MMQ_RDNA35_DENSE_ROWINNER` is unset or `0` for Stage-0a.
   Repeat for `ffnup` (`m=10240,k=2560`), `ffndown` (`m=2560,k=10240`),
   `attnq` (`m=4096,k=2560`) and all `n`. Verify exactly one `MUL_MAT(...)` row
   and record `us/run`, TFLOPS, per-token `us/N`, grid `ntj/nti`. Apply plan
   D1/D2 rule (`TUNING-PLAN-iter31.md:258-278`): D2 => stop, no production
   patch, record falsification/re-rank; D1 => proceed to Stage-0b.
3. **Stage-0b (only after D1):** same shapes/N, same binary, gate env
   `GGML_CUDA_MMQ_RDNA35_DENSE_ROWINNER=0/1`, interleaved arms `0,1,1,0` per
   shape/N (add reversed cycle if near bar or drift >1%), run tags
   `iter31-s0b-<shape>-n<N>-o<K>-g<g>-c<cycle>`, case tags same. Stop gate per
   plan (`:455-465`): require gate1 >=1.03x at n=512 both FFN shapes both
   directions (or paired mean CI condition), n=256 no >1% regression,
   n=2048/n=256 penalty <=1% (or gate1 >=1.05x at n=2048 both directions),
   attnq no >1% regression.
4. **Tier 1 correctness (probe binary; gate0/1 identical pass counts):**
   `--test --case "type_a=q4_0"`; targeted eval siblings
   `iter31_tag=eval_m128_n<N>`, `iter31_tag=eval_m129_n<N>`,
   `iter31_tag=eval_m64_n256`; Q8_0/Q4_K/MUL_MAT_ID controls; invalid values
   `-1`,`999`,`abc` warn once and behave off. Record exact pass counts and
   warning counts. Do not treat a missing/zero match as a pass.
5. **Tier 3 quality (only after Stage-0b passes):** use exact plan commands at
   `TUNING-PLAN-iter31.md:475-509` with `--ctk q8_0 --ctv q8_0`, gate
   base/test envs, `-c512 --chunks4 --batch512 --ub512`, `-c1536`, `-c4096`,
   plus same-binary `kld-null` control and E4B
   `ppl --ctx 4096 --chunks 1 --ub 1`; require control floor (mean KLD
   0.000000, max <= ~4.3e-5, top-p 100%, identical PPL). Any drift rejects.
6. **Tier 4 e2e/trace (only after Tier 3):** `GEM` model override, q8_0 KV,
   shipped gates, gate0/1 arms with order-reversed `bench/run.py b abs` at
   `pp2048` depths 0/16384/65536, `--pp 2048 --tg 0 --batch 2048 --ub 512 -r 5`;
   decode guard `tg128`; mechanism trace `run.py p` per plan. Record full
   binary SHA, raw tag manifest, sclk max/mean, and failed/invalid runs rather
   than retrying silently.
7. **Acceptance:** apply plan's Accept criteria (`:534-588`): Stage-0a D2
   falsifies/no source; Stage-0b op gate >=1.03x at n=512 + penalty reduction;
   quality control floor; e2e +2.0% d0 / >=-1.0% at 16K/64K / tg128 >=-1.0%;
   generic/off-path/static contract now satisfied. If accepted, planner
   proceeds to position-7 patch/manifest and doc updates; if Stage-0a D2 or
   Stage-0b fails, reject/no-ship per plan and re-rank.

**Next target:** tester runs Stage-0a with the corrected case-tag mapping and
cycle-tagged run tags; planner interprets D1/D2. If D2, record falsification
and re-rank per plan; if D1, run Stage-0b.


## Final disposition (2026-12-20)

Reviewer accepted only the probe build/static off-path contract. The subsequent
Stage-0a Tier-1 correctness passed (33 invocations), but Stage-0b dense
row-innermost A/B failed the pre-registered stop gate: N=512 ffnup 1.0012×
(flat), ffndown 0.9938× (slower); N=256 regressed on both FFN shapes
(−1.69 %/−1.31 %) and attnq guard (−2.42 %); only ffnup N=2048 improved
(1.0497×), ffndown N=2048 1.0082× with +1.50 % per-token penalty. **Final
outcome: REJECT / no production patch, no KLD/PPL/e2e/trace.** See
`bench/results/Q4_0-MMQ-UBATCH-2026-12-20.md`,
`bench/results/TUNING-PLAN-iter31.md` §Stage-0b and
`bench/results/TUNING-EVIDENCE-iter31.md`. Probe worktree/branch and
build/dist were deleted; baseline `d830ee1d3`/binaries unchanged; raw runs
`iter31-*` retained. Large remap/object scratch was removed; small
`/tmp/opencode/iter31-remap/results.tsv` and `iter31-objcmp.txt` kept.
