# TUNING-VERDICT-iter3 — LIGHTNING_INDEXER BT=32 second tile

**Verdict: ACCEPT** (code + plan). One test-coverage gap must be closed by the
tester before the evidence is complete; it does not require a code change.
Routing: **review -> test**.

- Plan: `results/TUNING-PLAN-iter3.md`
- Diff: `results/vk-tune3-bt32.diff` (98 lines, 4 files; byte-identical to the
  uncommitted worktree diff, verified with `git diff` + `diff -u`)
- Implementer evidence: `results/tuning-test-impl-iter3.txt`
- Worktree: `src/llama-vk-tune`, base `origin/vk-tune` `7fa02a801`; the four
  touched files are identical to the plan's base `66a923970`
  (`git diff 66a923970 HEAD -- <4 files>` is empty)
- Review is read-only: no source edit, no rebuild, no server/bench/KLD, no GPU.

---

## Findings

| # | severity | finding |
|---|---|---|
| F1 | **info — verified** | Pipeline selection validates the K type first; the bt32 array is initialised for exactly the supported list. |
| F2 | **info — verified** | Pipeline lifetime: created through `ggml_vk_create_pipeline`, registered in `all_pipelines`, owned by the device; no leak, no post-destroy selection. |
| F3 | **info — verified** | Tail bounds for `n_tokens % 32 != 0` are correct: q/w/m/k reads and dst/mask writes are all guarded; every `q_tile` row is written (zeroed) before use. |
| F4 | **info — verified** | Static LDS at BT=32 is **25,280 B = 24.69 KiB**, not 24.6 KiB: the plan omits the 64-byte `kvalues_iq4nl` table that is present in both variants. Occupancy is still **5 WGs/WGP** (BT=8: 19,040 B, 6 WGs/WGP). |
| F5 | **info — verified** | Numerics are inert: per-`(key,token)` operand set, accumulation order, mask add and weight multiply are unchanged. The BT=8 SPIR-V is **byte-identical** to the keeper build. |
| F6 | **info — verified** | Decode (`n_tokens < 32`) selects the same BT=8 pipeline module, name and spec constants as before. |
| F7 | **medium — coverage gap** | The 264 `test-backend-ops` cases exercise BT=32 only with full token tiles (`nb` = 32 and 512) and BT=8 with `nb` = 1. **No `n_tokens` that is not a multiple of 32 is exercised on the BT=32 partial tile** (`nb` 33/40/63/100 …). The plan's criterion-7 parenthetical is also wrong: `kv=1088, nb=1024` exist only in the *perf* matrix, not in the `test` matrix. |
| F8 | **low — plan/rubric hygiene** | Plan §5 Stage 1 has a malformed command block (stray assignment line, `TEST_BIN=$TEST_BIN` prefix), and criterion 2 needs the perf case run on **both** binaries, which the runbook does not do (it runs only `test -o $OP`). |
| F9 | **info** | Accept criteria are measurable and, with the tester additions below, sufficient. Criterion 1's "median of 10" is really block-total/10 (the perf logger aggregates the 10 indexer calls per block); the number is still measurable and comparable. |

No blocker or major code defect. No reject condition (no missed bound, no
numerics change).

---

## Evidence by checklist item

### 1. Pipeline selection and the supported-type list

- `ggml_vk_op_get_pipeline` is called first (`ggml-vulkan.cpp:12302`); its
  `LIGHTNING_INDEXER` case returns a pipeline only when the **K** type is in the
  list, else `nullptr` (`ggml-vulkan.cpp:11126-11131`). `GGML_ASSERT` is always
  live (`ggml.h:115`, not compiled out in Release), so an unsupported type
  aborts before the array index.
- The same list initialises both arrays: creation loops over
  `lightning_indexer_k_types` and creates the BT=8 and BT=32 pipeline for each
  (`ggml-vulkan.cpp:4450-4455`). The list is 9 types (`ggml-vulkan-types.h:727-737`),
  exactly what `ggml_vk_lightning_indexer_k_type_supported()` tests
  (`ggml-vulkan.cpp:155-156`) and what `supports_op` requires
  (`ggml-vulkan.cpp:18622-18630`).
- `k->type` is the same object the pipeline query validated (`src1` = `k`,
  `ggml-vulkan.cpp:10679`, call at `12302`). No unsupported type can index
  `pipeline_lightning_indexer_f32_bt32` uninitialised.
- Note: the array is `[GGML_TYPE_COUNT]`, matching the existing BT=8 array; only
  the 9 supported entries are ever written or read.

### 2. Pipeline lifetime

- Created via `ggml_vk_create_pipeline`, which registers the pipeline in
  `device->all_pipelines` on successful compile (`ggml-vulkan.cpp:876-881`;
  `all_pipelines` is a vector of `vk_pipeline_ref` = `weak_ptr`,
  `ggml-vulkan-types.h:287,1103`); the device member array holds the strong ref.
- Teardown walks `all_pipelines`, locks the weak refs, and destroys the Vulkan
  objects (`ggml-vulkan.cpp:19213-19221`). The new array cannot outlive the
  device, and dispatch cannot run after the device destructor.
- Descriptor sets are requested **after** the override
  (`ggml-vulkan.cpp:12308`), so the BT=32 pipeline is the one compiled/allocated
  on first use.
- Cache and descriptor pooling is generic (same layout, 5 bindings, same
  60-byte push-constant block). The shader does not use 64-bit indexing
  (`ggml_vk_get_64b_indexing_pipeline` has no LIGHTNING_INDEXER call site), so
  the base element is the one the dispatcher must use.

### 3. Tail correctness (`n_tokens` not a multiple of 32)

Read against `lightning_indexer.comp` (worktree):

- `t0 = gl_WorkGroupID.y * BT`; grid y = `CEIL_DIV(n_tokens, bt)`
  (`ggml-vulkan.cpp:12311`). With BT=32 the last tile holds 1..31 valid tokens.
- **k**: `if (ik0 + r < n_kv)` else `vec4(0.0)` (`.comp:84-105`) — no OOB K read;
  rows past `n_kv` are zero, and `kl`/`tl` cover each key row exactly
  (`kl = tid % 64`, `tl = tid / 64`).
- **q**: the staging loop writes **all** `BT*HEAD_SIZE/4` elements every head;
  `v = vec4(0.0)` then `if (t < n_tokens)` before any `q[...]` read
  (`.comp:119-130`). No row of `q_tile` is left uninitialised, and no OOB `q`
  read.
- **w**: `if (tid < BT)` with `t < n_tokens ? weights[...] : 0.0`
  (`.comp:132-135`) — no OOB `w` read.
- **dot**: index `tl + j*TS`, `tl in [0,3]`, `j in [0,TPI)`, `TPI = BT/TS = 8`,
  so indices cover `[0,31]` exactly; each token is owned by exactly one thread.
- **store**: `t = t0 + tl + j*TS` and `if (t < n_tokens)` around both the
  `mask[...]` read and the `dst[...]` write; `if (ik >= n_kv) return;` first
  (`.comp:157-168`). No OOB mask read / dst write.
- `BT % TS == 0` is enforced at compile time (`#if (BT % TS) != 0 #error`,
  `.comp:32-34`); 32 % 4 == 0.
- `BT=32` is only chosen for `n_tokens >= 32`, so the BT=32 partial tile can
  never be empty.

A failed tail guard would be confined to out-of-range token lanes (their scores
are never stored), so the risk is an OOB fault/corruption, not a silent numeric
change. The guards above are present and correct by inspection.

### 4. Occupancy / LDS

Static Workgroup allocations parsed from the built SPIR-V (both modules, and
cross-checked in the C++ embedded array):

| variant | k_tile | q_tile | w_tile | `kvalues_iq4nl[16]` | total | 128 KiB/WGP |
|---|---:|---:|---:|---:|---:|---:|
| BT=8 | 64·33·8 = 16,896 | 8·32·8 = 2,048 | 8·4 = 32 | 64 | **19,040 B** | floor(131072/19040) = **6** |
| BT=32 | 16,896 | 32·32·8 = 8,192 | 32·4 = 128 | 64 | **25,280 B** | floor(131072/25280) = **5** |

- This confirms the plan's 5 WGs/WGP result, but the exact figure is
  24.6875 KiB, not 24.6 KiB: the plan's 25,216 B omitted the 64-byte
  `shared FLOAT_TYPE kvalues_iq4nl[16]` that `types.glsl` adds to **both**
  variants (it is in the BT=8 SPIR-V too, so it does not change the comparison).
- The 4-WG boundary is 26,214 B, i.e. **934 B of headroom**. If a later change
  adds any shared array, or if a driver rounds LDS allocation by >=2 KiB,
  occupancy drops to 4. Not the case here.
- No hidden LDS from spec constants or push constants: `FaTypeK`/`FaBlockBytesK`
  are scalar spec constants (`constant_id 0/1`), `BT` is a compile-time define
  (not a spec constant), and the push block is 15 uints = 60 B in the pipeline
  layout, not LDS.
- 25,280 B is below the Vulkan guaranteed 32 KiB `maxComputeSharedMemorySize`,
  so both variants are portable to any conformant device (the plan's BT=64 idea,
  33,600 B = 32.8 KiB, would not be — it would need a device-limit check).
- Wave-slot math is unchanged (256 threads = 4 wave64 per WG; LDS is the binder).

**Not verified:** actual VGPR count / achieved occupancy at runtime. No RGP/umr
(no host root), so the +TPI=8 register growth is inferred, not measured. This is
exactly what criterion 1 measures.

### 5. Numerics

For a given `(key, token)` the sequence is unchanged: `for h` outer, then
`for c4 = 0..31: qk += dot(k_tile[kl][c4], q_tile[token][c4])`, then
`score += max(qk,0) * w_tile[token]`, then one mask add at store. BT changes
only **which lane owns which token**: token offsets are `tl + j*TS`, and a
token's lane/`j` assignment differs between BT=8 and BT=32, but the operands and
the per-token accumulation order do not. Each token's score is one independent
thread-local scalar chain, so no cross-token reduction is created or reordered.
K is still staged to f16 (`f16vec4(v)`) identically; the `FaTypeK` dequant path
is per-key and BT-independent; the mask add and weight multiply are unchanged.

Structural confirmation: the base shader already had `q_tile[BT]`, `w_tile[BT]`,
`t0 = WGID.y * BT` and the `tl + j*TS` mapping (`git show HEAD:...comp:57-58,
63,110-124`); the diff only makes `BT` overridable. The BT=8 SPIR-V produced by
this build is **byte-identical** to the keeper build:

```
fea07bea2367b94042ad87aef1e9aae45e90a8fa1aaee2bdd8551b83a9e78fba  keeper/…/lightning_indexer_f32.spv
fea07bea2367b94042ad87aef1e9aae45e90a8fa1aaee2bdd8551b83a9e78fba  vk-tune/…/lightning_indexer_f32.spv   (cmp: identical)
```

Therefore the KLD gate must be control-identical (mean 0). Any mean > 1e-6 is a
reject-level numerics defect.

### 6. Decode path

`n_tokens >= 32 ? 32u : 8u` (`ggml-vulkan.cpp:12300`). Decode (`n_tokens` = 1)
takes the `bt == 8` branch, which leaves `pipeline` as the
`ggml_vk_op_get_pipeline` result — the original
`pipeline_lightning_indexer_f32[k->type]` (`ggml-vulkan.cpp:11129`). Name
`lightning_indexer_<type>_k_f32`, spec constants `{k_type, fa_block_bytes}`,
module `lightning_indexer_f32_data` — all unchanged, and the module is
byte-identical to the keeper. Nothing in decode can reach BT=32.

### 7. Test coverage (the one gap)

Matrix source: `tests/test-backend-ops.cpp:16741-16758`; perf-only cases at
`16813-16815` are **not** in `test` mode.

- Generic loop: `kv=256` × `bs {1,512}` × `nh {4,16,32,64}` ×
  `(ns,nm) {(1,1),(4,4),(4,1)}` × 10 `type_K` = 240; the 24 `F8_E4M3` cases are
  skipped (not a Vulkan-supported K type, `ggml-vulkan-types.h:727-737`) → **216**.
  - `nb=1` → 108 cases → **BT=8**, `n_tokens=1` (a BT=8 tail: 7 of 8 lanes idle).
  - `nb=512` → 108 cases → **BT=32**, 16 full tiles.
- Key-edge loop: `kv {1,7,8,63,64,65}` × 8 `type_K` × `bs=32` → 48 cases →
  **BT=32**, exactly one full token tile, partial **key** tile.
- 216 + 48 = **264**, matching `results/tuning-test-impl-iter3.txt:7`
  (`264/264`). So **156 BT=32 / 108 BT=8**.
- BT=32 partial **token** tiles: **none**. `nb` is 32 or 512 in every BT=32 case.
  The `t < n_tokens` guards on the BT=32 path are therefore untested by the
  harness (a BT=8 tail at `nb=1` only proves the unchanged BT=8 path).
- TOP_K 534/534 and TOP_K_MASK 38/38 pass (`tuning-test-impl-iter3.txt:12-24`),
  so criterion 8 is already evidenced for the current binary (sha256
  `44dd5d1eecfb9f9e`, which matches the binary in `build/bin`).

The plan's criterion 7 description (`nb 1/512/1024`, `kv 1088`) conflates the
`test` and `perf` matrices; the actual test matrix is `nb {1,32,512}`,
`kv {1,7,8,63,64,65,256}`. That is not a code defect, but the planner should
correct it when reading the evidence.

### 8. Diff hygiene

- 4 files, 29 insertions / 7 deletions; matches the worktree exactly.
- No device name, model name, CU count or layer count; the only key is
  `n_tokens >= 32` (a shape).
- No arithmetic edits, no changes to the head/c4 loops, the mask add, the weight
  multiply, or the store expression.
- `ggml_pipeline_request_descriptor_sets` was correctly moved below the
  override; this is necessary and is the only behavioural ordering change on the
  host side.
- Comments are accurate: the `#ifndef BT` comment ("both variants share the same
  per-key-per-token accumulation order"), the dispatch comment (BT selection),
  and the generator comment (BT is a define because it sizes the shared arrays).
- `merge_maps` copies its first argument (`vulkan-shaders-gen.cpp:433-436`), so
  adding `BT=32` cannot mutate `li_dict` or leak into the BT=8 module; the
  `#ifndef BT` in the shader is the intended guard.

### 9. Accept criteria

Measurable and sufficient, with two fixes:

1. `LIGHTNING_INDEXER` per-call time in the deepest 64K block, >=30% below base
   — measurable from the `GGML_VK_PERF_LOGGER` profile; authoritative. (It is
   block-total/10 calls, not a median of 10 individual calls; relabel it.)
2. `test-backend-ops perf` >=25% lower — measurable, **but the plan only runs
   the probe on the base binary**. The test-side run is missing (see additions).
3. End-to-end 64K >= +2.5% — measurable; the runbook is base-then-test
   back-to-back (allowed by AGENTS rule 4), no same-binary control arm, so
   criterion 1 stays authoritative.
4. 128K >= the 64K delta — measurable, but ">= the delta" is within noise;
   treat as a direction check.
5. Decode within ±1.0% — reasonable and now provable (byte-identical SPIR-V).
6. KLD control-identical — measurable and the correct gate.
7. `test-backend-ops test` 100% — measurable; the coverage description is wrong
   (F7) and the BT=32 tail is missing (F7).
8. TOP_K / TOP_K_MASK 100% — measurable (already evidenced by the implementer).
9. Generic diff — verified.

The plan's fail-fast (criterion 1 < 15% → implement -> plan) is correct.

---

## Tester additions (must run; no code change)

The mandatory runbook is unchanged:

```bash
BASE_BIN=/var/home/fine/llama-swap/bench/direct/src/llama-keeper-f7/build-keeper/bin/llama-server \
TEST_BIN=/var/home/fine/llama-swap/bench/direct/src/llama-vk-tune/build/bin/llama-server \
TAG=iter3 DEEP=1 OP=LIGHTNING_INDEXER \
bash /var/home/fine/llama-swap/bench/direct/run_tuning_evidence.sh
```

Add these three arms to the same evidence log:

1. **BT=32 partial-token-tile numerics (closes F7).** Run KLD with a context
   whose *last ubatch* is >= 32 and not a multiple of 32, and whose pooled KV is
   large enough that `top_k=512` is not clamped:
   `2148 = 4*512 + 100` → last ubatch 100 tokens → BT=32 tile with 4 valid
   tokens; pooled `n_kv = 2148/4 = 537 >= 512`.

   ```bash
   bash /var/home/fine/llama-swap/bench/direct/kld_upstream.sh \
     --base /var/home/fine/llama-swap/bench/direct/src/llama-keeper-f7/build-keeper/bin/llama-perplexity \
     --test /var/home/fine/llama-swap/bench/direct/src/llama-vk-tune/build/bin/llama-perplexity \
     --tag ev-iter3-tail --ctx 2148 --chunks 4 --force
   ```

   Record the summary lines. Expect control-identical: mean 0 (<=1e-6),
   max <=4.3e-5, top-p 100%. A nonzero mean here is a numerics reject.
   (The standard `--ctx 512` KLD cannot cover this: 512 is 16 full tiles.)

2. **Criterion 2 on both binaries.** Run the stage-0 perf case on the keeper and
   the tune `test-backend-ops`, three runs each, and record `us/run` + GFLOPS:

   ```bash
   for BIN in /var/home/fine/llama-swap/bench/direct/src/llama-keeper-f7/build-keeper/bin/test-backend-ops \
              /var/home/fine/llama-swap/bench/direct/src/llama-vk-tune/build/bin/test-backend-ops; do
     for i in 1 2 3; do
       "$BIN" perf -o LIGHTNING_INDEXER \
         -p 'hsk=128,nh=4,kv=1088,nb=1024,ns=1,nm=1,type_K=f32' -b Vulkan0
     done
   done | tee -a /var/home/fine/llama-swap/bench/direct/results/tuning-probe-iter3.log
   ```

3. **Re-run the regression guards** (cheap; the implementer already passed them,
   but the evidence log should be self-contained):

   ```bash
   /var/home/fine/llama-swap/bench/direct/src/llama-vk-tune/build/bin/test-backend-ops test -o TOP_K
   /var/home/fine/llama-swap/bench/direct/src/llama-vk-tune/build/bin/test-backend-ops test -o TOP_K_MASK
   ```

If the orchestrator will not run addition 1, this verdict converts to
**REVISE -> implementer** with one concrete ask: add `nb = 33` and `nb = 63`
(at `hsk=128, nh=4, kv in {256,1088}, ns=1, type_K in {f32, q8_0}`) to
`make_test_cases()` in `tests/test-backend-ops.cpp`, rebuild, and rerun; the
kernel itself needs no change.

---

## Routing

- **ACCEPT -> tester** with the three additions above.
- Tell the planner when reading the evidence:
  - the 264-case matrix does not contain a BT=32 partial token tile (F7);
  - criterion 7's `nb 1/512/1024`, `kv 1088` description is the perf matrix,
    not the test matrix;
  - the C++ test-side perf run for criterion 2 was added here.
- **Not a reject:** no LDS bound is violated, no arithmetic changed, the BT=8
  module is byte-identical, and the change is generic (keyed only on `n_tokens`).
- **Residual risks for the planner (not this diff):** (a) 25,280 B leaves only
  934 B before the 5->4 WG boundary; (b) actual VGPR/occupancy is unmeasured
  (no RGP/umr) — criterion 1 is the test; (c) the plan's BT=64 note would exceed
  the 32 KiB guaranteed shared-memory limit and needs a device check if pursued.
