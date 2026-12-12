# TUNING-VERDICT-iter4 — FA prefill: gather the quantized KV directly

**Final verdict: ACCEPT** (updated diff, +85/-43, 2 files). Routing:
**review -> test**, with the mandatory tester additions in §4 (the deep q8_0
KLD especially). The first-review REVISE (B1 mis-route) is fixed; the structural
predicate now makes the scratch decision coextensive with the sparse gather.
No code change remains.

- Plan: `results/TUNING-PLAN-iter4.md`
- Diff: uncommitted worktree `src/llama-tune4`, branch `vk/tune4`, base `igpu`
  `63dea6ee9`; `ggml/src/ggml-vulkan/ggml-vulkan.cpp` and
  `tests/test-backend-ops.cpp` only. No shader, `ggml-vulkan-types.h`, tuning
  table or new env knob.
- Implementer evidence: build rc 0; `test -o FLASH_ATTN_EXT` 6159/6159 per
  backend, 2 backends (was 6157 before; +q4_0 and +window case). Target state:
  FA_COOPMAT1, Br=16/Bc=64/row_split=4, k/v=Q8_0, use_dequant_kv=0, sparse=1.
  Window state: use_dequant_kv=1, k/v=F16, hint=0, sparse_prefill=0,
  use_sparse=0, tile Br=64/Bc=16 (flip). Q4_0 state not reported separately (see
  §3).
- Review is read-only: no source edit, no rebuild, no bench/KLD, no commit, no
  GPU. Line numbers are `src/llama-tune4` as reviewed.

---

## 1. Re-review: the first-review findings

| # | first-review issue | status in the updated diff |
|---|---|---|
| B1 | scratch dropped for ops that never take the sparse path (ratio-2 window, CM2, retune preconditions) | **fixed.** `sparse_prefill_hint` now uses the sparse-gate ratio (default 6, same env) and the full shape gate (`:9700-9703`); `sparse_quant_prefill` proves the raw-type gather before the scratch is dropped (`:9792-9802`); `use_dequant_kv = !sparse_quant_prefill && <old gates>` (`:9803-9814`). The 8K window (KV=8704, hint 2051: 4102 <= 8704 < 12306) is back on the baseline dense+scratch+flip selection. |
| S1 | widened type gate with only a q8_0 test | **fixed.** Q4_0 sparse-direct case added (`tests:16122-16123`); nibble block bytes (18) now covered. |
| S2 | type check outside `use_dequant_kv`; duplicate list | **fixed for the invariant.** `fa_kv_dequant_ok` is local and inside the predicate (`:9763-9775`, `:9793`); an unsupported type cannot clear the scratch. The list is still duplicated with `supports_op` (`:18130-18148`) — maintainability note only. |
| S3 | `min_ratio` keyed on the loose hint | **fixed.** Now `(kv_f16 || sparse_quant_prefill)` (`:9852-9853`). See §2: it is load-bearing at 16K, not dead. |
| S4 | mixed/BF16 newly admitted to the prefill gather | **fixed.** `k->type == v->type` and `fa_kv_dequant_ok(k->type)` (`:9793`) confine the takeover to same-type quant; F16/BF16/mixed fall to the old gates (verified in §2). |
| — | coverage for the 2x..6x window | **added** (`tests:16124-16125`), and the reported state confirms the scratch is kept. |

No blocking or should-fix item remains in the diff.

## 2. The re-review questions

### 2a. Does `sparse_quant_prefill` imply `sparse_prefill && use_sparse`? **Yes, exactly.**

The probe/retune are not approximations; they are the same calls the final code
makes:

- `probe` (`:9795`) = `get_fa_tuning_params(HSK, HSV, 32, KV, nek2, k->type,
  v->type, f32acc, qk_ratio, false)`. The final N=32 tuning (`:9823`) is called
  with the identical arguments once `use_dequant_kv` is false (`k_type_eff ==
  k->type`, `use_kv_rows == false` because `sparse_prefill_hint` requires
  `!kv_rows`). So `probe == tuning_params` and
  `group == fa_gqa_group(tuning_params)` (`:9778-9788`, `:9825`).
- `retune` (`:9799`) = the final retune call (`:9835`) with
  `n_rows = group`, raw type, `use_kv_rows = false`. Identical arguments.
  Therefore `group <= retune.block_rows` (`:9800`) is exactly the final
  `gqa_group <= tuning_params.block_rows` acceptance (`:9837`), not a
  conservative stand-in. Note the final retune uses `n_rows = gqa_group` (which
  is `group`), not `N`; the `N`-row retune (`:9845`) only runs when
  `gqa_ratio == 1`, which cannot happen here. `n_rows=32` and `group<=32` both
  get `coopmat1.block_rows=16` (doubling needs n_rows>=64) and the same CM1
  shmem decision, so the probe/retune path cannot differ from the final path
  either.
- The final retune is entered: `sparse_prefill = sparse_quant_prefill` is true,
  and `group>1`, `qk_ratio*nek2==neq2`, `nek2==nev2`, `nem2<=1` were all
  checked (`:9797-9798`); so `gqa_ratio = group > 1` and `N = group`.
- `use_sparse` (`:9859-9864`) then sees: `!kv_rows`, `!disable_sparse`,
  `n_kv_max>0`, mask, no bias/softcap, path != CM2, `nem0==KV` (all from the
  hint), `KV >= max(4096, 2*n_kv_max)` (the hint already required 6x), and
  `gqa_ratio>1`. All true.
- The new `GGML_ASSERT(!sparse_quant_prefill || (sparse_prefill && use_sparse))`
  (`:9866`) is live in Release (same `GGML_ASSERT` macro as the rest of the
  file), so a future divergence aborts instead of silently dropping the
  scratch.

Production 16K/64K and the q8_0/Q4_0 tests all satisfy this chain; the 8K and
window shapes satisfy the hint's ratio-6 gate false, so nothing is taken.

### 2b. Is `min_ratio` dead or load-bearing? **Load-bearing.**

`min_ratio` (`:9852-9853`) is `2` for the direct prefill and `16` otherwise
(non-CM2). At the production 16K shape `KV=16896, n_kv_max=2051`, `use_sparse`
requires `KV >= 2*n_kv_max = 4102`; with the old `16` it would need 32816 and
the gather would not run. So the `sparse_quant_prefill` clause is required for
the target; it does not widen the envelope, because `sparse_prefill_hint`'s 6x
gate is the binding one. The clause is now keyed on the actual takeover, which
is the correct fix for the first-review version. Decode keeps `16` (hint false
for N<=8) and F16 keeps `2` via `kv_f16`.

### 2c. Does the same-type gate leave F16/BF16/mixed unchanged? **Yes.**

`sparse_quant_prefill` needs `k->type == v->type` and a quant type in
`fa_kv_dequant_ok`. Therefore:

- F16/F16: false -> old `use_dequant_kv` -> `k_type_eff` F16 -> old
  `sparse_prefill` branch (`:9829-9831`) -> identical baseline.
- BF16/BF16: not in `fa_kv_dequant_ok` -> baseline dense path, as before
  (baseline never reached the sparse prefill with a raw BF16 effective type).
- Mixed quant/f16 and mixed quant/quant: `k->type != v->type` -> baseline;
  mixed quant/quant still gets the scratch and the F16-effective sparse branch,
  mixed quant/f16 stays dense. Same as the `igpu` base.
- Same-type quant: the only changed selection. That is the plan's target.

### 2d. Window and nibble tests: genuine? Does the window test catch B1?

- **Window** (`tests:16124-16125`, KV=8192, n_kv_max=2048): `6*2048=12288 >
  8192`, so `sparse_prefill_hint=false` -> `sparse_quant_prefill=false` ->
  `use_dequant_kv=true`, `k_type_eff=F16`, `sparse_prefill=false`,
  `gqa_ratio=1`, final tuning N=512 F16 -> flip (Br=64/Bc=16), `use_sparse=0`.
  Matches the reported state. It is a genuine **scratch/fallback** case.
- **Nibble** (`tests:16122-16123`, Q4_0): KV=8192, hint 512 -> hint true;
  same-type Q4_0 in `fa_kv_dequant_ok`; dense `[hsk,nh,kv]` view; probe/retune
  group 12 <= 16 -> direct. Genuine by construction; the reported q8_0 target
  state covers the same branch. A one-line state check for the Q4_0 case would
  make it self-evident in the evidence log (not required for accept).
- **Does the window case catch B1?** As a pure correctness case, no: the
  mis-routed dense q8_0 path also computes correct values, so the nmse check
  cannot distinguish the paths. The B1 guards are the structural predicate, the
  live assert, and the reported state (which the tester must corroborate with
  the 8K op-level timing). The window case is still useful: it locks the
  fallback numerically and makes the intended state easy to instrument.

### 2e. Any new mis-route/regression vs the old gate, env, or ordering? **No.**

- Old sparse-preflight gate vs new: the F16 branch is the same boolean
  (`!disable` == both env unset, `hint>0`/`n_kv_max>0`, `nem0==KV`,
  `max_bias`/`logit_softcap`, path != CM2, `k/v_type_eff == F16`, ratio 6). The
  only difference is the intended same-type-quant direct case.
- Env disables: `GGML_VK_FA_SPARSE_DISABLE` and
  `GGML_VK_FA_SPARSE_PREFILL_DISABLE` both suppress the hint (and therefore the
  direct path); the old `disable = either` semantics are preserved. With the
  disable set the op returns to the baseline scratch path, then to dense.
- Ordering: `sparse_quant_prefill` is computed before `use_dequant_kv`, and the
  probe is a pure selection call (no pipeline/buffer/sync side effects). The
  `!sparse_quant_prefill` short-circuit means the pack-size checks are not
  evaluated when the scratch is skipped; `pack_k/pack_v` are still declared but
  unused in that branch. No barrier is removed from the sparse compact pass
  (`:10279-10296` untouched).
- `fa_gqa_group` refactor: for Intel scalar + oversized `qk_ratio` it now
  returns `qk_ratio` where the old inline code returned 1; the only consumer is
  the retune, whose `group <= block_rows` guard rejects it (Intel scalar
  block_rows is 8 for n_rows>8), so `gqa_ratio` is unchanged. No behavior
  difference.
- Envelope at 8K/64K: 8K is back to the baseline; 64K/16K keep the 6x gate.
  Note the 8K "flat" criterion assumes the model's hint stays ~2051 at 8K
  (6*2051 > 8704). If the hint at 8K were <=1450 the 8K arm would legitimately
  take the direct gather; the plan states 2051 at all depths, so this is a
  planner watch item, not a code issue.

## 3. Checklist items (final)

1. **Plan/generic:** matches the plan's direct-gather change; key is op
   properties + same-type quant + dense view + ratio env. No device/model
   constant. Same-type gate is narrower than the plan's wording ("f16/bf16 and
   the quantized raw types") but intentional and reviewed (S4).
2. **Bounds/sync/spec constants/pipeline:** the existing `USE_DECODE_K &&
   USE_SPARSE` cm1 variant is used; FaTypeK/V and FaBlockBytes are existing spec
   constants; the sparse list indices are < n_kv_max <= KV; the compact pass
   keeps its barrier; the scratch is not built, so no producer/consumer pair is
   removed. No new pipeline kind.
3. **Arithmetic:** Q8_0 direct dequant is bit-identical to the f16 scratch on
   this fp16 device (exact `d*q` product rounded once to f16 both ways;
   `flash_attn_dequant.glsl:101-105`, `dequant_funcs.glsl:119-127`,
   `D_TYPE=float16_t`). Q4_1/Q5_1 can differ by 1 ulp via the additive term;
   not used by the model. Plan's 1-ulp statement is conservative.
4. **Tests:** q8_0 direct, Q4_0 direct, q8_0 window/fallback, plus the existing
   F16 sparse prefill; suite 6159/6159 per backend. See remaining coverage
   notes in §4.
5. **Accept criteria:** measurable; criterion 5 must be read on a deep q8_0
   KLD (see §4) — the runbook's ctx-512 KLD does not exercise the change.
6. **Next target:** unchanged and still correct: dense `MUL_MAT q8_0` + `q5_K`
   is the largest remaining deficit (iter3 64K attribution: 13.0% + 12.9% =
   25.9% vs FA 19.9%; plan's 16K: 12.1% + 11.1% vs FA 24.5%). MoE structural
   (11.5% + 7.5%) is second. No re-rank.

**Residual observations (not blocking):**

- The direct takeover also covers `9 <= N <= 63` for same-type quant (baseline
  used dense raw quant there because the scratch gate needed N>=64). The ratio
  6 gate still applies, so this mirrors the F16 sparse envelope, but it is
  unmeasured. Optional: add an N=32 sparse q8_0 case, or restrict the direct
  path to `N >= 64` if the tester sees a small-prefill regression. The plan's
  key is `N>8`, so no change is demanded now.
- The `fa_kv_dequant_ok` list is duplicated with `supports_op`'s `fa_kv_ok`;
  the shader's `dequantize4` switch is the real contract. A shared helper would
  prevent drift (maintainability only; the local check now protects the
  invariant).
- The implementer report did not include the tested binary path/sha256
  (plan line 99); the tester must pin `TEST_BIN` to the binary that produced
  6159/6159 and report its sha256.

## 4. Tester handoff (mandatory)

Tag: `iter4`. The worktree is `src/llama-tune4` (uncommitted); the tester uses
the binaries in its build dir, not the source.

```bash
BASE_BIN=/var/home/fine/llama-swap/bench/direct/src/llama-igpu/build/bin/llama-server \
TEST_BIN=/var/home/fine/llama-swap/bench/direct/src/llama-tune4/build/bin/llama-server \
TAG=iter4 DEEP=1 OP=FLASH_ATTN_EXT FLOOR=0 \
bash /var/home/fine/llama-swap/bench/direct/run_tuning_evidence.sh
```

This gives the plan's rapid 8K/16K and deep 64K/128K `llama-bench` arms, the
startup smoke, the same-binary control + base-vs-test KLD, `test-backend-ops`
6159/6159, and the 16K/64K attribution. Add these:

1. **8K op-level attribution (the B1 guard).** Run the perf stage at 8K on both
   arms and record the `FLASH_ATTN_EXT` per-op line:

   ```bash
   for B in src/llama-igpu src/llama-tune4; do
     GGML_VK_PERF_LOGGER=1 src/$B/build/bin/llama-bench -m "$MODEL" \
       -p 512 -n 0 -d 8192 -r 1 -ngl 999 -fa on -lm mmap -lzm on \
       -ot per_layer_token_embd=CPU -ctk q8_0 -ctv q8_0
   done | tee results/tuning-perf8k-iter4.log
   ```

   Parse with `parse_vk_perf.py --last`. Expect the base and test 8K FA times
   to match (same dense+scratch+flip path); a test-side drop/rise means the
   window predicate regressed.

2. **Deep q8_0 KLD — the only model-level test that exercises the direct path.**
   The runbook's KLD is `-c 512` with default (f16) KV; at 512 the sparse gate
   (`KV >= 4096`, ratio 6) never fires, so it cannot see this change. Run the
   change-exercising arm separately (both arms q8_0 KV, same ub):

   ```bash
   bash /var/home/fine/llama-swap/bench/direct/kld_upstream.sh \
     --base /var/home/fine/llama-swap/bench/direct/src/llama-igpu/build/bin/llama-perplexity \
     --test /var/home/fine/llama-swap/bench/direct/src/llama-tune4/build/bin/llama-perplexity \
     --tag iter4-deep-q8 --ctx 16384 --chunks 1 --force \
     --ctk-base q8_0 --ctv-base q8_0 --ctk-test q8_0 --ctv-test q8_0 \
     --ub-base 512 --ub-test 512
   ```

   16K is the smallest context that comfortably clears `6*n_kv_max≈12306`, so
   the last ubatches take the direct gather. The base-logits file is ~4 GB;
   disk has space. If the orchestrator cannot run it, the planner must record
   in the evidence that the numerical evidence for the direct path is the new
   q8_0 harness case (KV=8192 direct, CPU-referenced, nmse 5e-4) and sign off
   explicitly.

   **Reading (strict):** the direct q8_0 dequant is bit-identical to the f16
   scratch on this device, so the deep q8_0 KLD must be control-identical:
   mean 0 (<=1e-6), max <= 4.3e-5, top-p 100%. Any nonzero mean, or a max above
   4.3e-5, is a **bug** (block offset/indexing), not a tolerance. The plan's
   1e-3 allowance applies only to Q4_1/Q5_1 (additive `m` term) and must not be
   used for q8_0.

3. Run `test-backend-ops test -o FLASH_ATTN_EXT` (the runbook does it); record
   the two per-backend counts (expect 6159/6159 each) and the `llama-tune4`
   binary sha256.

4. Read criteria 1-4 from the runbook evidence: 16K FA <= 30 ms/call and 64K
   <= 34 ms; 8K/16K pp512 >= -1% (16K target +5..8%); 64K >= +3%; 128K >= -1%;
   tg128 >= -1%. Criterion 5 from the deep q8_0 KLD (strict reading above);
   criterion 6 from the suite; criterion 7 already verified here.

**What the planner should look at:** the 8K FA per-op (must be flat vs base),
the 16K/64K FA per-call (target ~24/26 ms), the pp512 arms, and the deep q8_0
KLD summary. If 8K FA is flat and the deep q8_0 KLD is zero, B1 is confirmed
fixed in the measured binary.

## 5. History (first review, superseded)

The first version of this diff disabled the f16 scratch from a ratio-2
`sparse_hint` while the sparse path used ratio 6, which left the 8K production
shape (and CM2/retune-failure shapes) on the dense q8_0 kernel with no scratch
and no F16 flip. That version was REVISE. The updated diff replaces the loose
hint with `sparse_prefill_hint` (ratio 6) plus the raw-type `sparse_quant_prefill`
proof, couples `use_dequant_kv` and `min_ratio` to it, and adds a live assert;
the mis-route is closed. The earlier type-gate/coverage findings are also
addressed (§1).
