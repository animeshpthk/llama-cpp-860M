# Multi-stream serving — Gemma-4 E4B load check and `--kvu` 4-arm matrix (2026-12-16)

Status: **done** (CHECKLIST §4). Model verified, four arms measured with the
tester subagent through `bench/run.py server`. This is a serving measurement,
not a new kernel; no patch was changed.

## Model load check

`gemma-4-E4B-it-qat-UD-Q4_K_XL.gguf` (4.0 GiB) loads and serves on ROCm0 in the
measured `llama-fork-dual` tree (`fca76e14b`, `llama-server` sha256
`e10b28fc…1eaae096`).

Command:
```bash
bench/run.py server serv4-gemma-load-smoke \
  "$BENCH_SRC/llama-fork-dual/build/bin/llama-server" \
  --model /var/home/fine/gitclones/llama.cpp/models/gemma-4-E4B-it-qat-UD-Q4_K_XL.gguf \
  --np 1 --ctx 4096 --pp 64 --tg 16 --reps 1 --kv q8_0 --dev ROCm0
```
Log: `$BENCH_ROOT/results/runs/serv4-gemma-load-smoke/` (`rc=0`, load ~4.4 s,
`n_slots=1, n_ctx_slot=4096, kv_unified=false`; single-stream decode 27.3 t/s
over 16 tokens). Only benign tokenizer-control warnings appeared; no OOM/error.

## Final matrix

Fixed config: Gemma-4 E4B QAT Q4_K_XL, `np=4`, `-c 16384` (`n_ctx_slot` 4096
per slot without `--kvu`, 16384 shared with `--kvu`), `q8_0` KV, ROCm0,
`--pp 512 --tg 128 --reps 3 --cache-prompt --ignore-eos`, shipped gates fixed on
(`GGML_CUDA_MMVQ_FQ=2 GGML_CUDA_FA_SPARSE_QUANT_KV=1 LLAMA_IDX_K_RAW=1`).
Actual per-stream prompt tokens were 418–419 (`distinct`) or 513 (`shared`), not
the nominal 512; every request generated exactly 128 tokens.

Commands (one per arm; `--ignore-eos` added in harness commit `2f3ad1054`):
```bash
BIN=/var/home/fine/llama-swap/bench/direct/src/llama-fork-dual/build/bin/llama-server
MODEL=/var/home/fine/gitclones/llama.cpp/models/gemma-4-E4B-it-qat-UD-Q4_K_XL.gguf
FLAGS="--model $MODEL --np 4 --ctx 16384 --pp 512 --tg 128 --reps 3 --kv q8_0 \
  --dev ROCm0 --cache-prompt --ignore-eos \
  --env GGML_CUDA_MMVQ_FQ=2 --env GGML_CUDA_FA_SPARSE_QUANT_KV=1 --env LLAMA_IDX_K_RAW=1"
bench/run.py server serv4-gemma-ie-kvu0-distinct "$BIN" $FLAGS --prefix distinct
bench/run.py server serv4-gemma-ie-kvu0-shared   "$BIN" $FLAGS --prefix shared
bench/run.py server serv4-gemma-ie-kvu1-distinct "$BIN" $FLAGS --prefix distinct --kvu
bench/run.py server serv4-gemma-ie-kvu1-shared   "$BIN" $FLAGS --prefix shared --kvu
```

Cold rep 1 vs warm steady state (reps 2–3; all 128 tokens/stream, 512 tokens/round).
`active decode` = 512 / max(predicted_ms), excluding prompt eval.

| arm | cold wall s (rep1) | warm wall s | active decode t/s | per-stream decode t/s | cache_n / round (warm) | prompt eval ms (warm) |
|---|---:|---:|---:|---:|---:|---:|
| kvu0 distinct | 7.60 | 5.71 | 92.5 | 22.8–23.1 | 1654 (413/414 per slot, all 4 hit) | 116–138 |
| kvu0 shared | 8.10 | 5.65 | 92.1 | 22.8–22.9 | 2048 (512 per slot, all 4 hit) | 56–80 |
| kvu1 distinct | 7.74 | 6.02 | 90.9 | 22.5–22.6 | 1654 (413/414 per slot, all 4 hit) | 126–157 |
| kvu1 shared | 8.35 | 7.07 | 88.9 | 22.1–22.2 | **1020 only (2 of 4 slots hit)** | 1177–1260 |

All four arms returned `rc=0`, no server errors/OOM, all `n_ctx_slot`/`kv_unified`
lines matched the arm configuration, and health/no-leftover checks passed.

Raw runs (summary, jsonl, server log): `$BENCH_ROOT/results/runs/serv4-gemma-ie-kvu0-distinct/`,
`…-kvu0-shared/`, `…-kvu1-distinct/`, `…-kvu1-shared/`.

### Harness confound caught and corrected

The first matrix `serv4-gemma-kvu{0,1}-{distinct,shared}` (17:02–17:04) had no
`ignore_eos`; distinct prompts usually hit EOG after ~2 tokens while the
shared prompt generated 128, invalidating cross-prefix t/s comparison. Those
runs are retained as the confound record; `bench/run.py server --ignore-eos`
was added and the four arms rerun as above.

## Verdict

- **Capacity:** `--kvu` changes context allocation (`n_ctx_slot` 16384 shared vs
  4096 per slot at `-c 16384`); it is a capacity knob, not a throughput win here.
- **Aggregate/decode:** warm active decode is ~88.9–92.5 t/s aggregate
  (~22.1–23.1 t/s per stream). Per-slot (`kvu0`) is slightly faster than `kvu1`
  in both prefix modes, though within a few percent on distinct prompts.
- **Prefix hit:** repeated identical prompts with per-slot KV hit all 4 slots
  (512 cached tokens each) in ~56–80 ms prompt eval; distinct prompts hit ~413
  tokens/slot in ~116–157 ms. Under `--kvu`, shared-prompt warm rounds hit only
  2/4 slots (1020 cached tokens), keeping prompt eval at ~1.2 s and pushing warm
  wall to 7.07 s vs 5.65 s per-slot. Use `--kvu` only when the dynamic shared
  context capacity is required; do not claim it improves aggregate throughput.

Caveat: `tuned.service` is down (previous OOM); sysfs `gpu-first` values
(`platform_profile=performance`, `boost=1`, max 3500000 kHz) were verified
unchanged before/after. `llama-swap` remained healthy and no other GPU job ran.
