# Gemma-4 26B np2 full-context capacity probe — 2026-12-19

Question: can Gemma-4-26B-A4B serve `-np 2` with each slot at the native 256K
context (`--ctx 524288`) including BF16 mmproj + MTP draft on 22.35 GiB GTT?

## Method

- Build: rebased baseline source `d830ee1d3`; `llama-server` sha256
  `3e67cae6...`.
- `bench/run.py server gemma-np2-262k-full ...` with:
  - Gemma4-26B-A4B-QAT-Q4_K_XL.gguf, BF16 mmproj,
    `google-gemma-4-26B-it.jinja`;
  - MTP `mtp-gemma-4-26B-A4B-it.gguf` (`draft-mtp`, `n_max4`);
  - `--np 2 --ctx 524288`, q8_0/q8_0 KV, 8-prompt chat file, tg8 reps1,
    shipped env gates, `--gtt-trace`.

## Result

- Exit 0; server healthy, both slots ran concurrently.
- Log line: `n_slots = 2, n_ctx_slot = 262144, kv_unified = 'false'`.
- GTT peak **21,763.6 MiB** of 22,888 MiB total (`peak_bytes
  22820835328`), **1,124 MiB** (~1.1 GiB) headroom; tail median 21,472 MiB.
- Warning during draft model setup:
  `llama_context: n_ctx_seq (262144) > n_ctx_train (131072) -- possible
  training context overflow`.
- Metadata check resolves the warning:
  - main `Gemma4-26B-A4B-QAT-Q4_K_XL.gguf`: `gemma4.context_length = 262144`.
  - draft `mtp-gemma-4-26B-A4B-it.gguf`: `gemma4-assistant.context_length =
    131072`.
  So the per-slot 262144 main context matches the main model metadata; the
  warning is the MTP draft being allocated 262144 against its 131072 metadata.

## Verdict

Memory-wise, **np2 with 2×256K main-model slots fits** in ~21.76 GiB peak,
leaving ~1.1 GiB. If you want the MTP draft to stay inside its own metadata
context, cap per-slot context at 131072 (`--np 2 --ctx 262144` total), which
should have substantially more headroom; or disable MTP when using >131K per
slot. The main model itself supports 256K per slot by metadata.

Raw run: `/var/home/fine/llama-swap/bench/direct/results/runs/gemma-np2-262k-full/`
(log/jsonl/summary/gtt trace).
