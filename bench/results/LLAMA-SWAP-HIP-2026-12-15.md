# llama-swap HIP bring-up — root cause and smoke (2026-12-15)

Status: root cause fixed; all 10 llama-swap profiles now load and serve on HIP
via the fork-dual build; multimodality works through llama-swap on HIP.
Follow-ups completed 2026-12-15: `--fit` smoke/RCA in
`LLAMA-SWAP-FIT-2026-12-15.md`; near-200K long-context prompt/decode smoke in
`LLAMA-SWAP-LONGCTX-2026-12-15.md`.

## Root cause

**`TEMP=<sampling temperature>` in llama-swap model env collided with the
standard `TEMP` temp-directory environment variable.** The wrapper used
`TEMP=1.0` (etc.) as the source for `--temp` but inherited it into
`llama-server`. ROCm/libstdc++ sees `TEMP=1.0` as a temp path, and HIP then fails
with `ROCm error: out of memory` while loading model tensors
(`ggml_backend_cuda_buffer_init_tensor` / `hipMemsetAsync`) or while creating
the first mmproj stream (`hipStreamCreateWithFlags` inside
`mtmd_subcontext::warmup`). Every profile that failed had `TEMP=` set; the two
that worked (`QwenJudge`, `GrootChat`) did not. `TEMP` appears in the runtime
strings of `libamdhip64.so.7`, `libLLVM.so.24.0git`, and `libstdc++.so.6` as a
temp-directory variable.

Direct A/B proof (`/tmp/opencode/llama-swap-diag4/`, same argv/env otherwise):
- minimal env + `TEMP=1.0`: **failed**, HTTP absent, SIGABRT, `hipMemsetAsync`
  OOM during `load_tensors`, wall 8.07 s.
- minimal env + all QwenChat config env keys **minus TEMP**: **loaded**,
  `/health` 200, GTT 22.32 GB, wall 17.69 s.
- minimal env + `TEMP=/tmp`: **loaded**, `/health` 200, wall 19.78 s.

## Fixes applied

1. `llama-swap/config/config.yaml`: renamed the sampling-temperature env key
   from `TEMP=` to **`SAMPLING_TEMP=`** (values preserved: `1.0`, `0.2`, `0.7`
   etc.; QwenJudge keeps the default/commented 1.0).
2. `llama-swap/llama-slot-wrapper.sh`: pass `--temp "${SAMPLING_TEMP:-${TEMP:-1.0}}"`
   and **`unset TEMP`** before launching `llama-server`. Backward compatible
   with old `TEMP=` configs, but the child never sees `TEMP`.
3. Wrapper also sets the missing third shipped gate (`LLAMA_IDX_K_RAW=1`) on
   ROCm, and its health check uses `curl -fsS` so HTTP 503 “Loading model” no
   longer counts as healthy.
4. All 10 llama-swap profiles set `DEVICE=ROCm0` (previously only QwenJudge and
   GrootChat were HIP; the rest silently used the wrapper's Vulkan0 default).
5. Removed stale `bench/direct/dist/rocm/lib/libmtmd.so.1` (Dec 13 copy shadowed
   the Dec 15 build's `libmtmd.so.1` via `LD_LIBRARY_PATH`) and added `libmtmd`
   to `bench/tools/rocm_closure.py` `DENY` so future bundles cannot copy build
   libraries. (This was a real packaging hazard; it was not the OOM trigger.)

Machine-local backups from before these edits:
`/tmp/opencode/llama-slot-wrapper.sh.pre-task1`,
`/tmp/opencode/config.yaml.pre-task1`.

## Smoke evidence

Host standard: `gpu-first`, `performance`; baseline GTT 133,509,120 bytes.
Raw logs/request bodies: `/tmp/opencode/llama-swap-smoke3/` (`smoke.out.log`,
`bodies/`, driver `run_smoke.py`). Service restarted cleanly at 19:09; idle at
end after restart: pgrep empty, GTT 133,509,120, `/health` OK.

### Text requests — all 10 profiles + reload (sequential, no sleep)

`POST /v1/chat/completions`, `"Say OK."`, `max_tokens=4`, `temperature=0`,
timeout 240 s. All **HTTP 200**, curl rc 0:

| # | model | wall s | finish / content (4-token cap) | GTT after |
|---:|---|---:|---|---:|
| A1 | GemmaE4BChat | 4.69 | stop / `OK.` | 4.65 GB |
| A2 | GemmaE4BDspark | 8.00 | stop / `OK.` | 6.51 GB |
| A3 | QwenJudge | 23.00 | length / reasoning only | 21.96 GB |
| A4 | QwenChat | 24.62 | length / reasoning only | 22.37 GB |
| A5 | QwenCasual | 22.31 | length / reasoning only | 21.45 GB |
| A6 | QwenVisionShort | 23.27 | stop / `OK.` | 22.41 GB |
| A7 | GemmaChat | 11.90 | length / reasoning only | 16.66 GB |
| A8 | QwenVision | 26.31 | length / reasoning only | 23.94 GB |
| A9 | QwenAgentLong | 22.64 | length / reasoning only | 23.79 GB |
| A10 | GrootChat | 9.16 | length / reasoning only | 19.00 GB |
| A11 | GemmaE4BChat reload | 6.70 | stop / `OK.` | 4.65 GB |

Notes: reasoning models (`--reasoning on`) spent the 4-token cap in
`reasoning_content`; that is expected. `QwenCasual` logged a non-fatal stale
slot-restore error (`mismatched layer count (0 instead of 40)`, HTTP 400) and
fell back to a fresh slot; request still 200. `QwenVision` logged an mmproj
warmup compute-buffer allocation failure (248.10 MiB) during load, then
reported `loaded multimodal model` and served 200 (needs cleanup/tuning under
the multimodal follow-up, not a load failure).

### Image requests through llama-swap on HIP

`img512.png` via OpenAI `image_url` data URL, `max_tokens=8`, temp 0:

| model | HTTP | wall s | prompt tokens | content |
|---|---:|---:|---:|---|
| GemmaE4BChat | 200 | 1.40 | 150 (image path exercised; +131 tokens over text-only 19) | `""` (8-token cap went to reasoning_content; path worked) |
| QwenVisionShort | 200 | 26.15 | 565 (image tokens processed; prompt eval 4.49 s) | `pattern` |

Logs confirm `loaded multimodal model` for both; QwenVisionShort image answer
was non-empty. GemmaE4BChat needs a rerun with a larger `max_tokens`/reasoning
off to show visible assistant content for the image prompt.
