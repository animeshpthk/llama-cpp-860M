# llama-swap switch/unload latency — 2026-12-21

Question: can the Muse↔Gemma model switch in llama-swap be made faster without
losing slot persistence or leaving an orphan `llama-server` holding GTT?

## Method

`bench/tools/llama_swap_switch.py` sends one `max_tokens=1` chat request per
model in the sequence `MuseChat,GemmaChat,MuseChat,GemmaChat` after unloading
all models. The first row is a cold load; rows 2–4 are full switches
(unload old + load new + tiny prompt/decode). Also timed unload-only with
`POST /api/models/unload` while GemmaChat was loaded.

Host: battery (`ACAD online=0`, discharging), TuneD `throughput-performance`,
`platform_profile=performance` (not `gpu-first`). Tester subagent ran all
profiles; no GPU job concurrent.

## Change

- `llama-slot-wrapper.sh`:
  - 50 ms health loop (`HEALTH_TIMEOUT_S=600`) instead of 1 s sleeps.
  - 0.1 s slot-restore polling (`RESTORE_WAIT_TIMEOUT=60`), `SAVE_TIMEOUT=30`
    (was 120) so wrapper deadlines stay below llama-swap's timeout.
  - `shutdown()`: save slot, then SIGKILL the actual `llama-server` `$pid`
    immediately (`SERVER_STOP_WAIT_MS=0`; optional bounded TERM grace), wait,
    and log `wrapper shutdown saved_ms=… server_stop_ms=…`.
- `config.yaml`: `unloadTimeout: 45` (was 120); GemmaChat `SERVER_BIN` set to
  the validated `muse-kv/bin/llama-server` (the old default binary rejected
  `--cache-type-k-swa`).
- No slot save/restore semantics changed; `llama-server` remains `setsid` so
  llama-swap's process-group kill still does not orphan it — the wrapper still
  kills `$pid` itself.

## Results

Unload-only (`POST /api/models/unload`, GemmaChat loaded, no slot save because
n_past=20 < 512):

| variant | POST wall |
|---|---:|
| baseline (`sleep 1` shutdown loop, TERM wait) | **2.062 s** |
| intermediate (50 ms polling, 1 s TERM cap) | 1.250 s |
| final (immediate SIGKILL of server `$pid` after save) | **0.103 s** |

Wrapper shutdown component logs:
- intermediate: `saved_ms=53..65`, `server_stop_ms=1175..1287`.
- final: Gemma unload `saved_ms=73`, `server_stop_ms=12`; Muse switch
  `saved_ms=64..65`, `server_stop_ms=388..425`.

Switch sequence (client wall; load/disk cache varies between runs):

| step | baseline | final |
|---|---:|---:|
| 1 cold load MuseChat | 17.253 s | 20.137 s |
| 2 switch MuseChat→GemmaChat | 10.701 s | 10.115 s |
| 3 switch GemmaChat→MuseChat | 50.866 s | 18.981 s |
| 4 switch MuseChat→GemmaChat | 13.745 s | 11.216 s |
| total | 92.763 s | 60.624 s |

Caveat: step 3 baseline had a cold Muse disk load (44.6 s internal load vs
14.5 s final) and page-cache state differs, so the 50.9→19.0 s difference is
mostly disk/page-cache noise, not the wrapper change. Warm Muse→Gemma switches
dropped 10.70→10.12 s and 13.75→11.22 s (partly the ≤1 s health-poll removal
and ≤1 s shutdown wait), and the isolated unload-only measurement is the clean
2.06→0.10 s result. After final unload GTT returned to the drifted idle
baseline (~209 MiB) within 3 s; no llama-server/socat/wrapper remained.

Raw evidence: `/tmp/opencode/switch-baseline.json`,
`/tmp/opencode/switch-after.json`, `/tmp/opencode/switch-final.json`,
`/tmp/opencode/unload/*`, logs `/var/home/fine/llama-swap/logs/{MuseChat,GemmaChat}.log`.
