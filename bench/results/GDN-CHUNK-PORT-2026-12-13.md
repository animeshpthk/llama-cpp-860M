# Chunked GDN prefill port (HIP, RDNA3.5): 2.39x on the op, +4.8 % at 16K, +4.0 % at 64K

Port of the chunked GDN prefill pair from strix-llama.cpp (see
`GDN-GAP-2026-12-13.md` for why upstream's own chunked MMA path is not the
answer on this part: it needs >= 2048 tokens and measures 4.07 ms/512 tokens
vs 3.81 for the recurrent kernel).

Worktree `src/llama-gdn` at `dc63455b8`. Env knob `GGML_GDN_CHUNK` (unset/1 on,
`0` off) so both arms run in one binary.

## Op level (`test-backend-ops perf -o GATED_DELTA_NET`)

`head_count=32, head_size=128, n_seq_tokens=512`, ROCm0:

| | us/run |
|---|---:|
| `GGML_GDN_CHUNK=0` (recurrent) | 3925 |
| `GGML_GDN_CHUNK=1` (chunked) | **1642** |

**2.39x**, and 4 % faster than the reference tree's 1714 us at the same shape.
Correctness: `test-backend-ops test -o GATED_DELTA_NET` **94/94** with the
fp16-WMMA tolerance (1e-6 nmse for `head_size 128 && n_seq_tokens >= 256 &&
!kda`), which the tree now carries; the reference has the same override.

## End to end (pp2048, order-reversed pairs, same binary)

| depth | chunk off | chunk on | delta |
|---|---:|---:|---:|
| 16K | 267.9 (270.34 / 265.54) | **280.8** (281.60 / 280.01) | **+4.8 %** |
| 64K | 241.2 (237.27 / 245.17) | **250.8** (251.62 / 249.98) | **+4.0 %** |

Predicted ~+6.5 % from GDN's 10.8 % share at 2.39x; the 1.5-2 pp shortfall is the
conv, which the chunk path does not take: `ssm_conv_long_token` (0.77 ms/call)
stays a separate kernel. The conv fusion is the follow-up (`v2`'s input side).

Depth curve: -10.0 % -> -10.7 % from 16K to 64K. GDN is depth-flat (it grows
x1.11 while the ubatch grows x1.36, so its *share* falls 11.0 % -> 9.0 %), so the
port is a level shift, not a curve fix. See `DEPTH-VS-STOCK-2026-12-13.md` for
where the curve actually sits.

## What was ported, and what was not

Ported: `gdn_chunk_prep_kernel<CL=32>` + `gdn_chunk_scan_kernel<CL=32>` into new
`gated-delta-net-chunk.{cu,cuh}`, plus a 4-line hook in `gated_delta_net.cu`
(after the prologue early-return, before the MMA dispatch) and the test tolerance
above. Gate: HIP + RDNA3.5 + S_v 128 + !KDA + n_tokens >= 256 + H%Hk==0 &&
H/Hk<=4 + 16 B alignment + !keep_rs + no replay.

Not ported: `prep2`/`scan2` (they hard-depend on the conv / qk-norm / out-norm
fusion overrides, which are graph-level plumbing we do not have), the NPF
prefetch knobs, KDA, replay, and the fused decode kernels. The v2 fusions are
worth +1.1 % (their pp2048 1683 -> 1702) and are a second patch.

Two traps found while porting:

- **The compile guard must not be `#if defined(HIP) && defined(RDNA3_5)` around
  the whole file.** `RDNA3_5` is not defined in the host compilation pass, so
  that shape compiles the host stub and the kernel silently never runs. Use
  `GGML_USE_HIP` for the file and the reference's `GDNC_ENABLED` for the kernels.
- **The state-snapshot cache fusion fires in prefill**, so gating the chunk path
  on `cache == nullptr` would have made it dead code. It now takes the cache
  case like the MMA path does, safe because the gate forces K == 1.

## Open knobs (unmeasured)

- `GDNC_SCAN_WAVES` (minBlocksPerMultiprocessor of the scan kernel): the
  reference's 6 is wrong for this shape and it is worth 1.4x. The scan's 34,176 B
  of LDS admit exactly one block per CU, so the value cannot set occupancy - it
  only constrains register allocation. Measured on the op, head_count 32 /
  head_size 128 / 512 tokens:

  | waves | 1 | 2 | 3 | 4 | 5 | 6 | 8 |
  |---|---:|---:|---:|---:|---:|---:|---:|
  | us/run | 1228 | 1266 | 1192 | 1206 | 1523 | 1642-1693 | 1241 |

  Shipped value: **4** (power-of-two register budget, in the fast cluster).
  Caveat on the mechanism: the curve is **not** monotone and it is **not**
  spilling. An ISA dump of the ported kernel at 4, 6 and 8 gives
  `private_segment_fixed_size = 0` in all three, so 5-6 are slow because of
  register-pressure codegen (shorter live ranges / re-materialisation), not
  scratch traffic. The reference's reported 296 B scratch at 6 does not
  reproduce on our file. Op: 3925 -> ~1200 us, i.e. 3.3x against the recurrent
  kernel and 1.4x over the reference's 6.
- conv fusion (see above, ~1.5 pp).
- KLD gate vs the same binary with the chunked path off: **PASS**, at the noise
  floor. `llama-perplexity -c 512 --chunks 4`, q8_0 KV, corpus-large, base =
  `GGML_GDN_CHUNK=0 --save-all-logits`, test = `GGML_GDN_CHUNK=1
  --kl-divergence`: mean KLD -0.000009 +- 0.000000, max 0.000001, 99.9 % 0.000000,
  same top-p 100.000 %, PPL 5.950622 vs 5.950698. Compare the accepted sparse-FA
  gate at mean -4e-6 / max 4e-6 / top-p 100 %.

## Re-validated through `bench/run.py` (2026-12-13)

The patch is the checklist-0b smoke test for the new harness. All three
subcommands reproduce the recorded numbers on `src/llama-gdn/build/bin`:

| command | result |
|---|---|
| `run.py op ... GATED_DELTA_NET --case "head_count=32,head_size=128,n_seq_tokens=512" --env GGML_GDN_CHUNK=0` | 3990.8 us/run |
| same with `--env GGML_GDN_CHUNK=1` | 1289.5 us/run (3.1x) |
| `run.py k ... --env-base GGML_GDN_CHUNK=0 --env-test GGML_GDN_CHUNK=1` | mean -0.000009, max 0.000001, top-p 100.000 % |

16K e2e smoke (`run.py b abs ... 16384 --reps 2`, bundle runtime): 246.5 off at
2216 MHz mean sclk, 264.2 on at 2321 MHz. The spread is the clock, not the flag;
these are smoke rows, not a paired measurement (the paired numbers above stand).

Two harness bugs this smoke found, both fixed:

- `bundle` used to copy `libggml-hip.so` into its `lib/`, and `LD_LIBRARY_PATH`
  beats the binary's `$ORIGIN` RPATH, so every "bundle" run silently loaded an
  older backend: the env gate appeared to do nothing. The bundle now denies
  `libggml*`, `libllama*`, `llama-*` (`tools/rocm_closure.py`).
- `run.py op` parsed the first `OP(` row in the log; `test-backend-ops` prints
  one row per case. It now requires a unique match on `--case`.
