# NPU / Zest — reference assessment and deliberation (2026-12-15)

**Question:** can [Cyronius/zest](https://github.com/Cyronius/zest) (or its approach)
be used to tie the Ryzen AI XDNA2 NPU into our pipeline, how much would it add,
and what would it cost?

**Verdict:** Zest is a **reference implementation only**, not adoptable as-is
(plugin pinned to llama.cpp b12109, plumbed through Vulkan buffers). It is a
separate track queued after the overnight run; nothing is wired into the series
or the harness. Owner direction (2026-12-14): the NPU is far more power-efficient
than the GPU, so it is not a package-power contention concern; only the add-on's
CPU orchestration threads are. Owner clarification (2026-12-15): the KLD gate is
real but **backend changes inherently move KLD (even Vulkan vs HIP has it)** —
see "Quality-gate policy" below; the earlier "fails the gate / worse than the
blocked requant" conclusion is withdrawn.

## 1. What Zest is

- MIT-licensed **out-of-tree ggml backend** (`libggml-zest.so` / `ggml-zest.dll`)
  loaded via `GGML_BACKEND_PATH`, pinned to llama.cpp **b12109** (headers and
  release). Our tree is build 13293 (`330962f16d`); ABI compatibility would need
  a rebuild against our headers (source is MIT; `GGML_BACKEND_API_VERSION` check).
- Registers `XDNA0` as `GGML_BACKEND_DEVICE_TYPE_IGPU` **sharing Vulkan's buffer
  type** (`-dev XDNA0,Vulkan0 -ts 0,1`), claims large-batch `MUL_MAT` plus nearby
  norm/rope/add blocks; everything else (attention, decode, small ops) stays
  Vulkan. It is **Vulkan-only**: it cannot sit next to HIP (`ROCm0`).
- Claims only ≥ 1024-token chunks (`ZEST_MIN_BATCH`, default 1024) and matmuls
  above `ZEST_MIN_MFLOP` = 256. Does **not** implement `MUL_MAT_ID` (MoE expert
  step stays on GPU).
- Row split (`ZEST_SPLIT`, default **off** for Radeon 800M — Strix Point and
  Krackan Point — because the small GPU's half becomes the straggler; on for
  others). On Strix Point split-off measured faster (1.48–1.58×) than split-on
  (1.24–1.31×) on three models; on Strix Halo the split is what gains (0.95–1.14×
  split-off).
- Keeps its own NPU weight copies: default **BFP16** (`bfp16ebs8`, 9 bits/weight);
  `ZEST_WEIGHTS=quant` keeps compact **Q4_K** tiles (~4.75 bits) and unpacks on
  the NPU to BFP16 (24/32 cores multiply; 20–45 % slower prefill on Qwen3.8-27B).
- Memory budget: memory free at load (`MemAvailable`) less `max(4 GB, 10 % of
  RAM)`, or `ZEST_MAX_COPY_GB`; on Windows capped at 20 GB, on Linux no cap.
- Host prerequisites: XRT (`libxrt_coreutil.so.2`) + `amdxdna`; `ulimit -l`
  must be raised (on systemd desktops `limits.conf` alone is not enough — use a
  `user@<uid>.service` drop-in or `prlimit`, see ryzen-npu-linux GOTCHAS #0).
- Prebuilt NPU kernel: `kernels/bfp16_gemm/prebuilt/{bfp16,bfpq}_gemm.xclbin`
  (Apache-2.0 + LLVM exceptions); one xclbin serves every shape, host builds the
  per-size instruction stream (`src/npu/*_insts.cpp`).

## 2. Our host's NPU state (2026-12-14)

- Present: `c3:00.1 Signal processing controller: AMD Strix/Krackan/Krackan2/Strix
  Halo Neural Processing Unit (rev 20)`, `/dev/accel0`, `amdxdna` loaded on
  kernel `7.3.8-300.secureblue`.1.fc45.x86_64`, `gpu_sched` holds amdxdna.
- Missing: **XRT is not installed** (`xrt-smi` absent; Fedora/secureblue is not
  in Zest's documented distros); `ulimit -l` = 8192 KB; Krackan Point is
  explicitly untested by the Zest author (though `xdna_split_default` already
  names Radeon 800M/Krackan).
- RAM: 30 GiB total, 22.35 GiB GTT shared; model weights 19.11 GiB (39.36 GiB
  with the Q8_0 engram lazily mapped). Any NPU weight copy competes with this.

## 3. Roofline: what the NPU adds

| | Radeon 860M (ours) | XDNA2 NPU (same 32-tile array in Strix Point/Halo/Krackan) |
|---|---|---|
| Array | 8 CU / 512 SP, 3.0 GHz max | 4×8 = 32 compute tiles, 1.8 GHz fixed; 64 KiB L1/tile, 512 KiB memory tile |
| Vendor peak | FP16/BF16 12.29 TF; INT8 12.29 TOPS; INT4 24.58 TOPS | INT8 8×8×8: 59 TOPS theoretical, **50 TOPS marketed** (third-party `xrt-smi validate`: **51.0 TOPS** on Ryzen AI 7 350, Krackan) |
| FP peak | FP16 measured 4.3 TF; practical prefill ceiling **~5.8 TF** (our IQ4_XS MMQ, `ROOFLINE.md`) | **BFP16 8×8×8** same 512 MAC/tile/cycle → ~59 TF theoretical; Zest's own GEMM note: 1,536×17,408×5,120 (274 GFLOP) in 13.3 ms = **20.6 TF** (FP32 sums), ~8 ms with BF16 sums = **~34 TF** (35–58 % of bfp16 peak); naive open IRON designs: 6.65 TOPS int8 / 4.64 TF bf16-via-bfp16; TileFuse W4A16 int4 AWQ g128: 5.94 TOPS |
| Memory | 128 GB/s peak, 102.3 GB/s measured | **Shared LPDDR5** — no separate bandwidth |
| Ridge point (FLOP/byte) | ~57 (5.8 TF / 102 GB/s) | ~200–330 achieved (or ~460 theoretical) |

So the NPU moves the **compute** roofline by ~3.5–6× in demonstrated large-GEMM
throughput (~10× theoretical vs our practical 5.8 TF), while the memory roof is
unchanged; decode / n = 1 gains nothing, and its 9-bit copies are larger than
IQ4_XS. External reports put NPU energy efficiency up to ~10× the iGPU (not
measured by us); Zest found its power mode made no difference.

### Amdahl for our Qwen4-35B-A3B (`pp2048@16K`, `-ub 512`, 296 t/s = 3.375 ms/token)

Ledger: dense non-expert matmuls **32 %** (1.08 ms) — claimable by a Zest-style
backend; attention 25 %, GDN 7 %, experts `MUL_MAT_ID` **14 %** (0.48 ms), rest
21 % stay GPU. With the dense 32 % moved to a 4–6× faster NPU: 3.375 → 2.47–2.56
ms → **~389–404 t/s (+31–36 %)**. Infinite NPU for those ops only: 2.295 ms →
**435 t/s (+47 %)**. Reaching ~+85 % (~550 t/s) needs an NPU `MUL_MAT_ID` for
experts too — 30B+ params, 9-bit copies ~34 GB on a 30 GB box, and ncols 16–64
per expert is a poor shape for the 512-row-block kernel. Note our GPU is 8 CU
(Strix Point 890M is 16, Halo 8060S is 40), so the NPU's relative advantage is
larger than on their devices, but the Amdahl cap stays.

## 4. What Zest actually delivered on its test devices

**Strix Point** (Ryzen AI 9 HX 370, 16-CU Radeon 890M, same 50 TOPS NPU,
Windows; technical-guide table, earlier build):

| model | GPU alone | paired gain |
|---|---:|---:|
| Qwen3.8-27B UD-IQ3_S (5,120-token prompt) | 48 t/s | **1.88×** |
| LFM2.5 2.6B Q8_0 | 899 | 1.46× |
| Qwen3-4B Q4_K_M | 492 | 1.33× |
| LFM2.5 1.2B Q8_0 | 1,986 | 1.31× |
| Granite 4.1 3B Q4_K_S | 648 | 1.30× |
| Gemma 4 E4B UD-Q4_K_XL | 356 | 1.01× |
| Qwen3-1.7B / LFM2.5 8B-A1B | — | 0.97× |
| Ornith 35B APEX-I-Mini (Qwen3.6 35B-A3B) | 207 | 0.92× |
| LFM2.5-350M Q8_0 | 6,137 | 0.89× |
| Qwen2.5-1.5B Q4_0 | 1,793 | 0.77× |

README headline through Lemonade (Qwen3.8-27B IQ3_S 2,769 tokens): 1.54×
(1.47–1.55), LFM2.6B 1.54×, Qwen3-4B 1.46×. v0.3.0 rerun (2026-11-21): 1.48–1.58×
with split off (default on Radeon 800M) vs 1.24–1.31× split on, three models.
MoE Qwen3.6 35B-A3B: Q4_K_M up to **1.31×** at 4K prompt (235 vs 202 t/s), Q8_0
1.17×; APEX 0.92×.

**Strix Halo** (Ryzen AI MAX+ 395, 40-CU Radeon 8060S, 128 GB, Arch; current
build, split on):

- Dense **1.24–1.55×**: LFM2.5 2.6B 1.55, LFM2.5 1.2B 1.49, Qwen3.8-27B Q4_K_M
  1.43, Qwen3-4B 1.39, Qwen3.8-27B IQ3_S 1.38, Qwen3.5-9B 1.29, 27B with
  20 GB cap 1.27, Qwen3.5-2B 1.25, LFM2.5-350M 1.24.
- Split off: **0.95–1.14×** (on the 40-CU GPU the NPU only ties; the row split
  is the gain).
- MoE: **0.88–0.96×** (Qwen3-Coder-30B-A3B 0.96×, Qwen3.6 35B-A3B UD-Q4_K_XL
  0.88–0.96×).
- 27B Q4_K_M needed 64 layers / **25.8 GB** of NPU copies on a 128 GB machine.

**Accuracy** (mean KLD vs GPU alone, `llama-perplexity --kl-divergence`): dense
0.0014–0.0103 (Strix Halo; Strix Point 0.0034–0.0138), MoE 0.0049–0.0110 on Halo
and up to 0.020–0.037 on Strix Point (LFM2.5 8B-A1B, gpt-oss-20b); same top
token ~94–98 %. MoE drift is attributed to 8-bit rounding of each layer's router
multiply flipping expert choices; row split halves the drift. Zest warns on MoE
and narrow models (< 2048 width) rather than refusing.

## 5. BFP16 vs BF16 vs INT8/INT4

- **BFP16 (`bfp16ebs8`)**: blocks of 8 values share one 8-bit exponent (FP32
  bias 127); each entry is a signed 8-bit two's-complement mantissa;
  `value = m/64 × 2^(e−127)`; 72 bits per 8 values = **9 bytes = 9 bits/value**.
  ~7-bit significand (similar to BF16 for the largest value), but dynamic range
  is per block: a large outlier in the 8-value block coarsens the small ones.
- **BF16**: per-value 8-bit exponent + 7-bit mantissa = 16 bits/value.
- **Why BFP16 on XDNA2/AIE2P**: the native FP matrix MAC is `bfp16ebs8` 8×8×8
  (`vmac.f` config 780, 512 MACs). BF16 8×8×8 is **emulated through BFP16**
  (`-DAIE_API_EMULATE_BFLOAT16_MMUL_WITH_BFP16`, roughly ¼-rate and still incurs
  BFP16 block rounding); XDNA1/AIE2 had native BF16 4×8×4 and no BFP16. So BFP16
  is the hardware's native FP path, not a Zest preference. Accumulators are
  FP32; outputs/partial sums can be standard BF16 (16-bit) or FP32.
- **INT8/INT4**: INT8 8×8×8 is native and gives the 50 TOPS headline; INT4 /
  MX6-style block FP can reach 1024 MACs (4×16×16) on AIE-MLv2 (~2×), though
  `aie2p` block-FP support differs and int4 needs a matching packing (AWQ g128
  etc., not IQ4_XS/Q4_K). INT8/INT4 require quantizing activations with integer
  scales/zero-points (extra conversion, typically worse drift for arbitrary
  activations); GGUF block quants map much more naturally to BFP16 blocks, one
  kernel for all quant types. Zest's `bfpq` keeps Q4_K compact and still
  multiplies in BFP16 after in-core unpack.

## 6. Weight duplication and zero-copy options

Zest duplicates weights for **format + layout + buffer ownership**, not just
transport:

1. GGUF weights (IQ4_XS 4.25 bpw) live in the GPU buffer.
2. NPU kernel wants BFP16 blocks in 64×64 tile order (512-padded rows), inside
   XRT BOs the shimDMA can stream.
3. Even `ZEST_WEIGHTS=quant` makes a compact **re-laid Q4_K copy** (~4.75 bits)
   for Q4_K only; IQ4_XS falls back to BFP16; unpack happens on 8 of 32 cores.

Possibilities for no/less duplication:

- **Shared physical allocation** (no second copy of bytes): the APU has one
  DRAM pool; XRT headers expose `xrtBOAllocUserPtr()` (4K-aligned user pointer)
  and `xrtBOExport()`/`xrtBOImport()` for cross-device handles, but whether
  `amdxdna` on kernel 7.3.8 supports userptr/import for NPU execution is
  **unverified** (a small probe could answer). GPU side: Vulkan external
  memory/dma-buf (`VK_EXT_external_memory_dma_buf` on RADV) or HIP/HSA
  userptr/fine-grained allocations; llama.cpp would need to allocate weights in
  that shared region. Saves storage, not the layout problem.
- **Share quantized layout + unpack on the NPU** (zero persistent weight copy,
  or a few-MB per-layer scratch): like `bfpq` but reading the original GGUF
  layout directly with shimDMA gather/multidim addressing and IQ4_XS/IQ3_S
  unpack kernels (`iq3s_to_bfp.cc`, `dq_q4k.cc` are templates). Costs ~20–45 %
  NPU GEMM efficiency (unpacking cores), but NPU has 3.5–6× raw headroom. The
  only sane route for expert weights later (30B+ params cannot have a 17–34 GB
  second copy on this box).
- **One hybrid layout** both devices consume (repack once at load; GPU reads it
  with acceptable indexing/unpack cost): one physical copy, but touches GPU
  kernels — research project, not configuration.
- Keep only an NPU copy and have the GPU read it: symmetric, not practical.

For our 30 GiB box the ladder is: (a) shared buffer + NPU-side unpack → zero
extra weight memory, slower NPU GEMM; (b) compact NPU-tiled quantized copy
(~2.5 GB for the ~4–5B dense params, half of BFP16, still a copy, tight);
(c) full BFP16 copy for the dense subset (~5 GB — likely too tight with long
context, and impossible for experts).

## 7. Quality-gate policy (owner, 2026-12-15)

The KLD gate is real, but **a backend change inherently changes numerics — even
Vulkan vs HIP has nonzero KLD** at the same config. The `mean KLD 0.000000 /
max ~4.3e-5 / top-p 100 %` "same-binary control" gate applies to patches within
one backend/binary (re-batching floor 0.0114 mean KLD / 2.5 % top-p). A new
backend (out-of-tree NPU, or cross-backend Vulkan vs HIP) is compared
cross-backend: report mean/median/99.9/max KLD and top-p against the same-config
baseline and against the known cross-backend drift, not against zero. BFP16
rounding still needs reporting (Zest measured 0.0014–0.0110 mean KLD dense/MoE
on Strix Halo) and MoE router-flip drift deserves attention, but it is **not**
disqualifying on its own and is not comparable to the blocked model requant
(which changed every stored weight). Earlier note that it "fails our routine
gate" is withdrawn.

## 8. Queued probe (after the overnight order; do not start during it)

1. Host bring-up: install XRT + `amdxdna` userspace on Fedora/secureblue, raise
   memlock (`user@<uid>.service` drop-in / `prlimit`), check `xrt-smi examine`.
2. Build the plugin against our tree's ggml headers (set `GGML_HEADERS` to
   `llama-fork-dual/ggml`) to see API drift from b12109; alternately use their
   pinned b12109 Vulkan release for a pure NPU capability probe.
3. Paired measurement on Qwen4: `llama-bench -dev Vulkan0,XDNA0 -ts 0,1 -ub
   2048 -b 2048 -pp 2048 -n 0` vs Vulkan alone, same-binary order-reversed,
   `ZEST_TRACE=1`, `ZEST_MAX_COPY_GB` at 1/2/4 GB inside the 27G scope;
   record layers/weights that fit, claimed-op share, `ZEST_SPLIT=0` vs `on`,
   and KLD drift vs same-config baseline (including Vulkan-HIP cross-backend
   drift as reference). Use the normal one-owner / power-profile / pairing
   rules.
4. If positive, design our own XDNA path (in-tree backend or HIP-side, shared
   or compact weights, IQ4_XS unpack) — not a Zest plugin port.

Kill criteria: XRT/plugin cannot be brought up in reasonable time; budget fits
0 layers or OOMs; paired prefill gain < 2 % on Qwen4; owner rejects the drift.

## Sources

- `/tmp/opencode/zest` (shallow clone 2026-12-14): `README.md`,
  `docs/technical-guide.md`, `specs/xdna-backend/spec.md`,
  `src/ggml-zest.cpp`, `src/npu/*`, `kernels/bfp16_gemm/*`,
  `vendor/xrt/include/xrt/xrt_bo.h`.
- `bench/docs/ROOFLINE.md`, `bench/docs/HARDWARE-gfx1152.md` (our GPU and host).
- XDNA2 ISA/format: <https://tnzr.org/xdna/isa.html>.
- Peak TOPS and BFP16/TileFuse numbers: <https://destevez.net/2026/05/getting-peak-tops-on-a-ryzen-ai-7-350-npu/>;
  <https://github.com/Jonas-Augustinus-Linus/ryzen-npu-linux/blob/main/docs/XDNA2.md>.
- Host probe 2026-12-14: `lspci`, `/dev/accel0`, `lsmod`, `free -h`, `ulimit -l`.
