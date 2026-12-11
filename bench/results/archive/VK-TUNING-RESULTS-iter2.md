vk-tune iteration 2 - MoE stream efficiency: measured, tile changed, rejected
===========================================================================
Tree: reverted to origin/vk-tune 66a923970 (iteration 1). The experiment diff is in
results/vk-tune2-narrow-tile-rejected.diff (not committed).

1. DRAM measurement (amdgpu_top -J -s 100, results/vk-tune-dram-probe.sh + -iq4xs.csv)
   workload: the single iq4_xs MoE op (m=512 n=512 k=2048, 256 experts, 8 used), repeated
   - peak GFX activity seen: 66% (harness idles between invocations), sclk 2.17 GHz
   - at 66%: DRAM read 24.1 GB/s, write 2.1 GB/s  -> duty-corrected ~36 / 3.2 GB/s
   - the op streams 142.6 MB; at the harness's 4.79 ms that is 29.8 GB/s if every
     weight byte is read exactly once. Measured 30-36 GB/s  => read-once, NO 2x burst
     inflation from the 32 B-per-K-iteration row step.
   - write side matches dst (8.4 MB/op = 1.75 GB/s) + q8_1 staging, so the counter is sane.
   - whole-arm (server, 64K): dram_read 28.7-28.9 GB/s average at 95-96% gpu duty.
   - cross-type sweep (n_mats=128, m=768, n=512, k=2048, 32 rows/expert):
       q2_K 6.49 ms / 64.5 MB   q4_0 3.95 ms / 113 MB   iq4_xs 4.53 ms / 107 MB
     time tracks elements x unpack cost, not bytes => the op is not DRAM-bound.
   Conclusion: the 64-byte-burst hypothesis is falsified. Traffic = weights; the gap to
   the ~105 GB/s the matvec path reaches is a *rate* limit (barrier/latency), not traffic.

2. Narrow-rows MUL_MAT_ID tile (implemented, measured, rejected)
   Tile: opt-in 4th cm1-int ID pipeline, BM=128, BN<=64, own BK_STEP specialization
   constant (constant_id 13), selected when rows_per_expert <= BN. Correctness
   1518/1518; KLD identical to the control (mean -0.000000, max 4.3e-5, top-p 100%).

   single-op harness (medians, 2-3 runs; base = committed m tile 64x64):
     config                     gate_up      down
     base 64x64  bk2             4818 us     5232 us
     128x32      bk4             4758        5557
     128x32      bk2             4508 (-6.4%) 5111 (-2.3%)
      64x32      bk2             4584        5205
     256x32      bk2             4514        6313
     128x64      bk2             4231 (-12.2%) 5453 (+4.2%)

   server 64K prefill, per-op medians (GGML_VK_PERF_LOGGER, blocks 40+):
     build                       gate_up      down
     base (pre-iter1)            2824 us      3338 us
     committed tip (iter1)       2509 us      3258 us
     128x32 bk2                  2802 (+11.7%) 3698 (+13.5%)
     128x64 bk2                  2405 ( -4.1%) 3473 ( +6.6%)

   end-to-end 64K, same session, stock balanced, interleaved:
     base-a 237.0 pp / 245.6 s gpu    base-b 238.9 / 247.2
     build  128x32 235.2 (logger) / 250.5   234.3 clean / 247.2
     build  128x64 222.4 (logger) / 241.5
   -> the harness says BN=32 wins by 6-12%; the server says it loses 12-14%. BN=64 is
   -4.1% on the gate_up and +6.6% on the down projection: a wash on GPU time.
   The harness's single-op loop (12 duplicate dispatches, uniform random ids) over-
   predicts the cost of wide-tile padding; the server is the only arbiter.
   Net: no change carried. The op-level win available is < 4% on one of two ops =
   ~0.5% e2e, below this protocol's ~1.5-2% resolution.

3. Plateau statement
   MoE is 17.7% of 64K prefill (gate_up 11.1 + down 6.6). After iteration 1 it streams
   each weight byte once at 57 / 46 GB/s of the ~105 GB/s the matvec path demonstrates.
   Every tile/step knob (s/m/l/narrow x BK_STEP 1/2/4 x BM 64/128/256) is within +-6% and
   the two shapes disagree in sign. Further MoE work needs a different kernel structure
   (K-parallel/persistent workgroups or a matvec-style row streamer), not tile tuning.

4. Next target: LIGHTNING_INDEXER + TOP_K (14% of 64K prefill and rising with depth)
   deep blocks: indexer 239 ms/block (11.8%), TOP_K 45 ms (2.2%), TOP_K_MASK 20 ms (1%)
   at the last block indexer 365 ms + TOP_K 78 ms vs FA 426 ms.
   Mechanism: ggml_vk_lightning_indexer dispatches one WG per (64 keys x 8 tokens) tile
   (grid = ceil(n_kv/64) x ceil(n_tokens/8) x n_streams = 1024 x 64 x 1 at 64K = 65536 WGs
   per call, 10 calls per ubatch), f16 q.k dots over the index head dim with a mask add;
   then TOP_K over ~16k keys and TOP_K_MASK. No roofline model exists for any of the three.
