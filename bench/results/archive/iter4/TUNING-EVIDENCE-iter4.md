# Tuning evidence: iter4

Generated 2026-12-11T12:47:46+05:30
BASE_BIN=/var/home/fine/llama-swap/bench/direct/src/llama-igpu/build/bin/llama-server
TEST_BIN=/var/home/fine/llama-swap/bench/direct/src/llama-tune4/build/bin/llama-server
MODEL=/var/home/fine/gitclones/llama.cpp/models/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
DEEP=0 OP=FLASH_ATTN_EXT REPS=2 FLOOR=0

startup base rc=0 (log /var/home/fine/llama-swap/bench/direct/results/logs/server-smoke-iter4-base.log)
startup test rc=0 (log /var/home/fine/llama-swap/bench/direct/results/logs/server-smoke-iter4-test.log)
llama-bench base-r1 rc=0 (log /var/home/fine/llama-swap/bench/direct/results/logs/llama-bench-ev-iter4-base-r1.log)
  | qwen4exp 35B.A3B IQ4_XS - 4.25 bpw |  39.36 GiB |    56.38 B | Vulkan     | 999 |   q8_0 |   q8_0 |   1 | per_layer_token_embd=CPU |       mmap | on         |   pp512 @ d8192 |        290.68 ± 1.42 |
  | qwen4exp 35B.A3B IQ4_XS - 4.25 bpw |  39.36 GiB |    56.38 B | Vulkan     | 999 |   q8_0 |   q8_0 |   1 | per_layer_token_embd=CPU |       mmap | on         |   tg128 @ d8192 |         22.93 ± 0.05 |
  | qwen4exp 35B.A3B IQ4_XS - 4.25 bpw |  39.36 GiB |    56.38 B | Vulkan     | 999 |   q8_0 |   q8_0 |   1 | per_layer_token_embd=CPU |       mmap | on         |  pp512 @ d16384 |        264.03 ± 2.41 |
  | qwen4exp 35B.A3B IQ4_XS - 4.25 bpw |  39.36 GiB |    56.38 B | Vulkan     | 999 |   q8_0 |   q8_0 |   1 | per_layer_token_embd=CPU |       mmap | on         |  tg128 @ d16384 |         22.00 ± 0.06 |
llama-bench test-r1 rc=0 (log /var/home/fine/llama-swap/bench/direct/results/logs/llama-bench-ev-iter4-test-r1.log)
  | qwen4exp 35B.A3B IQ4_XS - 4.25 bpw |  39.36 GiB |    56.38 B | Vulkan     | 999 |   q8_0 |   q8_0 |   1 | per_layer_token_embd=CPU |       mmap | on         |   pp512 @ d8192 |        285.03 ± 1.24 |
  | qwen4exp 35B.A3B IQ4_XS - 4.25 bpw |  39.36 GiB |    56.38 B | Vulkan     | 999 |   q8_0 |   q8_0 |   1 | per_layer_token_embd=CPU |       mmap | on         |   tg128 @ d8192 |         22.70 ± 0.04 |
  | qwen4exp 35B.A3B IQ4_XS - 4.25 bpw |  39.36 GiB |    56.38 B | Vulkan     | 999 |   q8_0 |   q8_0 |   1 | per_layer_token_embd=CPU |       mmap | on         |  pp512 @ d16384 |        263.13 ± 2.47 |
  | qwen4exp 35B.A3B IQ4_XS - 4.25 bpw |  39.36 GiB |    56.38 B | Vulkan     | 999 |   q8_0 |   q8_0 |   1 | per_layer_token_embd=CPU |       mmap | on         |  tg128 @ d16384 |         21.98 ± 0.02 |
llama-bench test-r2 rc=0 (log /var/home/fine/llama-swap/bench/direct/results/logs/llama-bench-ev-iter4-test-r2.log)
  | qwen4exp 35B.A3B IQ4_XS - 4.25 bpw |  39.36 GiB |    56.38 B | Vulkan     | 999 |   q8_0 |   q8_0 |   1 | per_layer_token_embd=CPU |       mmap | on         |   pp512 @ d8192 |        282.33 ± 0.31 |
  | qwen4exp 35B.A3B IQ4_XS - 4.25 bpw |  39.36 GiB |    56.38 B | Vulkan     | 999 |   q8_0 |   q8_0 |   1 | per_layer_token_embd=CPU |       mmap | on         |   tg128 @ d8192 |         22.37 ± 0.03 |
  | qwen4exp 35B.A3B IQ4_XS - 4.25 bpw |  39.36 GiB |    56.38 B | Vulkan     | 999 |   q8_0 |   q8_0 |   1 | per_layer_token_embd=CPU |       mmap | on         |  pp512 @ d16384 |        257.63 ± 3.56 |
  | qwen4exp 35B.A3B IQ4_XS - 4.25 bpw |  39.36 GiB |    56.38 B | Vulkan     | 999 |   q8_0 |   q8_0 |   1 | per_layer_token_embd=CPU |       mmap | on         |  tg128 @ d16384 |         21.44 ± 0.21 |
llama-bench base-r2 rc=0 (log /var/home/fine/llama-swap/bench/direct/results/logs/llama-bench-ev-iter4-base-r2.log)
  | qwen4exp 35B.A3B IQ4_XS - 4.25 bpw |  39.36 GiB |    56.38 B | Vulkan     | 999 |   q8_0 |   q8_0 |   1 | per_layer_token_embd=CPU |       mmap | on         |   pp512 @ d8192 |        282.70 ± 1.98 |
  | qwen4exp 35B.A3B IQ4_XS - 4.25 bpw |  39.36 GiB |    56.38 B | Vulkan     | 999 |   q8_0 |   q8_0 |   1 | per_layer_token_embd=CPU |       mmap | on         |   tg128 @ d8192 |         22.61 ± 0.04 |
  | qwen4exp 35B.A3B IQ4_XS - 4.25 bpw |  39.36 GiB |    56.38 B | Vulkan     | 999 |   q8_0 |   q8_0 |   1 | per_layer_token_embd=CPU |       mmap | on         |  pp512 @ d16384 |        267.48 ± 2.21 |
  | qwen4exp 35B.A3B IQ4_XS - 4.25 bpw |  39.36 GiB |    56.38 B | Vulkan     | 999 |   q8_0 |   q8_0 |   1 | per_layer_token_embd=CPU |       mmap | on         |  tg128 @ d16384 |         22.02 ± 0.09 |
KLD control rc=0 (log /var/home/fine/llama-swap/bench/direct/results/logs/kld-iter4-ctl.log)
KLD test rc=0 (log /var/home/fine/llama-swap/bench/direct/results/logs/kld-iter4.log)
## kld-iter4-ctl-summary.txt
chunk             PPL               ln(PPL(Q)/PPL(base))          KL Divergence              Δp RMS            Same top p
Mean PPL(Q)                   :   1.983377 ±   0.112101
Mean PPL(base)                :   1.983377 ±   0.112101
Mean ln(PPL(Q)/PPL(base))     :  -0.000000 ±   0.000007
Mean PPL(Q)/PPL(base)         :   1.000000 ±   0.000007
Mean PPL(Q)-PPL(base)         :  -0.000000 ±   0.000013
Mean    KLD:   0.000000 ±   0.000000
Maximum KLD:   0.000046
99.9%   KLD:   0.000044
Median  KLD:  -0.000000
Same top p: 100.000 ± 0.000 %
## kld-iter4-summary.txt
chunk             PPL               ln(PPL(Q)/PPL(base))          KL Divergence              Δp RMS            Same top p
Mean PPL(Q)                   :   1.983377 ±   0.112101
Mean PPL(base)                :   1.983377 ±   0.112101
Mean ln(PPL(Q)/PPL(base))     :  -0.000000 ±   0.000007
Mean PPL(Q)/PPL(base)         :   1.000000 ±   0.000007
Mean PPL(Q)-PPL(base)         :  -0.000000 ±   0.000013
Mean    KLD:   0.000000 ±   0.000000
Maximum KLD:   0.000046
99.9%   KLD:   0.000044
Median  KLD:  -0.000000
Same top p: 100.000 ± 0.000 %
PPL base rc=0 (log /var/home/fine/llama-swap/bench/direct/results/logs/ppl-iter4-base-16k.log)
1.20.353.394 I Final estimate: PPL = 1.3573 +/- 0.01643
PPL test rc=0 (log /var/home/fine/llama-swap/bench/direct/results/logs/ppl-iter4-test-16k.log)
1.20.963.273 I Final estimate: PPL = 1.3573 +/- 0.01643
test-backend-ops rc=0 (log results/tuning-test-ev-iter4.txt)
  Skipping CPU backend
2/2 backends passed
[1;32mOK[0m
perf base d=8192 rc=0 (log /var/home/fine/llama-swap/bench/direct/results/logs/llama-bench-ev-iter4-perf-base-8192.log)
parsed 49 pipelines, 1.6s total
  MUL_MAT_ID iq4_xs 311051 18.9% 2153.5
  MUL_MAT q8_0 226413 13.8% 3687.9
  FLASH_ATTN_EXT 212328 12.9% 3438.8
  MUL_MAT q5_K 203446 12.4% 3799.1
  MUL_MAT_ID q4_K 177090 10.8% 1889.9
  GATED_DELTA_NET 88986 5.4% 
  MUL_MAT q6_K 70840 4.3% 2390.2
  MUL 62806 3.8% 
  RMS_NORM_MUL 39112 2.4% 
  HC_POST_SIGMOID_GATE SIGMOID 29443 1.8% 
  DSV4_HC_PRE 29085 1.8% 
  CONCAT 23862 1.5% 
## FA per-op base d=8192
FLASH_ATTN_EXT dst(256,16,512,1),  q(256,512,16,1),  k(256,8704,2,1),  v(256,8704,2,1),  m(8704,512,1,1): 10 x 21232.8 us = 212328 us (3438.76 GFLOPS/s)
perf test d=8192 rc=0 (log /var/home/fine/llama-swap/bench/direct/results/logs/llama-bench-ev-iter4-perf-test-8192.log)
parsed 49 pipelines, 1.6s total
  MUL_MAT_ID iq4_xs 312412 19.0% 2144.1
  MUL_MAT q8_0 224943 13.7% 3656.5
  FLASH_ATTN_EXT 209700 12.8% 3481.9
  MUL_MAT q5_K 203290 12.4% 3802.0
  MUL_MAT_ID q4_K 176471 10.7% 1896.5
  GATED_DELTA_NET 89464 5.4% 
  MUL_MAT q6_K 68965 4.2% 2455.2
  MUL 62138 3.8% 
  RMS_NORM_MUL 39466 2.4% 
  HC_POST_SIGMOID_GATE SIGMOID 30137 1.8% 
  DSV4_HC_PRE 29704 1.8% 
  CONCAT 23901 1.5% 
## FA per-op test d=8192
FLASH_ATTN_EXT dst(256,16,512,1),  q(256,512,16,1),  k(256,8704,2,1),  v(256,8704,2,1),  m(8704,512,1,1): 10 x 20970 us = 209700 us (3481.86 GFLOPS/s)
perf base d=16384 rc=0 (log /var/home/fine/llama-swap/bench/direct/results/logs/llama-bench-ev-iter4-perf-base-16384.log)
parsed 49 pipelines, 1.8s total
  FLASH_ATTN_EXT 369945 20.5% 3831.2
  MUL_MAT_ID iq4_xs 304667 16.9% 2198.6
  MUL_MAT q8_0 220724 12.2% 3764.4
  MUL_MAT q5_K 200939 11.1% 3846.5
  MUL_MAT_ID q4_K 172936 9.6% 1935.3
  GATED_DELTA_NET 88499 4.9% 
  MUL_MAT q6_K 66376 3.7% 2550.9
  MUL 61276 3.4% 
  RMS_NORM_MUL 38767 2.2% 
  HC_POST_SIGMOID_GATE SIGMOID 31122 1.7% 
  DSV4_HC_PRE 29759 1.7% 
  CONCAT 23175 1.3% 
## FA per-op base d=16384
FLASH_ATTN_EXT dst(256,16,512,1),  q(256,512,16,1),  k(256,16896,2,1),  v(256,16896,2,1),  m(16896,512,1,1): 10 x 36994.5 us = 369945 us (3831.22 GFLOPS/s)
perf test d=16384 rc=0 (log /var/home/fine/llama-swap/bench/direct/results/logs/llama-bench-ev-iter4-perf-test-16384.log)
parsed 49 pipelines, 1.8s total
  FLASH_ATTN_EXT 407584 22.2% 3477.4
  MUL_MAT_ID iq4_xs 305039 16.6% 2195.9
  MUL_MAT q8_0 220917 12.0% 3760.3
  MUL_MAT q5_K 202281 11.0% 3820.9
  MUL_MAT_ID q4_K 173337 9.4% 1930.8
  GATED_DELTA_NET 89099 4.8% 
  MUL_MAT q6_K 65225 3.5% 2595.9
  MUL 61441 3.3% 
  RMS_NORM_MUL 38939 2.1% 
  HC_POST_SIGMOID_GATE SIGMOID 29778 1.6% 
  DSV4_HC_PRE 29170 1.6% 
  CONCAT 23456 1.3% 
## FA per-op test d=16384
FLASH_ATTN_EXT dst(256,16,512,1),  q(256,512,16,1),  k(256,16896,2,1),  v(256,16896,2,1),  m(16896,512,1,1): 10 x 40758.4 us = 407584 us (3477.42 GFLOPS/s)

Evidence written to /var/home/fine/llama-swap/bench/direct/results/TUNING-EVIDENCE-iter4.md
