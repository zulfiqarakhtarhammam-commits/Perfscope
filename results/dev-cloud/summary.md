# PerfScope results on the development machine (Qwen3-0.6B)

Measured on 2 December 2026 on a cloud virtual machine: Intel Xeon, 2 cores, AVX-512 and AMX, 8 GB RAM, no GPU.
Measured peaks: 13.8 GB/s and 171 GFLOP/s with 1 thread, 21.8 GB/s and 224 GFLOP/s with 2 threads.
E1 used 10 prompts x 3 repeats; E2 to E7 used the short protocol (4 prompts, 1 repeat).
These are the numbers in the presentation. Your laptop writes its own results to results/summary.md.

## Optimisation ladder (E1)

| Step | Configuration | Tokens/s | Speedup vs C0 | Gain vs previous | Decode tok/s | TTFT (s) | GB/s | Detector |
|---|---|---|---|---|---|---|---|---|
| C0 | PyTorch CPU 1T FP32 | 3.63 | 1.00 | 1.00 | 3.85 | 2.182 | 9.5 | Serial-bound (CPU) |
| C1 | PyTorch CPU 2T FP32 | 5.62 | 1.55 | 1.55 | 5.96 | 1.394 | 14.7 | Memory-bound decoding |
| C2 | llama.cpp CPU 2T 4-bit | 15.61 | 4.30 | 2.78 | 17.35 | 0.826 | 7.4 | No single limit |

## CPU scaling (E2)

PyTorch FP32: Amdahl P = 0.707; 1T x1.00 (eff 100 %), 2T x1.55 (eff 77 %)
llama.cpp 4-bit: Amdahl P = 0.800; 1T x1.00 (eff 100 %), 2T x1.67 (eff 83 %)
Gustafson (one request per thread): serial fraction s = -0.098; 1T x1.00, 2T x2.10

## Precision (E3)

| Configuration | Decode tok/s | GB per token | Perplexity | Quiz |
|---|---|---|---|---|
| PyTorch CPU 2T FP32 | 5.96 | 2.38 | 15.234 | 97.5 % |
| PyTorch CPU 2T INT8 | 13.97 | 0.60 | 57.863 | 35.0 % |
| llama.cpp CPU 2T F16 | 8.86 | 1.19 | 15.012 | 97.5 % |
| llama.cpp CPU 2T 8-bit | 21.03 | 0.63 | 15.070 | 97.5 % |
| llama.cpp CPU 2T 4-bit | 17.35 | 0.39 | 15.041 | 97.5 % |

## Batching (E4)

| Requests | Total tok/s | Per request tok/s | TTFT (s) | Gain |
|---|---|---|---|---|
| 1 | 17.35 | 17.35 | 0.826 | 1.00 |
| 2 | 22.29 | 11.15 | 1.564 | 1.28 |
| 4 | 33.23 | 8.31 | 3.228 | 1.92 |
| 8 | 49.39 | 6.18 | 6.250 | 2.85 |

## Prompt length (E5)

| Prompt tokens | TTFT (s) | Prefill tok/s | Decode tok/s |
|---|---|---|---|
| 128 | 0.459 | 278.7 | 18.71 |
| 256 | 0.826 | 309.9 | 17.35 |
| 512 | 1.690 | 303.0 | 16.23 |
| 1024 | 4.389 | 233.3 | 12.24 |
| 2048 | 10.962 | 186.8 | 7.20 |

## Bottleneck detector validation (E6)

| Created on purpose | Configuration | Detected | Correct |
|---|---|---|---|
| Serial-bound (CPU) | PyTorch CPU 1T FP32 | Serial-bound (CPU) | yes |
| CPU interference | llama.cpp CPU 1T 4-bit | CPU interference | yes |
| Memory-bound decoding | llama.cpp CPU 2T F16 | No single limit | no |

## Monitoring overhead (E7)

| Monitor | Decode tok/s | Change |
|---|---|---|
| off | 16.84 | +0.0 % |
| 1 Hz | 16.99 | -0.8 % |
| 10 Hz | 16.02 | +4.9 % |
