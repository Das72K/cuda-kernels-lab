| Level | Workload | Bound by | Best own kernel | vs library | vs measured ceiling |
|---|---|---|---|---|---|
| 1 Vector add | 100M floats | memory | 175 GB/s | — | 93% of 188 GB/s |
| 2 Reduction | 33.6M ints | memory | v5: 185 GB/s | 99% of CUB | 98% of 188 GB/s |
| 3 SGEMM | n = 2048, FP32 | compute | v6: 8.11 TFLOPS | 99% of cuBLAS | 62% of 13.1 TFLOPS |
| 4 Gaussian blur 7×7 | 8.3 MP image | memory | v4: 0.46 ms (143 GB/s eff.) | 2.3× NPP speed | 76% of 188 GB/s |

Ceilings measured on this GPU by `bench/peak.cu`: DRAM 187.8 GB/s (best read test), FP32 13.10 TFLOPS (FMA test). All values: median across 3 full runs.
