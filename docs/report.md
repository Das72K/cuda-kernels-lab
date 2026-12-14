<!-- Source of docs/report.pdf: run scripts/build_report.sh. Title, author and abstract are in docs/report-meta.yaml. -->

# Introduction

<!-- ~0.4 page. The question, why it matters, what is new for the reader. -->

**Question.** How close can hand-written CUDA kernels get to NVIDIA's libraries (cuBLAS, CUB, NPP) on a
consumer laptop GPU, and which measurements explain the gap at each step?

TODO: 3–4 sentences of motivation (kernels as the building blocks of ML and robotics workloads; libraries as
the reference; the value of explaining *why* a version is fast, not only *that* it is).

**Contributions.**

- A measurement method with *measured* ceilings rather than datasheet peaks (Section 2).
- Four kernels, each compared with an NVIDIA library: vector add, reduction, SGEMM, 7×7 Gaussian blur.
- A profile-guided SGEMM case study, v0 → v6, where every step is motivated by one Nsight Compute metric (Section 4).

# Setup and method

<!-- ~1 page. This section is what makes the numbers trustworthy. -->

## Hardware and software

| Item | Value |
|---|---|
| GPU | NVIDIA GeForce RTX 4050 Laptop GPU, sm_89, 20 SMs, 6 GB, 24 MB L2 |
| Memory | 96-bit GDDR6, 192 GB/s theoretical |
| Software | CUDA 13.3, WSL Ubuntu 24.04, gcc 13, Release builds with `-lineinfo` |
| Power | AC power for all runs (recorded in `results/env.txt`) |

## Measured ceilings

TODO: table from `peak_bench` (copy bandwidth, FMA rate) and one sentence on why the measured FP32 rate is
above the driver-clock "theoretical" peak (sustained boost clock ≈ 2.58 GHz vs 2.055 GHz reported).
Use ONE FP32 ceiling value everywhere in the report.

## Timing method

TODO: 500 ms GPU warm-up; 15 trials per run, median and p10/p90; median across 3 full runs, error bars
min–max; GPU measured before CPU; correctness against the library on every run.

## Measurement pitfalls

| Pitfall | Effect seen | Mitigation |
|---|---|---|
| TODO (from README "Method and measurement pitfalls") | | |
| Nsight Compute distorts timings | cuBLAS at n = 512: 5.5 → 2.1 TFLOPS under ncu | Timings from normal runs only, metrics from ncu only |

# Memory-bound kernels

<!-- ~1 page. Short: these reach the ceiling, so the interesting point is *why* further work cannot help. -->

## Vector add

TODO: bandwidth vs size; ~91–96% of the measured ceiling; the L2-resident regime at small sizes.

## Reduction

TODO: v0–v5 vs CUB, all fast versions at ~185 GB/s ≈ 99% of the measured ceiling; why the warp-shuffle step
gives 1.00× (compute optimizations cannot show up in a memory-bound kernel).

![Level 2 ladder](../results/plots/level2_ladder.png){ width=75% }

## Gaussian blur (7×7)

TODO: v0–v4 vs NPP; separable filter; the traffic model that predicted v3's time before running it.

# Case study: SGEMM

<!-- ~2 pages. The core of the report. -->

## The optimization ladder

TODO: table v0–v6 from the final run (ms, GFLOPS, % of cuBLAS, % of FP32 ceiling), cuBLAS FP32 and TF32 rows.

![Level 3 ladder](../results/plots/level3_ladder.png){ width=80% }

## v4: shared-memory bound, not occupancy bound

| Metric (n = 2048) | v4 | cuBLAS `ampere_sgemm_64x64_nn` |
|---|---|---|
| Threads per block / outputs per thread | 256 / 4×4 | 64 / 8×8 |
| Registers / achieved occupancy | 56 / 65% | 126 / 32% |
| L1/TEX throughput | 85.6% | 62.4% |
| Cycles per issued instruction | 13.9 | 5.2 |
| Top stalls | MIO throttle 3.34, barrier 2.40 | almost none |

TODO: explain FMAs per shared load (v4: 8 per `LDS.128`; 8×8 tile: 16). Nsight's hint was to raise
occupancy (est. +15.6%); the data said the opposite. Cite Volkov (2010).

## v5: 8×8 register tile

TODO: 128×128 block tile, 127 registers, 0 spills, occupancy halved to 32%; 71% → 91% of cuBLAS;
MIO throttle 3.34 → 0.50. New problem: 33.5 M shared-load bank conflicts, L1/TEX still at 83%.

## v6: conflict-free B fragment

TODO: bank diagram or table (v5: stride 8 floats, 16 float4s on 4 bank groups; v6: two groups 64 apart,
256 contiguous bytes); conflicts 33.5 M → 0; L1/TEX 83% → 59%; 91% → ~99% of cuBLAS.

## Size sweep: wave quantization and split-K

![Level 3 sweep](../results/plots/level3_sweep.png){ width=80% }

| n | Blocks (n/128)² | Waves (40 concurrent) | Bound | v6 GFLOPS(n) / GFLOPS(2048) |
|---|---|---|---|---|
| 512 | 16 | 0.4 | — | TODO |
| 1024 | 64 | 1.6 | 80% | TODO (~80%) |
| 2048 | 256 | 6.4 | 91% | 100% |
| 4096 | 1024 | 25.6 | 98% | TODO |

TODO: cuBLAS avoids the small-size penalty with smaller tiles and split-K (grid.z = 2 at n = 512,
7 at n = 1024, from `results/profile/level3_matmul.csv`).

# Discussion and limits

<!-- ~0.5 page. Honest limits make the rest believable. -->

- **What transferred:** TODO (measure the ceiling first; one metric per step; distrust profiler hints).
- **Remaining SGEMM stalls:** long scoreboard 0.95, barrier 0.84, the target of double buffering (future v7).
- **Limits:** one GPU; laptop clocks vary with temperature and power; square matrices with n % 128 = 0;
  FP32 SIMT only (Tensor Cores via cuBLAS TF32 reach ~1.55×); cuBLAS was profiled through its public API,
  so its kernel choice may differ on other GPUs.

# Conclusion

TODO: 3–4 sentences.

# References

1. V. Volkov, "Better Performance at Lower Occupancy," GPU Technology Conference, 2010.
2. S. Williams, A. Waterman, D. Patterson, "Roofline: An Insightful Visual Performance Model for Multicore
   Architectures," *Communications of the ACM*, 52(4), 2009.
3. NVIDIA, *Nsight Compute Profiling Guide*, <https://docs.nvidia.com/nsight-compute/ProfilingGuide/>.
4. NVIDIA, *CUDA C++ Best Practices Guide*, <https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/>.
5. NVIDIA, CUTLASS, <https://github.com/NVIDIA/cutlass>.

Code, raw results and the scripts that regenerate every table and figure:
<https://github.com/Das72K/cuda-kernels-lab>.
