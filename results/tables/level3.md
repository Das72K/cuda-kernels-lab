| version | ms (median) | range across runs | GFLOPS | % of FP32 ceiling | % of cuBLAS | max err | check |
|---|---|---|---|---|---|---|---|
| CPU (1 core, ikj) | 1602.746 | 1594.252–1675.160 | 11 | — | — | 3.8e-05 | PASS |
| v0 naive (uncoalesced) | 85.599 | 85.550–86.100 | 201 | 1.5% | 2.4% | 0.0e+00 | PASS |
| v1 naive (coalesced) | 20.268 | 20.173–20.278 | 848 | 6.5% | 10.3% | 0.0e+00 | PASS |
| v2 tiled (shared mem) | 15.563 | 15.483–15.569 | 1104 | 8.4% | 13.5% | 0.0e+00 | PASS |
| v3 register tiling 4x4 | 3.103 | 3.102–3.107 | 5537 | 42.3% | 67.2% | 0.0e+00 | PASS |
| v4 float4 + transposed A | 2.950 | 2.949–2.966 | 5823 | 44.5% | 70.6% | 0.0e+00 | PASS |
| v5 8x8 tile, float4 | 2.292 | 2.290–2.296 | 7495 | 57.2% | 91.0% | 0.0e+00 | PASS |
| v6 8x8, conflict-free B | 2.119 | 2.113–2.120 | 8107 | 61.9% | 98.6% | 0.0e+00 | PASS |
| cuBLAS sgemm (reference) | 2.084 | 2.084–2.140 | 8242 | 62.9% | 100.0% | 0.0e+00 | PASS |
| cuBLAS TF32 Tensor Cores | 1.350 | 1.347–1.353 | 12725 | — | 154.4% | 2.0e-02 | PASS |
