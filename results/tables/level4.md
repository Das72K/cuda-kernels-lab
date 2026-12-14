| version | ms (median) | range across runs | effective GB/s | % of DRAM ceiling | % of NPP speed | max err | check |
|---|---|---|---|---|---|---|---|
| CPU (1 core) | 121.012 | 120.526–125.949 | 0.5 | — | — | 0.0e+00 | PASS |
| v0 naive | 1.052 | 0.996–1.104 | 63.1 | 33.6% | 102.0% | 3.0e-07 | PASS |
| v1 constant-memory weights | 0.547 | 0.543–0.562 | 121.4 | 64.7% | 196.5% | 3.0e-07 | PASS |
| v2 shared tile + halo | 0.694 | 0.692–0.710 | 95.6 | 50.9% | 154.3% | 3.0e-07 | PASS |
| v3 separable, 2 passes | 0.730 | 0.730–0.762 | 90.9 | 48.4% | 146.3% | 4.8e-07 | PASS |
| v4 separable, fused smem | 0.464 | 0.462–0.505 | 143.0 | 76.1% | 230.3% | 4.8e-07 | PASS |
| NPP FilterBorder 7x7 | 1.069 | 1.068–1.125 | 62.1 | 33.1% | 100.0% | 3.0e-07 | PASS |
