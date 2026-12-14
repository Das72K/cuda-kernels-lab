| version | ms (median) | range across runs | GB/s | % of measured ceiling | % of CUB | check |
|---|---|---|---|---|---|---|
| CPU (1 core) | 7.8021 | 7.6911–8.1069 | 17.2 | — | — | PASS |
| v0 atomicAdd | 0.7178 | 0.7172–0.7197 | 187.0 | 99.6% | 100.5% | PASS |
| v1 tree interleaved | 1.7968 | 1.7954–1.7992 | 74.7 | 39.8% | 40.2% | PASS |
| v2 tree strided | 1.2596 | 1.2573–1.2864 | 106.6 | 56.7% | 57.3% | PASS |
| v3 tree sequential | 1.2154 | 1.2144–1.2175 | 110.4 | 58.8% | 59.3% | PASS |
| v4 first add on load | 0.7285 | 0.7267–0.7286 | 184.2 | 98.1% | 99.0% | PASS |
| v5 warp shuffle | 0.7260 | 0.7257–0.7265 | 184.9 | 98.5% | 99.3% | PASS |
| CUB DeviceReduce::Sum | 0.7211 | 0.7210–0.7409 | 186.1 | 99.1% | 100.0% | PASS |
