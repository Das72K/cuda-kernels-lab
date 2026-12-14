| test | ms (median) | range across runs | result | % of 192 GB/s spec |
|---|---|---|---|---|
| copy (read + write) | 6.149 | 6.137–6.464 | 174.6 GB/s | 90.9% |
| read-only | 2.860 | 2.859–3.000 | 187.7 GB/s | 97.8% |
| copy unrolled x4 | 6.165 | 6.164–6.166 | 174.2 GB/s | 90.7% |
| read-only unrolled x4 | 2.859 | 2.859–2.863 | 187.8 GB/s | 97.8% |
| FMA (FP32) | 2.460 | 2.452–2.460 | 13.10 TFLOPS | — |
