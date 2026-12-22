# Exact-score oracle on fixed dimension-split candidates

All 3,490 queries, 8 workers, 64 global probes. Distributed IVF overlap 95.87%, labeled recall 54.16%. The oracle reranks only the union of returned IDs with the original full-vector FP32 dot product. The previous candidate counts and cutoff results reproduce exactly. The oracle is a diagnostic and would require additional information in a real deployment.

## contiguous

| L | Coverage % | Cutoff overlap % | Oracle overlap % | Cutoff recall % | Oracle recall % | Oracle top1 % | IVF agreement % |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 10 | 76.66 | 43.15 | 76.66 | 41.97 | 51.41 | 93.87 | 78.63 |
| 25 | 88.55 | 54.16 | 88.55 | 46.33 | 53.26 | 96.53 | 91.41 |
| 50 | 92.80 | 61.68 | 92.80 | 48.74 | 53.94 | 97.16 | 96.15 |
| 100 | 94.75 | 68.26 | 94.75 | 50.98 | 54.09 | 97.39 | 98.46 |
| 122 | 95.10 | 70.02 | 95.10 | 51.21 | 54.09 | 97.39 | 98.88 |
| 200 | 95.51 | 73.95 | 95.51 | 51.86 | 54.12 | 97.45 | 99.46 |
| 500 | 95.81 | 80.34 | 95.81 | 52.55 | 54.16 | 97.48 | 99.89 |
| 1000 | 95.87 | 84.31 | 95.87 | 53.31 | 54.16 | 97.48 | 99.99 |

## rotation

| L | Coverage % | Cutoff overlap % | Oracle overlap % | Cutoff recall % | Oracle recall % | Oracle top1 % | IVF agreement % |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 10 | 78.92 | 45.85 | 78.92 | 43.27 | 52.47 | 94.61 | 81.00 |
| 25 | 90.00 | 57.11 | 90.00 | 48.05 | 53.57 | 96.79 | 92.92 |
| 50 | 93.57 | 64.72 | 93.57 | 49.98 | 53.90 | 97.28 | 96.95 |
| 100 | 95.04 | 70.79 | 95.04 | 51.54 | 54.07 | 97.42 | 98.78 |
| 122 | 95.28 | 72.52 | 95.28 | 51.90 | 54.07 | 97.45 | 99.10 |
| 200 | 95.62 | 76.30 | 95.62 | 52.54 | 54.16 | 97.45 | 99.59 |
| 500 | 95.85 | 81.98 | 95.85 | 53.10 | 54.16 | 97.48 | 99.92 |
| 1000 | 95.87 | 85.63 | 95.87 | 53.41 | 54.16 | 97.48 | 99.99 |

