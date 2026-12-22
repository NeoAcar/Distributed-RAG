# Healthy query-mean parity and one-worker dropouts

All 3,490 evaluation queries, 64 spherical global probes. Eight normal workers use negative half squared Euclidean scores with shifted query q_i - q_mean. The ninth worker stores the sum of document slices and returns dot(q_mean, parity). Their full score sum preserves Euclidean ranking up to a query-only constant. On dropout, the already issued queries are retained and the lost contribution is ignored. No failure-aware query rewrite or extra refinement round is used. Payload is modeled with uint32 IDs.

## contiguous

| Scheme | L | Healthy coverage % | Healthy overlap % | Healthy recall % | Healthy oracle recall % | Mean recall after regular-worker loss % | Worst regular-worker loss recall % | Parity-worker loss recall % | Healthy bytes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| euclidean | 10 | 87.73 | 63.88 | 49.84 | 53.50 | 49.14 | 48.96 | — | 4,640 |
| euclidean | 25 | 93.16 | 73.36 | 51.66 | 54.30 | 51.16 | 50.91 | — | 5,600 |
| euclidean | 50 | 94.76 | 78.22 | 52.34 | 54.39 | 51.92 | 51.53 | — | 7,200 |
| euclidean | 100 | 95.54 | 82.22 | 52.90 | 54.31 | 52.60 | 52.32 | — | 10,400 |
| euclidean | 126 | 95.70 | 83.39 | 53.13 | 54.29 | 52.72 | 52.39 | — | 12,064 |
| euclidean | 150 | 95.80 | 84.24 | 53.30 | 54.29 | 52.80 | 52.51 | — | 13,600 |
| parity_mean | 10 | 82.87 | 53.38 | 46.20 | 53.03 | 45.45 | 45.28 | 45.90 | 5,220 |
| parity_mean | 25 | 90.67 | 63.36 | 48.82 | 53.85 | 48.31 | 48.01 | 48.83 | 6,300 |
| parity_mean | 50 | 93.52 | 69.43 | 50.33 | 54.32 | 49.70 | 49.23 | 50.14 | 8,100 |
| parity_mean | 100 | 94.86 | 74.30 | 51.41 | 54.37 | 50.82 | 50.43 | 50.96 | 11,700 |
| parity_mean | 126 | 95.21 | 75.82 | 51.61 | 54.40 | 51.09 | 50.59 | 51.19 | 13,572 |
| parity_mean | 150 | 95.42 | 76.92 | 51.80 | 54.37 | 51.35 | 50.91 | 51.35 | 15,300 |

## rotation

| Scheme | L | Healthy coverage % | Healthy overlap % | Healthy recall % | Healthy oracle recall % | Mean recall after regular-worker loss % | Worst regular-worker loss recall % | Parity-worker loss recall % | Healthy bytes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| euclidean | 10 | 88.55 | 65.00 | 49.96 | 53.80 | 49.36 | 49.10 | — | 4,640 |
| euclidean | 25 | 93.49 | 74.37 | 51.47 | 54.30 | 51.02 | 50.84 | — | 5,600 |
| euclidean | 50 | 94.99 | 79.40 | 52.14 | 54.41 | 51.80 | 51.65 | — | 7,200 |
| euclidean | 100 | 95.70 | 83.34 | 52.89 | 54.34 | 52.44 | 52.29 | — | 10,400 |
| euclidean | 126 | 95.81 | 84.40 | 53.10 | 54.34 | 52.62 | 52.44 | — | 12,064 |
| euclidean | 150 | 95.88 | 85.18 | 53.24 | 54.31 | 52.78 | 52.57 | — | 13,600 |
| parity_mean | 10 | 83.70 | 54.01 | 46.93 | 52.78 | 46.19 | 45.85 | 46.34 | 5,220 |
| parity_mean | 25 | 91.05 | 64.27 | 49.49 | 53.78 | 48.82 | 48.43 | 49.19 | 6,300 |
| parity_mean | 50 | 93.68 | 69.97 | 50.60 | 54.26 | 49.91 | 49.71 | 50.53 | 8,100 |
| parity_mean | 100 | 95.03 | 74.99 | 51.67 | 54.36 | 50.96 | 50.63 | 51.34 | 11,700 |
| parity_mean | 126 | 95.36 | 76.47 | 52.07 | 54.29 | 51.26 | 50.97 | 51.64 | 13,572 |
| parity_mean | 150 | 95.56 | 77.51 | 52.01 | 54.29 | 51.37 | 51.17 | 51.81 | 15,300 |

