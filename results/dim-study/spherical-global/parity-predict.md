# Parity score as an auxiliary conditional observation (15×)

Same spherical global index, eight Euclidean regular workers, local K=256, 64 probes, 3,490 queries. Regular queries and candidate selection are unchanged. The parity worker uses the mean query slice and returns its top-150 dot scores. Document-only covariance projects the parity residual onto the mean standardized primary residual. The common shift model conditions on the returned parity score or its cutoff. A dead regular worker has no censor cutoff; its score may be estimated without that constraint. The parity-only candidate union is evaluated separately. A parity failure falls back to the original healthy eight-worker system because the primary queries are unchanged.

## contiguous

| Method | Healthy coverage % | Healthy overlap % | Healthy recall % | Average recall after normal-worker loss % | Worst recall after normal-worker loss % | Healthy bytes |
|---|---:|---:|---:|---:|---:|---:|
| cutoff_ignore | 95.80 | 84.24 | 53.30 | 52.80 | 52.51 | 13,600 |
| common_ignore | 95.80 | 86.89 | 53.42 | 53.11 | 52.70 | 13,600 |
| common_estimate_failed | 95.80 | 86.89 | 53.42 | 53.11 | 52.81 | 13,600 |
| parity_observed | 95.80 | 86.94 | 53.45 | 53.06 | 52.65 | 15,300 |
| parity_censored | 95.80 | 86.88 | 53.45 | 53.01 | 52.63 | 15,300 |
| parity_union | 95.85 | 86.88 | 53.45 | 53.01 | 52.63 | 15,300 |

## rotation

| Method | Healthy coverage % | Healthy overlap % | Healthy recall % | Average recall after normal-worker loss % | Worst recall after normal-worker loss % | Healthy bytes |
|---|---:|---:|---:|---:|---:|---:|
| cutoff_ignore | 95.88 | 85.18 | 53.24 | 52.78 | 52.57 | 13,600 |
| common_ignore | 95.88 | 87.53 | 53.65 | 53.25 | 53.01 | 13,600 |
| common_estimate_failed | 95.88 | 87.53 | 53.65 | 53.18 | 52.90 | 13,600 |
| parity_observed | 95.88 | 87.67 | 53.75 | 53.17 | 52.96 | 15,300 |
| parity_censored | 95.88 | 87.63 | 53.75 | 53.18 | 52.91 | 15,300 |
| parity_union | 95.92 | 87.63 | 53.75 | 53.18 | 52.91 | 15,300 |

