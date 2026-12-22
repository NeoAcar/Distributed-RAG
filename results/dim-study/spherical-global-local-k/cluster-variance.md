# Local cluster query-dependent score variance

Global spherical K=1024, nprobe=64, eight workers, 8,841,823 documents, 3,490 queries. Same Euclidean candidates, cutoff anchor and censored common midpoint as the centroid-free control. For each worker-local cluster, estimate the covariance of its 48 embedding coordinates and squared norm on the frozen document sample. For the query slice q, compute the score variance as [q, -0.5] C [q, -0.5]ᵀ, where C is the cluster covariance. No centroid score prediction is used. The pooled estimator averages global and local variances before taking the square root, with fixed equal weights. Both variants fall back to global variance for clusters containing fewer than two training documents.

## contiguous

| L | Method | K=16 coverage / overlap / recall % | K=64 coverage / overlap / recall % | K=1024 coverage / overlap / recall % |
|---:|---|---:|---:|---:|
| 10 | cutoff | 87.73 / 63.88 / 49.84 | 87.73 / 63.88 / 49.84 | 87.73 / 63.88 / 49.84 |
| 10 | global_scale_common_midpoint | 87.73 / 70.50 / 51.23 | 87.73 / 70.50 / 51.23 | 87.73 / 70.50 / 51.23 |
| 10 | cluster_scale_common_midpoint | 87.73 / 70.89 / 51.36 | 87.73 / 70.96 / 51.59 | 87.73 / 71.02 / 51.57 |
| 10 | pooled_scale_common_midpoint | 87.73 / 70.70 / 51.19 | 87.73 / 70.72 / 51.41 | 87.73 / 70.75 / 51.40 |
| 50 | cutoff | 94.76 / 78.22 / 52.34 | 94.76 / 78.22 / 52.34 | 94.76 / 78.22 / 52.34 |
| 50 | global_scale_common_midpoint | 94.76 / 81.92 / 52.82 | 94.76 / 81.92 / 52.82 | 94.76 / 81.92 / 52.82 |
| 50 | cluster_scale_common_midpoint | 94.76 / 82.13 / 52.89 | 94.76 / 82.15 / 52.93 | 94.76 / 82.32 / 53.01 |
| 50 | pooled_scale_common_midpoint | 94.76 / 81.99 / 52.89 | 94.76 / 82.05 / 52.88 | 94.76 / 82.13 / 52.85 |
| 100 | cutoff | 95.54 / 82.22 / 52.90 | 95.54 / 82.22 / 52.90 | 95.54 / 82.22 / 52.90 |
| 100 | global_scale_common_midpoint | 95.54 / 84.93 / 53.31 | 95.54 / 84.93 / 53.31 | 95.54 / 84.93 / 53.31 |
| 100 | cluster_scale_common_midpoint | 95.54 / 85.23 / 53.44 | 95.54 / 85.25 / 53.41 | 95.54 / 85.55 / 53.36 |
| 100 | pooled_scale_common_midpoint | 95.54 / 85.07 / 53.44 | 95.54 / 85.11 / 53.39 | 95.54 / 85.22 / 53.32 |
| 150 | cutoff | 95.80 / 84.24 / 53.30 | 95.80 / 84.24 / 53.30 | 95.80 / 84.24 / 53.30 |
| 150 | global_scale_common_midpoint | 95.80 / 86.56 / 53.54 | 95.80 / 86.56 / 53.54 | 95.80 / 86.56 / 53.54 |
| 150 | cluster_scale_common_midpoint | 95.80 / 86.81 / 53.57 | 95.80 / 86.87 / 53.51 | 95.80 / 86.99 / 53.56 |
| 150 | pooled_scale_common_midpoint | 95.80 / 86.67 / 53.57 | 95.80 / 86.74 / 53.58 | 95.80 / 86.84 / 53.53 |

## rotation

| L | Method | K=16 coverage / overlap / recall % | K=64 coverage / overlap / recall % | K=1024 coverage / overlap / recall % |
|---:|---|---:|---:|---:|
| 10 | cutoff | 88.55 / 65.00 / 49.96 | 88.55 / 65.00 / 49.96 | 88.55 / 65.00 / 49.96 |
| 10 | global_scale_common_midpoint | 88.55 / 71.05 / 50.96 | 88.55 / 71.05 / 50.96 | 88.55 / 71.05 / 50.96 |
| 10 | cluster_scale_common_midpoint | 88.55 / 71.26 / 51.12 | 88.55 / 71.44 / 50.99 | 88.55 / 71.57 / 50.92 |
| 10 | pooled_scale_common_midpoint | 88.55 / 71.18 / 51.04 | 88.55 / 71.26 / 50.97 | 88.55 / 71.31 / 50.89 |
| 50 | cutoff | 94.99 / 79.40 / 52.14 | 94.99 / 79.40 / 52.14 | 94.99 / 79.40 / 52.14 |
| 50 | global_scale_common_midpoint | 94.99 / 82.58 / 52.87 | 94.99 / 82.58 / 52.87 | 94.99 / 82.58 / 52.87 |
| 50 | cluster_scale_common_midpoint | 94.99 / 82.79 / 52.94 | 94.99 / 82.87 / 53.06 | 94.99 / 83.10 / 53.02 |
| 50 | pooled_scale_common_midpoint | 94.99 / 82.70 / 52.90 | 94.99 / 82.73 / 52.93 | 94.99 / 82.84 / 52.95 |
| 100 | cutoff | 95.70 / 83.34 / 52.89 | 95.70 / 83.34 / 52.89 | 95.70 / 83.34 / 52.89 |
| 100 | global_scale_common_midpoint | 95.70 / 85.87 / 53.55 | 95.70 / 85.87 / 53.55 | 95.70 / 85.87 / 53.55 |
| 100 | cluster_scale_common_midpoint | 95.70 / 86.04 / 53.55 | 95.70 / 86.18 / 53.55 | 95.70 / 86.33 / 53.43 |
| 100 | pooled_scale_common_midpoint | 95.70 / 85.97 / 53.55 | 95.70 / 86.03 / 53.52 | 95.70 / 86.13 / 53.52 |
| 150 | cutoff | 95.88 / 85.18 / 53.24 | 95.88 / 85.18 / 53.24 | 95.88 / 85.18 / 53.24 |
| 150 | global_scale_common_midpoint | 95.88 / 87.41 / 53.72 | 95.88 / 87.41 / 53.72 | 95.88 / 87.41 / 53.72 |
| 150 | cluster_scale_common_midpoint | 95.88 / 87.48 / 53.84 | 95.88 / 87.64 / 53.78 | 95.88 / 87.67 / 53.67 |
| 150 | pooled_scale_common_midpoint | 95.88 / 87.44 / 53.75 | 95.88 / 87.49 / 53.78 | 95.88 / 87.60 / 53.67 |

## Additional coordinator metadata

FP32 full 49-by-49 covariance tables total 1.23 MB at K=16, 4.92 MB at K=64 and 78.68 MB at K=1024. Document-local cluster tags require 70.73 MB with uint8 encoding at K=16/64, or 141.47 MB with uint16 encoding at K=1024. No candidate-specific norm table is used by these predictors; network payload is unchanged. The covariance matrix can be stored symmetrically if desired; this experiment uses the full matrix.

