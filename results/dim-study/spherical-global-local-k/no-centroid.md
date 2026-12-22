# Centroid-free Euclidean score estimation

Global spherical K=1024, nprobe=64, eight workers, all 3,490 queries and 8,841,823 documents. Same contiguous and rotation layouts, Euclidean candidate lists and network payload. K=0 removes centroid fitting, cluster IDs, centroid/norm priors and document-specific coordinator metadata from Euclidean ranking.

- Raw mean estimates an absent score using the mean of returned scores, clipped at the missing worker cutoff. Raw mean midpoint averages that estimate and the cutoff.
- Zero-base common midpoint retains the shared censored shift, with zero mean anchor and score standard deviation obtained from unclustered document sample covariance.
- Cutoff-base common midpoint uses the worker cutoff as its anchor, with the same sample-derived standard deviation.
- Reply-scale common midpoint uses the cutoff anchor and the standard deviation of each worker’s returned scores. This estimator needs only the existing response payloads.
- K=1 and K=4 common midpoint results are existing controls. No fitted query parameters are used.

## contiguous

| L | Method | Coverage % | Overlap % | Recall % |
|---:|---|---:|---:|---:|
| 10 | cutoff | 87.73 | 63.88 | 49.84 |
| 10 | raw_mean | 87.73 | 60.65 | 48.37 |
| 10 | raw_mean_midpoint | 87.73 | 62.27 | 49.03 |
| 10 | zero_base_common_midpoint | 87.73 | 70.27 | 50.93 |
| 10 | cutoff_base_common_midpoint | 87.73 | 70.50 | 51.23 |
| 10 | reply_scale_common_midpoint | 87.73 | 67.50 | 50.53 |
| 10 | K=1 common midpoint | 87.73 | 70.30 | 50.99 |
| 10 | K=4 common midpoint | 87.73 | 70.38 | 51.08 |
| 50 | cutoff | 94.76 | 78.22 | 52.34 |
| 50 | raw_mean | 94.76 | 77.10 | 52.08 |
| 50 | raw_mean_midpoint | 94.76 | 77.62 | 52.31 |
| 50 | zero_base_common_midpoint | 94.76 | 81.73 | 52.78 |
| 50 | cutoff_base_common_midpoint | 94.76 | 81.92 | 52.82 |
| 50 | reply_scale_common_midpoint | 94.76 | 80.08 | 52.78 |
| 50 | K=1 common midpoint | 94.76 | 81.72 | 52.86 |
| 50 | K=4 common midpoint | 94.76 | 81.89 | 52.92 |
| 100 | cutoff | 95.54 | 82.22 | 52.90 |
| 100 | raw_mean | 95.54 | 81.45 | 52.83 |
| 100 | raw_mean_midpoint | 95.54 | 81.78 | 52.79 |
| 100 | zero_base_common_midpoint | 95.54 | 84.86 | 53.39 |
| 100 | cutoff_base_common_midpoint | 95.54 | 84.93 | 53.31 |
| 100 | reply_scale_common_midpoint | 95.54 | 83.59 | 53.12 |
| 100 | K=1 common midpoint | 95.54 | 84.86 | 53.46 |
| 100 | K=4 common midpoint | 95.54 | 84.92 | 53.49 |
| 150 | cutoff | 95.80 | 84.24 | 53.30 |
| 150 | raw_mean | 95.80 | 83.57 | 53.07 |
| 150 | raw_mean_midpoint | 95.80 | 83.89 | 53.13 |
| 150 | zero_base_common_midpoint | 95.80 | 86.49 | 53.43 |
| 150 | cutoff_base_common_midpoint | 95.80 | 86.56 | 53.54 |
| 150 | reply_scale_common_midpoint | 95.80 | 85.36 | 53.59 |
| 150 | K=1 common midpoint | 95.80 | 86.47 | 53.56 |
| 150 | K=4 common midpoint | 95.80 | 86.62 | 53.58 |

## rotation

| L | Method | Coverage % | Overlap % | Recall % |
|---:|---|---:|---:|---:|
| 10 | cutoff | 88.55 | 65.00 | 49.96 |
| 10 | raw_mean | 88.55 | 62.11 | 48.61 |
| 10 | raw_mean_midpoint | 88.55 | 63.48 | 49.00 |
| 10 | zero_base_common_midpoint | 88.55 | 70.91 | 50.63 |
| 10 | cutoff_base_common_midpoint | 88.55 | 71.05 | 50.96 |
| 10 | reply_scale_common_midpoint | 88.55 | 68.47 | 50.45 |
| 10 | K=1 common midpoint | 88.55 | 70.85 | 50.80 |
| 10 | K=4 common midpoint | 88.55 | 70.97 | 50.68 |
| 50 | cutoff | 94.99 | 79.40 | 52.14 |
| 50 | raw_mean | 94.99 | 78.31 | 51.83 |
| 50 | raw_mean_midpoint | 94.99 | 78.83 | 51.93 |
| 50 | zero_base_common_midpoint | 94.99 | 82.46 | 52.82 |
| 50 | cutoff_base_common_midpoint | 94.99 | 82.58 | 52.87 |
| 50 | reply_scale_common_midpoint | 94.99 | 81.13 | 52.52 |
| 50 | K=1 common midpoint | 94.99 | 82.49 | 52.89 |
| 50 | K=4 common midpoint | 94.99 | 82.50 | 53.04 |
| 100 | cutoff | 95.70 | 83.34 | 52.89 |
| 100 | raw_mean | 95.70 | 82.60 | 52.62 |
| 100 | raw_mean_midpoint | 95.70 | 82.96 | 52.71 |
| 100 | zero_base_common_midpoint | 95.70 | 85.81 | 53.39 |
| 100 | cutoff_base_common_midpoint | 95.70 | 85.87 | 53.55 |
| 100 | reply_scale_common_midpoint | 95.70 | 84.54 | 53.13 |
| 100 | K=1 common midpoint | 95.70 | 85.82 | 53.32 |
| 100 | K=4 common midpoint | 95.70 | 85.91 | 53.46 |
| 150 | cutoff | 95.88 | 85.18 | 53.24 |
| 150 | raw_mean | 95.88 | 84.62 | 53.02 |
| 150 | raw_mean_midpoint | 95.88 | 84.90 | 53.17 |
| 150 | zero_base_common_midpoint | 95.88 | 87.34 | 53.71 |
| 150 | cutoff_base_common_midpoint | 95.88 | 87.41 | 53.72 |
| 150 | reply_scale_common_midpoint | 95.88 | 86.32 | 53.43 |
| 150 | K=1 common midpoint | 95.88 | 87.32 | 53.81 |
| 150 | K=4 common midpoint | 95.88 | 87.39 | 53.81 |

