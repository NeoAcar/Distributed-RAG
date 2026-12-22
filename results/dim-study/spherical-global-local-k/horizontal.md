# Within-document partial-score variance

Same centroid-free eight-worker Euclidean experiment, global spherical K=1024, nprobe=64, 8,841,823 documents and 3,490 evaluation queries. Each new estimator uses the cutoff-centered censored common shift and cutoff midpoint, replacing the worker-wise score scale with dispersion across the observed scores of each candidate. Candidate selection and network traffic are identical.

- Document raw scale: sample standard deviation of observed partial scores. Reuse reply scales when fewer than two different scores are available.
- Document excess scale: sample standard deviation of observed scores minus their corresponding worker cutoffs, with the same fallback.
- Document normalized scale: compute sample standard deviation of observed cutoff-relative scores divided by each worker’s corpus-derived standard deviation. Multiply worker scales by that candidate-specific factor, and retain the original worker scales when dispersion cannot be estimated.

The first two variants use only returned scores and cutoffs. The normalized variant also retains the existing corpus-derived score variance.

## contiguous

| L | Method | Coverage % | Overlap % | Recall % |
|---:|---|---:|---:|---:|
| 10 | cutoff | 87.73 | 63.88 | 49.84 |
| 10 | cutoff_base_common_midpoint | 87.73 | 70.50 | 51.23 |
| 10 | reply_scale_common_midpoint | 87.73 | 67.50 | 50.53 |
| 10 | document_raw_scale_midpoint | 87.73 | 62.69 | 49.60 |
| 10 | document_excess_scale_midpoint | 87.73 | 67.04 | 50.94 |
| 10 | document_normalized_scale_midpoint | 87.73 | 68.74 | 51.06 |
| 50 | cutoff | 94.76 | 78.22 | 52.34 |
| 50 | cutoff_base_common_midpoint | 94.76 | 81.92 | 52.82 |
| 50 | reply_scale_common_midpoint | 94.76 | 80.08 | 52.78 |
| 50 | document_raw_scale_midpoint | 94.76 | 77.79 | 51.97 |
| 50 | document_excess_scale_midpoint | 94.76 | 79.18 | 52.50 |
| 50 | document_normalized_scale_midpoint | 94.76 | 80.00 | 52.50 |
| 100 | cutoff | 95.54 | 82.22 | 52.90 |
| 100 | cutoff_base_common_midpoint | 95.54 | 84.93 | 53.31 |
| 100 | reply_scale_common_midpoint | 95.54 | 83.59 | 53.12 |
| 100 | document_raw_scale_midpoint | 95.54 | 81.97 | 52.82 |
| 100 | document_excess_scale_midpoint | 95.54 | 82.89 | 52.90 |
| 100 | document_normalized_scale_midpoint | 95.54 | 83.42 | 53.02 |
| 150 | cutoff | 95.80 | 84.24 | 53.30 |
| 150 | cutoff_base_common_midpoint | 95.80 | 86.56 | 53.54 |
| 150 | reply_scale_common_midpoint | 95.80 | 85.36 | 53.59 |
| 150 | document_raw_scale_midpoint | 95.80 | 84.21 | 53.30 |
| 150 | document_excess_scale_midpoint | 95.80 | 84.72 | 53.26 |
| 150 | document_normalized_scale_midpoint | 95.80 | 85.11 | 53.40 |

## rotation

| L | Method | Coverage % | Overlap % | Recall % |
|---:|---|---:|---:|---:|
| 10 | cutoff | 88.55 | 65.00 | 49.96 |
| 10 | cutoff_base_common_midpoint | 88.55 | 71.05 | 50.96 |
| 10 | reply_scale_common_midpoint | 88.55 | 68.47 | 50.45 |
| 10 | document_raw_scale_midpoint | 88.55 | 63.75 | 49.57 |
| 10 | document_excess_scale_midpoint | 88.55 | 67.74 | 50.19 |
| 10 | document_normalized_scale_midpoint | 88.55 | 69.45 | 50.91 |
| 50 | cutoff | 94.99 | 79.40 | 52.14 |
| 50 | cutoff_base_common_midpoint | 94.99 | 82.58 | 52.87 |
| 50 | reply_scale_common_midpoint | 94.99 | 81.13 | 52.52 |
| 50 | document_raw_scale_midpoint | 94.99 | 79.10 | 52.10 |
| 50 | document_excess_scale_midpoint | 94.99 | 80.18 | 52.11 |
| 50 | document_normalized_scale_midpoint | 94.99 | 80.91 | 52.48 |
| 100 | cutoff | 95.70 | 83.34 | 52.89 |
| 100 | cutoff_base_common_midpoint | 95.70 | 85.87 | 53.55 |
| 100 | reply_scale_common_midpoint | 95.70 | 84.54 | 53.13 |
| 100 | document_raw_scale_midpoint | 95.70 | 83.00 | 52.78 |
| 100 | document_excess_scale_midpoint | 95.70 | 83.77 | 52.59 |
| 100 | document_normalized_scale_midpoint | 95.70 | 84.17 | 52.82 |
| 150 | cutoff | 95.88 | 85.18 | 53.24 |
| 150 | cutoff_base_common_midpoint | 95.88 | 87.41 | 53.72 |
| 150 | reply_scale_common_midpoint | 95.88 | 86.32 | 53.43 |
| 150 | document_raw_scale_midpoint | 95.88 | 85.07 | 53.20 |
| 150 | document_excess_scale_midpoint | 95.88 | 85.55 | 53.19 |
| 150 | document_normalized_scale_midpoint | 95.88 | 85.84 | 53.24 |

