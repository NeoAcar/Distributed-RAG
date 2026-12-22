# Spherical local K-means versus Euclidean K-means

K=256 per worker, all 3,490 queries and the same 64 global IVF probes and candidate union. Scores are exact original partial dot products for returned IDs. For missing scores, compare raw mean, directional mean scaled by document part norm, and midpoint for spherical clusters.

| Layout | Euclidean NMI | Spherical NMI | Euclidean ARI | Spherical ARI |
|---|---:|---:|---:|---:|
| contiguous | 0.3721 | 0.3704 | 0.0691 | 0.0681 |
| rotation | 0.3953 | 0.3944 | 0.0787 | 0.0788 |

## contiguous

| L | Method | Overlap % | Recall % |
|---:|---|---:|---:|
| 10 | euclidean_centroid | 56.02 | 46.53 |
| 10 | euclidean_midpoint | 56.35 | 46.71 |
| 10 | cutoff | 43.15 | 41.97 |
| 10 | spherical_raw_centroid | 56.12 | 46.68 |
| 10 | spherical_norm_centroid | 56.95 | 46.84 |
| 10 | spherical_midpoint | 56.44 | 46.81 |
| 25 | euclidean_centroid | 63.86 | 49.68 |
| 25 | euclidean_midpoint | 64.58 | 49.70 |
| 25 | cutoff | 54.16 | 46.33 |
| 25 | spherical_raw_centroid | 63.86 | 49.81 |
| 25 | spherical_norm_centroid | 64.43 | 49.54 |
| 25 | spherical_midpoint | 64.61 | 49.60 |
| 50 | euclidean_centroid | 68.50 | 50.88 |
| 50 | euclidean_midpoint | 69.68 | 51.38 |
| 50 | cutoff | 61.68 | 48.74 |
| 50 | spherical_raw_centroid | 68.52 | 51.08 |
| 50 | spherical_norm_centroid | 68.97 | 50.96 |
| 50 | spherical_midpoint | 69.66 | 51.39 |
| 100 | euclidean_centroid | 71.78 | 51.23 |
| 100 | euclidean_midpoint | 73.77 | 51.80 |
| 100 | cutoff | 68.26 | 50.98 |
| 100 | spherical_raw_centroid | 71.87 | 51.26 |
| 100 | spherical_norm_centroid | 72.17 | 51.40 |
| 100 | spherical_midpoint | 73.87 | 51.83 |
| 122 | euclidean_centroid | 72.66 | 51.01 |
| 122 | euclidean_midpoint | 74.83 | 51.43 |
| 122 | cutoff | 70.02 | 51.21 |
| 122 | spherical_raw_centroid | 72.84 | 50.72 |
| 122 | spherical_norm_centroid | 73.03 | 50.81 |
| 122 | spherical_midpoint | 74.94 | 51.68 |
| 200 | euclidean_centroid | 74.13 | 51.10 |
| 200 | euclidean_midpoint | 76.96 | 51.72 |
| 200 | cutoff | 73.95 | 51.86 |
| 200 | spherical_raw_centroid | 74.14 | 51.36 |
| 200 | spherical_norm_centroid | 74.38 | 51.19 |
| 200 | spherical_midpoint | 77.03 | 51.89 |
| 500 | euclidean_centroid | 77.11 | 52.62 |
| 500 | euclidean_midpoint | 80.80 | 52.94 |
| 500 | cutoff | 80.34 | 52.55 |
| 500 | spherical_raw_centroid | 77.07 | 52.51 |
| 500 | spherical_norm_centroid | 77.03 | 52.43 |
| 500 | spherical_midpoint | 80.93 | 52.94 |
| 1000 | euclidean_centroid | 79.79 | 52.29 |
| 1000 | euclidean_midpoint | 83.98 | 53.09 |
| 1000 | cutoff | 84.31 | 53.31 |
| 1000 | spherical_raw_centroid | 79.99 | 52.25 |
| 1000 | spherical_norm_centroid | 79.74 | 52.12 |
| 1000 | spherical_midpoint | 83.94 | 53.09 |

## rotation

| L | Method | Overlap % | Recall % |
|---:|---|---:|---:|
| 10 | euclidean_centroid | 57.79 | 48.00 |
| 10 | euclidean_midpoint | 58.15 | 48.29 |
| 10 | cutoff | 45.85 | 43.27 |
| 10 | spherical_raw_centroid | 57.85 | 48.36 |
| 10 | spherical_norm_centroid | 58.47 | 48.40 |
| 10 | spherical_midpoint | 58.24 | 48.52 |
| 25 | euclidean_centroid | 65.80 | 50.19 |
| 25 | euclidean_midpoint | 66.58 | 50.37 |
| 25 | cutoff | 57.11 | 48.05 |
| 25 | spherical_raw_centroid | 65.85 | 49.82 |
| 25 | spherical_norm_centroid | 66.25 | 50.02 |
| 25 | spherical_midpoint | 66.61 | 50.28 |
| 50 | euclidean_centroid | 70.06 | 50.93 |
| 50 | euclidean_midpoint | 71.35 | 51.28 |
| 50 | cutoff | 64.72 | 49.98 |
| 50 | spherical_raw_centroid | 70.02 | 51.12 |
| 50 | spherical_norm_centroid | 70.39 | 51.22 |
| 50 | spherical_midpoint | 71.44 | 51.38 |
| 100 | euclidean_centroid | 72.74 | 50.97 |
| 100 | euclidean_midpoint | 74.83 | 51.42 |
| 100 | cutoff | 70.79 | 51.54 |
| 100 | spherical_raw_centroid | 72.76 | 50.94 |
| 100 | spherical_norm_centroid | 73.00 | 51.12 |
| 100 | spherical_midpoint | 74.79 | 51.49 |
| 122 | euclidean_centroid | 73.13 | 51.53 |
| 122 | euclidean_midpoint | 75.45 | 51.97 |
| 122 | cutoff | 72.52 | 51.90 |
| 122 | spherical_raw_centroid | 73.23 | 51.26 |
| 122 | spherical_norm_centroid | 73.41 | 51.15 |
| 122 | spherical_midpoint | 75.59 | 51.77 |
| 200 | euclidean_centroid | 74.95 | 51.46 |
| 200 | euclidean_midpoint | 77.84 | 52.48 |
| 200 | cutoff | 76.30 | 52.54 |
| 200 | spherical_raw_centroid | 75.04 | 51.21 |
| 200 | spherical_norm_centroid | 75.12 | 51.35 |
| 200 | spherical_midpoint | 77.87 | 52.21 |
| 500 | euclidean_centroid | 78.03 | 52.40 |
| 500 | euclidean_midpoint | 81.87 | 52.97 |
| 500 | cutoff | 81.98 | 53.10 |
| 500 | spherical_raw_centroid | 77.99 | 52.26 |
| 500 | spherical_norm_centroid | 77.93 | 52.23 |
| 500 | spherical_midpoint | 81.90 | 52.81 |
| 1000 | euclidean_centroid | 80.80 | 52.35 |
| 1000 | euclidean_midpoint | 84.95 | 52.92 |
| 1000 | cutoff | 85.63 | 53.41 |
| 1000 | spherical_raw_centroid | 80.89 | 52.45 |
| 1000 | spherical_norm_centroid | 80.67 | 52.29 |
| 1000 | spherical_midpoint | 84.94 | 53.16 |
