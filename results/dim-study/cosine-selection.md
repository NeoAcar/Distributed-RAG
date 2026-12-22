# True local cosine candidate selection with partial dot-product scores

3,490 evaluation queries, eight workers, 64 global IVF probes. Workers rank by actual local cosine but return the true partial dot product. The last-dot heuristic uses the final returned dot score for missing partial scores, while the norm-aware bound multiplies the last cosine by query and document slice norms. The oracle reranks the same candidate union with the exact original full-vector dot product.

## contiguous

| L | Method | Coverage % | Overlap % | Recall % |
|---:|---|---:|---:|---:|
| 10 | dot_cutoff | 76.66 | 43.15 | 41.97 |
| 10 | dot_oracle | 76.66 | 76.66 | 51.41 |
| 10 | euclidean_cutoff | 87.53 | 63.81 | 49.35 |
| 10 | euclidean_oracle | 87.53 | 87.53 | 53.40 |
| 10 | last_dot_heuristic | 88.74 | 44.34 | 41.76 |
| 10 | cosine_cutoff_bound | 88.74 | 65.71 | 50.18 |
| 10 | oracle | 88.74 | 88.74 | 53.42 |
| 25 | dot_cutoff | 88.55 | 54.16 | 46.33 |
| 25 | dot_oracle | 88.55 | 88.55 | 53.26 |
| 25 | euclidean_cutoff | 92.90 | 73.26 | 51.34 |
| 25 | euclidean_oracle | 92.90 | 92.90 | 54.13 |
| 25 | last_dot_heuristic | 93.61 | 51.84 | 44.95 |
| 25 | cosine_cutoff_bound | 93.61 | 74.90 | 51.85 |
| 25 | oracle | 93.61 | 93.61 | 53.93 |
| 50 | dot_cutoff | 92.80 | 61.68 | 48.74 |
| 50 | dot_oracle | 92.80 | 92.80 | 53.94 |
| 50 | euclidean_cutoff | 94.54 | 78.21 | 52.16 |
| 50 | euclidean_oracle | 94.54 | 94.54 | 54.11 |
| 50 | last_dot_heuristic | 94.97 | 59.63 | 48.34 |
| 50 | cosine_cutoff_bound | 94.97 | 79.74 | 52.55 |
| 50 | oracle | 94.97 | 94.97 | 54.05 |
| 100 | dot_cutoff | 94.75 | 68.26 | 50.98 |
| 100 | dot_oracle | 94.75 | 94.75 | 54.09 |
| 100 | euclidean_cutoff | 95.28 | 82.23 | 52.70 |
| 100 | euclidean_oracle | 95.28 | 95.28 | 54.11 |
| 100 | last_dot_heuristic | 95.52 | 67.02 | 49.74 |
| 100 | cosine_cutoff_bound | 95.52 | 83.50 | 53.21 |
| 100 | oracle | 95.52 | 95.52 | 54.10 |
| 122 | dot_cutoff | 95.10 | 70.02 | 51.21 |
| 122 | dot_oracle | 95.10 | 95.10 | 54.09 |
| 122 | euclidean_cutoff | 95.43 | 83.20 | 52.93 |
| 122 | euclidean_oracle | 95.43 | 95.43 | 54.10 |
| 122 | last_dot_heuristic | 95.64 | 69.21 | 49.91 |
| 122 | cosine_cutoff_bound | 95.64 | 84.38 | 53.15 |
| 122 | oracle | 95.64 | 95.64 | 54.14 |
| 200 | dot_cutoff | 95.51 | 73.95 | 51.86 |
| 200 | dot_oracle | 95.51 | 95.51 | 54.12 |
| 200 | euclidean_cutoff | 95.66 | 85.41 | 53.29 |
| 200 | euclidean_oracle | 95.66 | 95.66 | 54.13 |
| 200 | last_dot_heuristic | 95.76 | 73.46 | 50.81 |
| 200 | cosine_cutoff_bound | 95.76 | 86.35 | 53.36 |
| 200 | oracle | 95.76 | 95.76 | 54.16 |
| 500 | dot_cutoff | 95.81 | 80.34 | 52.55 |
| 500 | dot_oracle | 95.81 | 95.81 | 54.16 |
| 500 | euclidean_cutoff | 95.84 | 88.69 | 53.70 |
| 500 | euclidean_oracle | 95.84 | 95.84 | 54.16 |
| 500 | last_dot_heuristic | 95.87 | 80.80 | 52.17 |
| 500 | cosine_cutoff_bound | 95.87 | 89.25 | 53.66 |
| 500 | oracle | 95.87 | 95.87 | 54.16 |
| 1000 | dot_cutoff | 95.87 | 84.31 | 53.31 |
| 1000 | dot_oracle | 95.87 | 95.87 | 54.16 |
| 1000 | euclidean_cutoff | 95.87 | 90.42 | 53.88 |
| 1000 | euclidean_oracle | 95.87 | 95.87 | 54.16 |
| 1000 | last_dot_heuristic | 95.87 | 84.98 | 53.23 |
| 1000 | cosine_cutoff_bound | 95.87 | 91.09 | 53.85 |
| 1000 | oracle | 95.87 | 95.87 | 54.16 |

## rotation

| L | Method | Coverage % | Overlap % | Recall % |
|---:|---|---:|---:|---:|
| 10 | dot_cutoff | 78.92 | 45.85 | 43.27 |
| 10 | dot_oracle | 78.92 | 78.92 | 52.47 |
| 10 | euclidean_cutoff | 88.42 | 64.95 | 49.83 |
| 10 | euclidean_oracle | 88.42 | 88.42 | 53.55 |
| 10 | last_dot_heuristic | 89.35 | 46.24 | 43.10 |
| 10 | cosine_cutoff_bound | 89.35 | 66.42 | 50.37 |
| 10 | oracle | 89.35 | 89.35 | 53.68 |
| 25 | dot_cutoff | 90.00 | 57.11 | 48.05 |
| 25 | dot_oracle | 90.00 | 90.00 | 53.57 |
| 25 | euclidean_cutoff | 93.31 | 74.32 | 51.51 |
| 25 | euclidean_oracle | 93.31 | 93.31 | 54.13 |
| 25 | last_dot_heuristic | 94.02 | 54.61 | 45.87 |
| 25 | cosine_cutoff_bound | 94.02 | 75.50 | 51.99 |
| 25 | oracle | 94.02 | 94.02 | 54.07 |
| 50 | dot_cutoff | 93.57 | 64.72 | 49.98 |
| 50 | dot_oracle | 93.57 | 93.57 | 53.90 |
| 50 | euclidean_cutoff | 94.74 | 79.28 | 52.04 |
| 50 | euclidean_oracle | 94.74 | 94.74 | 54.19 |
| 50 | last_dot_heuristic | 95.09 | 62.34 | 48.80 |
| 50 | cosine_cutoff_bound | 95.09 | 80.43 | 52.52 |
| 50 | oracle | 95.09 | 95.09 | 54.13 |
| 100 | dot_cutoff | 95.04 | 70.79 | 51.54 |
| 100 | dot_oracle | 95.04 | 95.04 | 54.07 |
| 100 | euclidean_cutoff | 95.45 | 83.25 | 52.60 |
| 100 | euclidean_oracle | 95.45 | 95.45 | 54.17 |
| 100 | last_dot_heuristic | 95.60 | 69.67 | 50.50 |
| 100 | cosine_cutoff_bound | 95.60 | 84.16 | 52.82 |
| 100 | oracle | 95.60 | 95.60 | 54.17 |
| 122 | dot_cutoff | 95.28 | 72.52 | 51.90 |
| 122 | dot_oracle | 95.28 | 95.28 | 54.07 |
| 122 | euclidean_cutoff | 95.54 | 84.21 | 52.96 |
| 122 | euclidean_oracle | 95.54 | 95.54 | 54.17 |
| 122 | last_dot_heuristic | 95.71 | 71.44 | 50.93 |
| 122 | cosine_cutoff_bound | 95.71 | 85.05 | 53.01 |
| 122 | oracle | 95.71 | 95.71 | 54.17 |
| 200 | dot_cutoff | 95.62 | 76.30 | 52.54 |
| 200 | dot_oracle | 95.62 | 95.62 | 54.16 |
| 200 | euclidean_cutoff | 95.71 | 86.30 | 53.30 |
| 200 | euclidean_oracle | 95.71 | 95.71 | 54.16 |
| 200 | last_dot_heuristic | 95.81 | 76.15 | 51.52 |
| 200 | cosine_cutoff_bound | 95.81 | 87.02 | 53.52 |
| 200 | oracle | 95.81 | 95.81 | 54.16 |
| 500 | dot_cutoff | 95.85 | 81.98 | 53.10 |
| 500 | dot_oracle | 95.85 | 95.85 | 54.16 |
| 500 | euclidean_cutoff | 95.86 | 89.40 | 53.55 |
| 500 | euclidean_oracle | 95.86 | 95.86 | 54.13 |
| 500 | last_dot_heuristic | 95.87 | 82.30 | 52.63 |
| 500 | cosine_cutoff_bound | 95.87 | 89.98 | 53.77 |
| 500 | oracle | 95.87 | 95.87 | 54.16 |
| 1000 | dot_cutoff | 95.87 | 85.63 | 53.41 |
| 1000 | dot_oracle | 95.87 | 95.87 | 54.16 |
| 1000 | euclidean_cutoff | 95.87 | 91.23 | 53.76 |
| 1000 | euclidean_oracle | 95.87 | 95.87 | 54.16 |
| 1000 | last_dot_heuristic | 95.87 | 86.36 | 53.54 |
| 1000 | cosine_cutoff_bound | 95.87 | 91.58 | 53.88 |
| 1000 | oracle | 95.87 | 95.87 | 54.16 |

