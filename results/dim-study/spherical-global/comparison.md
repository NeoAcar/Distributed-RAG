# Global spherical IVF: baseline and dimension-split rerun

8,841,823 normalized documents, 3,490 evaluation queries, global K=1024. All vectors and the exhaustive reference are unchanged. The spherical model uses the same frozen 131,072-document sample, 12 Lloyd iterations and normalized centroid updates; initialization is from the first 1,024 sample rows. All new independent worker-local models are Euclidean K=256. Baselines use exact full-vector scores on selected global lists. The reported traffic is modeled application bytes and scan loads, not measured distributed latency.

## Global IVF quality and scan costs

| Probes | Old overlap % | New overlap % | Old recall % | New recall % | Old mean rows | New mean rows |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 76.34 | 76.74 | 43.87 | 43.66 | 38,990 | 38,139 |
| 16 | 89.44 | 89.68 | 50.86 | 51.19 | 149,108 | 144,427 |
| 64 | 95.87 | 96.13 | 54.16 | 54.34 | 577,346 | 557,083 |
| 128 | 97.69 | 97.89 | 55.07 | 55.52 | 1,148,454 | 1,103,483 |

Exhaustive direct recall: 56.51%.

## Spherical distributed IVF placement, eight workers

| Probes | Placement | Recall % | Mean fanout | Mean busiest rows | Mean bytes |
|---:|---|---:|---:|---:|---:|
| 4 | contiguous | 43.66 | 3.333 | 17,210 | 5,708 |
| 4 | roundrobin | 43.66 | 3.315 | 17,288 | 5,677 |
| 4 | lpt | 43.66 | 3.336 | 17,079 | 5,715 |
| 4 | striped | 43.66 | 8.000 | 4,769 | 13,792 |
| 16 | contiguous | 51.19 | 7.063 | 39,286 | 12,128 |
| 16 | roundrobin | 51.19 | 7.095 | 39,427 | 12,182 |
| 16 | lpt | 51.19 | 7.062 | 39,403 | 12,126 |
| 16 | striped | 51.19 | 8.000 | 18,060 | 14,176 |
| 64 | contiguous | 54.34 | 7.999 | 108,203 | 13,919 |
| 64 | roundrobin | 54.34 | 7.999 | 107,645 | 13,918 |
| 64 | lpt | 54.34 | 7.999 | 107,367 | 13,919 |
| 64 | striped | 54.34 | 8.000 | 69,663 | 15,712 |
| 128 | contiguous | 55.52 | 8.000 | 189,377 | 14,176 |
| 128 | roundrobin | 55.52 | 8.000 | 187,963 | 14,176 |
| 128 | lpt | 55.52 | 8.000 | 187,680 | 14,176 |
| 128 | striped | 55.52 | 8.000 | 137,991 | 17,760 |
| 0 | exhaustive doc split | 56.51 | 8 | 1,105,228 | 13,664 |

## New spherical IVF, contiguous

| L | Method | Coverage % | Overlap % | Recall % |
|---:|---|---:|---:|---:|
| 10 | dot cutoff | 76.80 | 43.20 | 41.77 |
| 10 | dot centroid | 76.80 | 55.97 | 46.66 |
| 10 | dot common censored | 76.80 | 54.70 | 46.32 |
| 10 | dot oracle | 76.80 | 76.80 | 51.67 |
| 10 | Euclidean cutoff | 87.73 | 63.88 | 49.84 |
| 10 | Euclidean expected distance | 87.73 | 70.92 | 51.31 |
| 10 | Euclidean common midpoint | 87.73 | 71.14 | 51.45 |
| 10 | Euclidean oracle | 87.73 | 87.73 | 53.50 |
| 10 | Cosine selection + dot bound | 88.91 | 65.81 | 50.29 |
| 10 | Cosine selection + expected midpoint | 88.91 | 72.43 | 51.60 |
| 10 | Cosine selection + oracle | 88.91 | 88.91 | 53.47 |
| 25 | dot cutoff | 88.62 | 54.16 | 46.36 |
| 25 | dot centroid | 88.62 | 63.84 | 49.68 |
| 25 | dot common censored | 88.62 | 64.16 | 49.72 |
| 25 | dot oracle | 88.62 | 88.62 | 53.42 |
| 25 | Euclidean cutoff | 93.16 | 73.36 | 51.66 |
| 25 | Euclidean expected distance | 93.16 | 76.21 | 52.24 |
| 25 | Euclidean common midpoint | 93.16 | 77.84 | 52.63 |
| 25 | Euclidean oracle | 93.16 | 93.16 | 54.30 |
| 25 | Cosine selection + dot bound | 93.85 | 75.04 | 52.05 |
| 25 | Cosine selection + expected midpoint | 93.85 | 77.90 | 52.23 |
| 25 | Cosine selection + oracle | 93.85 | 93.85 | 54.16 |
| 50 | dot cutoff | 92.91 | 61.60 | 48.84 |
| 50 | dot centroid | 92.91 | 68.52 | 51.21 |
| 50 | dot common censored | 92.91 | 70.19 | 51.78 |
| 50 | dot oracle | 92.91 | 92.91 | 54.11 |
| 50 | Euclidean cutoff | 94.76 | 78.22 | 52.34 |
| 50 | Euclidean expected distance | 94.76 | 78.83 | 52.36 |
| 50 | Euclidean common midpoint | 94.76 | 82.07 | 52.88 |
| 50 | Euclidean oracle | 94.76 | 94.76 | 54.39 |
| 50 | Cosine selection + dot bound | 95.22 | 79.73 | 52.79 |
| 50 | Cosine selection + expected midpoint | 95.22 | 80.72 | 53.17 |
| 50 | Cosine selection + oracle | 95.22 | 95.22 | 54.26 |
| 100 | dot cutoff | 94.94 | 68.35 | 50.81 |
| 100 | dot centroid | 94.94 | 71.86 | 51.39 |
| 100 | dot common censored | 94.94 | 75.34 | 52.28 |
| 100 | dot oracle | 94.94 | 94.94 | 54.31 |
| 100 | Euclidean cutoff | 95.54 | 82.22 | 52.90 |
| 100 | Euclidean expected distance | 95.54 | 80.89 | 52.72 |
| 100 | Euclidean common midpoint | 95.54 | 85.22 | 53.45 |
| 100 | Euclidean oracle | 95.54 | 95.54 | 54.31 |
| 100 | Cosine selection + dot bound | 95.78 | 83.45 | 53.25 |
| 100 | Cosine selection + expected midpoint | 95.78 | 82.72 | 53.61 |
| 100 | Cosine selection + oracle | 95.78 | 95.78 | 54.28 |
| 122 | dot cutoff | 95.30 | 70.01 | 51.35 |
| 122 | dot centroid | 95.30 | 72.60 | 51.35 |
| 122 | dot common censored | 95.30 | 76.56 | 52.68 |
| 122 | dot oracle | 95.30 | 95.30 | 54.31 |
| 122 | Euclidean cutoff | 95.68 | 83.23 | 53.07 |
| 122 | Euclidean expected distance | 95.68 | 81.58 | 52.82 |
| 122 | Euclidean common midpoint | 95.68 | 86.11 | 53.48 |
| 122 | Euclidean oracle | 95.68 | 95.68 | 54.31 |
| 122 | Cosine selection + dot bound | 95.88 | 84.43 | 53.27 |
| 122 | Cosine selection + expected midpoint | 95.88 | 83.52 | 53.32 |
| 122 | Cosine selection + oracle | 95.88 | 95.88 | 54.31 |
| 200 | dot cutoff | 95.74 | 73.99 | 52.24 |
| 200 | dot centroid | 95.74 | 74.11 | 51.40 |
| 200 | dot common censored | 95.74 | 79.44 | 52.51 |
| 200 | dot oracle | 95.74 | 95.74 | 54.31 |
| 200 | Euclidean cutoff | 95.91 | 85.52 | 53.50 |
| 200 | Euclidean expected distance | 95.91 | 83.01 | 52.99 |
| 200 | Euclidean common midpoint | 95.91 | 87.88 | 53.79 |
| 200 | Euclidean oracle | 95.91 | 95.91 | 54.31 |
| 200 | Cosine selection + dot bound | 96.02 | 86.50 | 53.46 |
| 200 | Cosine selection + expected midpoint | 96.02 | 85.02 | 53.52 |
| 200 | Cosine selection + oracle | 96.02 | 96.02 | 54.34 |
| 500 | dot cutoff | 96.06 | 80.25 | 52.74 |
| 500 | dot centroid | 96.06 | 77.19 | 52.59 |
| 500 | dot common censored | 96.06 | 84.26 | 53.61 |
| 500 | dot oracle | 96.06 | 96.06 | 54.34 |
| 500 | Euclidean cutoff | 96.09 | 88.81 | 53.93 |
| 500 | Euclidean expected distance | 96.09 | 86.05 | 53.42 |
| 500 | Euclidean common midpoint | 96.09 | 90.42 | 53.70 |
| 500 | Euclidean oracle | 96.09 | 96.09 | 54.34 |
| 500 | Cosine selection + dot bound | 96.13 | 89.38 | 53.93 |
| 500 | Cosine selection + expected midpoint | 96.13 | 87.79 | 53.75 |
| 500 | Cosine selection + oracle | 96.13 | 96.13 | 54.34 |
| 1000 | dot cutoff | 96.13 | 84.40 | 53.53 |
| 1000 | dot centroid | 96.13 | 79.81 | 52.62 |
| 1000 | dot common censored | 96.13 | 87.16 | 53.72 |
| 1000 | dot oracle | 96.13 | 96.13 | 54.34 |
| 1000 | Euclidean cutoff | 96.12 | 90.61 | 54.07 |
| 1000 | Euclidean expected distance | 96.12 | 87.84 | 53.39 |
| 1000 | Euclidean common midpoint | 96.12 | 91.98 | 54.00 |
| 1000 | Euclidean oracle | 96.12 | 96.12 | 54.34 |
| 1000 | Cosine selection + dot bound | 96.13 | 91.21 | 54.05 |
| 1000 | Cosine selection + expected midpoint | 96.13 | 89.70 | 53.56 |
| 1000 | Cosine selection + oracle | 96.13 | 96.13 | 54.34 |

## New spherical IVF, rotation

| L | Method | Coverage % | Overlap % | Recall % |
|---:|---|---:|---:|---:|
| 10 | dot cutoff | 79.04 | 45.83 | 43.36 |
| 10 | dot centroid | 79.04 | 57.86 | 48.27 |
| 10 | dot common censored | 79.04 | 56.85 | 48.02 |
| 10 | dot oracle | 79.04 | 79.04 | 52.57 |
| 10 | Euclidean cutoff | 88.55 | 65.00 | 49.96 |
| 10 | Euclidean expected distance | 88.55 | 71.28 | 50.97 |
| 10 | Euclidean common midpoint | 88.55 | 71.68 | 51.02 |
| 10 | Euclidean oracle | 88.55 | 88.55 | 53.80 |
| 10 | Cosine selection + dot bound | 89.53 | 66.51 | 50.40 |
| 10 | Cosine selection + expected midpoint | 89.53 | 72.92 | 51.46 |
| 10 | Cosine selection + oracle | 89.53 | 89.53 | 53.90 |
| 25 | dot cutoff | 90.13 | 57.19 | 48.05 |
| 25 | dot centroid | 90.13 | 65.85 | 50.23 |
| 25 | dot common censored | 90.13 | 66.35 | 50.77 |
| 25 | dot oracle | 90.13 | 90.13 | 53.82 |
| 25 | Euclidean cutoff | 93.49 | 74.37 | 51.47 |
| 25 | Euclidean expected distance | 93.49 | 77.02 | 52.01 |
| 25 | Euclidean common midpoint | 93.49 | 78.85 | 52.41 |
| 25 | Euclidean oracle | 93.49 | 93.49 | 54.30 |
| 25 | Cosine selection + dot bound | 94.24 | 75.66 | 51.97 |
| 25 | Cosine selection + expected midpoint | 94.24 | 78.62 | 52.48 |
| 25 | Cosine selection + oracle | 94.24 | 94.24 | 54.34 |
| 50 | dot cutoff | 93.76 | 64.74 | 49.95 |
| 50 | dot centroid | 93.76 | 70.08 | 50.60 |
| 50 | dot common censored | 93.76 | 72.05 | 51.55 |
| 50 | dot oracle | 93.76 | 93.76 | 54.18 |
| 50 | Euclidean cutoff | 94.99 | 79.40 | 52.14 |
| 50 | Euclidean expected distance | 94.99 | 79.39 | 52.71 |
| 50 | Euclidean common midpoint | 94.99 | 82.75 | 53.03 |
| 50 | Euclidean oracle | 94.99 | 94.99 | 54.41 |
| 50 | Cosine selection + dot bound | 95.34 | 80.62 | 52.70 |
| 50 | Cosine selection + expected midpoint | 95.34 | 81.16 | 53.14 |
| 50 | Cosine selection + oracle | 95.34 | 95.34 | 54.36 |
| 100 | dot cutoff | 95.22 | 70.87 | 51.62 |
| 100 | dot centroid | 95.22 | 72.68 | 51.35 |
| 100 | dot common censored | 95.22 | 76.74 | 52.31 |
| 100 | dot oracle | 95.22 | 95.22 | 54.23 |
| 100 | Euclidean cutoff | 95.70 | 83.34 | 52.89 |
| 100 | Euclidean expected distance | 95.70 | 81.75 | 53.00 |
| 100 | Euclidean common midpoint | 95.70 | 86.02 | 53.23 |
| 100 | Euclidean oracle | 95.70 | 95.70 | 54.34 |
| 100 | Cosine selection + dot bound | 95.84 | 84.34 | 52.89 |
| 100 | Cosine selection + expected midpoint | 95.84 | 83.39 | 53.43 |
| 100 | Cosine selection + oracle | 95.84 | 95.84 | 54.31 |
| 122 | dot cutoff | 95.50 | 72.60 | 51.99 |
| 122 | dot centroid | 95.50 | 73.14 | 51.61 |
| 122 | dot common censored | 95.50 | 77.89 | 52.59 |
| 122 | dot oracle | 95.50 | 95.50 | 54.27 |
| 122 | Euclidean cutoff | 95.80 | 84.26 | 53.10 |
| 122 | Euclidean expected distance | 95.80 | 82.34 | 53.02 |
| 122 | Euclidean common midpoint | 95.80 | 86.73 | 53.64 |
| 122 | Euclidean oracle | 95.80 | 95.80 | 54.34 |
| 122 | Cosine selection + dot bound | 95.93 | 85.22 | 53.19 |
| 122 | Cosine selection + expected midpoint | 95.93 | 84.01 | 53.45 |
| 122 | Cosine selection + oracle | 95.93 | 95.93 | 54.31 |
| 200 | dot cutoff | 95.86 | 76.33 | 52.47 |
| 200 | dot centroid | 95.86 | 75.00 | 51.64 |
| 200 | dot common censored | 95.86 | 80.90 | 53.04 |
| 200 | dot oracle | 95.86 | 95.86 | 54.34 |
| 200 | Euclidean cutoff | 95.97 | 86.45 | 53.52 |
| 200 | Euclidean expected distance | 95.97 | 83.77 | 53.13 |
| 200 | Euclidean common midpoint | 95.97 | 88.55 | 53.78 |
| 200 | Euclidean oracle | 95.97 | 95.97 | 54.31 |
| 200 | Cosine selection + dot bound | 96.07 | 87.16 | 53.78 |
| 200 | Cosine selection + expected midpoint | 96.07 | 85.58 | 53.41 |
| 200 | Cosine selection + oracle | 96.07 | 96.07 | 54.31 |
| 500 | dot cutoff | 96.11 | 82.12 | 53.26 |
| 500 | dot centroid | 96.11 | 78.00 | 52.61 |
| 500 | dot common censored | 96.11 | 85.31 | 53.68 |
| 500 | dot oracle | 96.11 | 96.11 | 54.34 |
| 500 | Euclidean cutoff | 96.12 | 89.55 | 53.64 |
| 500 | Euclidean expected distance | 96.12 | 86.71 | 53.49 |
| 500 | Euclidean common midpoint | 96.12 | 91.12 | 53.95 |
| 500 | Euclidean oracle | 96.12 | 96.12 | 54.31 |
| 500 | Cosine selection + dot bound | 96.13 | 90.16 | 53.96 |
| 500 | Cosine selection + expected midpoint | 96.13 | 88.46 | 53.98 |
| 500 | Cosine selection + oracle | 96.13 | 96.13 | 54.34 |
| 1000 | dot cutoff | 96.13 | 85.73 | 53.54 |
| 1000 | dot centroid | 96.13 | 80.79 | 52.35 |
| 1000 | dot common censored | 96.13 | 88.31 | 53.74 |
| 1000 | dot oracle | 96.13 | 96.13 | 54.34 |
| 1000 | Euclidean cutoff | 96.13 | 91.43 | 53.93 |
| 1000 | Euclidean expected distance | 96.13 | 88.52 | 53.76 |
| 1000 | Euclidean common midpoint | 96.13 | 92.61 | 54.09 |
| 1000 | Euclidean oracle | 96.13 | 96.13 | 54.34 |
| 1000 | Cosine selection + dot bound | 96.13 | 91.72 | 54.07 |
| 1000 | Cosine selection + expected midpoint | 96.13 | 90.23 | 53.90 |
| 1000 | Cosine selection + oracle | 96.13 | 96.13 | 54.34 |

## Euclidean dimension split probe and scan-budget sweep, rotation

| Probes | Row budget equivalent probes | L | Coverage % | Overlap % | Recall % | Bytes |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 4 | 10 | 73.25 | 56.71 | 41.05 | 3,040 |
| 4 | 4 | 25 | 75.97 | 64.12 | 42.20 | 4,480 |
| 4 | 4 | 50 | 76.52 | 67.87 | 42.60 | 6,880 |
| 4 | 4 | 100 | 76.72 | 70.62 | 43.14 | 11,680 |
| 4 | 4 | 200 | 76.74 | 72.63 | 43.44 | 21,280 |
| 4 | 4 | 500 | 76.74 | 74.65 | 43.50 | 50,080 |
| 4 | 4 | 1000 | 76.74 | 75.59 | 43.56 | 98,080 |
| 16 | 16 | 10 | 84.03 | 62.80 | 47.39 | 3,424 |
| 16 | 16 | 25 | 88.00 | 71.61 | 48.92 | 4,864 |
| 16 | 16 | 50 | 89.04 | 76.42 | 49.59 | 7,264 |
| 16 | 16 | 100 | 89.49 | 79.85 | 50.20 | 12,064 |
| 16 | 16 | 200 | 89.65 | 82.57 | 50.90 | 21,664 |
| 16 | 16 | 500 | 89.68 | 85.31 | 50.93 | 50,464 |
| 16 | 16 | 1000 | 89.68 | 86.78 | 50.99 | 98,464 |
| 64 | 64 | 10 | 88.55 | 65.00 | 49.96 | 4,960 |
| 64 | 64 | 25 | 93.49 | 74.37 | 51.47 | 6,400 |
| 64 | 64 | 50 | 94.99 | 79.40 | 52.14 | 8,800 |
| 64 | 64 | 100 | 95.70 | 83.34 | 52.89 | 13,600 |
| 64 | 64 | 200 | 95.97 | 86.45 | 53.52 | 23,200 |
| 64 | 64 | 500 | 96.12 | 89.55 | 53.64 | 52,000 |
| 64 | 64 | 1000 | 96.13 | 91.43 | 53.93 | 100,000 |
| 128 | 128 | 10 | 89.54 | 65.39 | 50.73 | 7,008 |
| 128 | 128 | 25 | 94.82 | 74.77 | 52.54 | 8,448 |
| 128 | 128 | 50 | 96.40 | 79.95 | 53.02 | 10,848 |
| 128 | 128 | 100 | 97.29 | 83.95 | 53.72 | 15,648 |
| 128 | 128 | 200 | 97.64 | 87.08 | 54.38 | 25,248 |
| 128 | 128 | 500 | 97.85 | 90.32 | 54.58 | 54,048 |
| 128 | 128 | 1000 | 97.89 | 92.25 | 54.96 | 102,048 |
| 64 | 16 | 10 | 24.41 | 22.91 | 17.00 | 4,960 |
| 64 | 16 | 25 | 24.77 | 23.69 | 17.54 | 6,400 |
| 64 | 16 | 50 | 24.85 | 24.12 | 17.96 | 8,800 |
| 64 | 16 | 100 | 24.87 | 24.44 | 18.11 | 13,600 |
| 64 | 16 | 200 | 24.88 | 24.67 | 18.14 | 23,200 |
| 64 | 16 | 500 | 24.88 | 24.82 | 18.17 | 52,000 |
| 64 | 16 | 1000 | 24.88 | 24.86 | 18.13 | 100,000 |
| 128 | 64 | 10 | 47.19 | 41.28 | 29.31 | 7,008 |
| 128 | 64 | 25 | 48.50 | 44.18 | 30.54 | 8,448 |
| 128 | 64 | 50 | 49.00 | 45.70 | 31.06 | 10,848 |
| 128 | 64 | 100 | 49.17 | 46.83 | 31.21 | 15,648 |
| 128 | 64 | 200 | 49.26 | 47.65 | 31.45 | 25,248 |
| 128 | 64 | 500 | 49.29 | 48.45 | 31.49 | 54,048 |
| 128 | 64 | 1000 | 49.29 | 48.79 | 31.64 | 102,048 |
