# IVF breadth and worker return depth

Local simulation on all 3,490 evaluation queries with eight workers and one upper-bound merge.
Each worker sends its best L hits across all selected lists. The final result has ten documents.
Coverage counts exhaustive top-ten IDs in the candidate union. Overlap counts them in the final ten.
Recall measures the fraction of labeled relevant documents in the final ten, averaged across queries.
The 16 shared settings reproduce the previous 64-probe run exactly for all three metrics, unique candidates and payload.

## Same modeled message size

Routing IDs take four bytes each and returned hits take twelve. Each row costs 13,600 bytes per query across eight workers, including query and header bytes. Scoring work varies.

| Layout | Lists | L | Mean rows | Coverage % | Overlap % | Recall % |
|---|---:|---:|---:|---:|---:|---:|
| contiguous | 4 | 120 | 38,990 | 76.22 | 62.16 | 42.82 |
| contiguous | 16 | 116 | 149,108 | 89.03 | 68.27 | 48.44 |
| contiguous | 64 | 100 | 577,346 | 94.75 | 68.26 | 50.98 |
| rotation | 4 | 120 | 38,990 | 76.27 | 63.33 | 42.94 |
| rotation | 16 | 116 | 149,108 | 89.11 | 70.18 | 49.11 |
| rotation | 64 | 100 | 577,346 | 95.04 | 70.79 | 51.54 |

## 4 lists with the row budget of 4 lists

Mean rows per query per worker 38,990. Changes are in percentage points relative to scanning 64 full lists at the same L and layout. Intervals use ±1.96 paired standard errors across queries.

| Layout | L | Bytes | Coverage % | Overlap % | Recall % | Δ overlap | Δ recall |
|---|---:|---:|---:|---:|---:|---:|---:|
| contiguous | 10 | 3,040 | 65.84 | 40.30 | 36.57 | -2.85 ± 0.57 | -5.41 ± 1.17 |
| contiguous | 25 | 4,480 | 73.42 | 49.40 | 39.54 | -4.75 ± 0.66 | -6.79 ± 1.18 |
| contiguous | 50 | 6,880 | 75.44 | 55.47 | 41.28 | -6.20 ± 0.70 | -7.46 ± 1.20 |
| contiguous | 100 | 11,680 | 76.14 | 60.86 | 42.60 | -7.40 ± 0.73 | -8.38 ± 1.20 |
| contiguous | 122 | 13,792 | 76.22 | 62.25 | 42.84 | -7.77 ± 0.75 | -8.36 ± 1.18 |
| contiguous | 200 | 21,280 | 76.32 | 65.35 | 43.07 | -8.60 ± 0.76 | -8.79 ± 1.19 |
| contiguous | 500 | 50,080 | 76.34 | 69.81 | 43.49 | -10.52 ± 0.80 | -9.06 ± 1.17 |
| contiguous | 1000 | 98,080 | 76.34 | 72.40 | 43.69 | -11.91 ± 0.82 | -9.62 ± 1.15 |
| rotation | 10 | 3,040 | 67.27 | 42.24 | 37.38 | -3.61 ± 0.57 | -5.89 ± 1.14 |
| rotation | 25 | 4,480 | 73.98 | 51.41 | 40.32 | -5.71 ± 0.67 | -7.73 ± 1.19 |
| rotation | 50 | 6,880 | 75.64 | 57.43 | 41.91 | -7.30 ± 0.72 | -8.07 ± 1.18 |
| rotation | 100 | 11,680 | 76.21 | 62.21 | 43.06 | -8.57 ± 0.74 | -8.47 ± 1.18 |
| rotation | 122 | 13,792 | 76.27 | 63.43 | 42.97 | -9.09 ± 0.75 | -8.93 ± 1.17 |
| rotation | 200 | 21,280 | 76.33 | 66.25 | 43.32 | -10.05 ± 0.77 | -9.22 ± 1.17 |
| rotation | 500 | 50,080 | 76.34 | 70.53 | 43.68 | -11.45 ± 0.81 | -9.42 ± 1.15 |
| rotation | 1000 | 98,080 | 76.34 | 72.88 | 43.66 | -12.76 ± 0.83 | -9.75 ± 1.16 |

## 16 lists with the row budget of 16 lists

Mean rows per query per worker 149,108. Changes are in percentage points relative to scanning 64 full lists at the same L and layout. Intervals use ±1.96 paired standard errors across queries.

| Layout | L | Bytes | Coverage % | Overlap % | Recall % | Δ overlap | Δ recall |
|---|---:|---:|---:|---:|---:|---:|---:|
| contiguous | 10 | 3,424 | 74.16 | 43.13 | 40.37 | -0.01 ± 0.30 | -1.60 ± 0.72 |
| contiguous | 25 | 4,864 | 84.36 | 53.57 | 44.39 | -0.59 ± 0.35 | -1.93 ± 0.73 |
| contiguous | 50 | 7,264 | 87.57 | 60.83 | 46.77 | -0.85 ± 0.37 | -1.97 ± 0.75 |
| contiguous | 100 | 12,064 | 88.90 | 67.04 | 48.17 | -1.21 ± 0.38 | -2.81 ± 0.72 |
| contiguous | 122 | 14,176 | 89.05 | 68.65 | 48.63 | -1.37 ± 0.39 | -2.58 ± 0.73 |
| contiguous | 200 | 21,664 | 89.30 | 72.46 | 49.16 | -1.49 ± 0.40 | -2.69 ± 0.74 |
| contiguous | 500 | 50,464 | 89.43 | 78.21 | 49.64 | -2.13 ± 0.42 | -2.91 ± 0.73 |
| contiguous | 1000 | 98,464 | 89.44 | 81.52 | 50.13 | -2.79 ± 0.43 | -3.18 ± 0.70 |
| rotation | 10 | 3,424 | 76.03 | 45.48 | 41.83 | -0.37 ± 0.30 | -1.43 ± 0.70 |
| rotation | 25 | 4,864 | 85.26 | 56.21 | 45.91 | -0.90 ± 0.35 | -2.13 ± 0.74 |
| rotation | 50 | 7,264 | 88.02 | 63.19 | 47.76 | -1.54 ± 0.37 | -2.22 ± 0.73 |
| rotation | 100 | 12,064 | 88.99 | 69.02 | 48.97 | -1.76 ± 0.39 | -2.56 ± 0.72 |
| rotation | 122 | 14,176 | 89.14 | 70.56 | 49.14 | -1.97 ± 0.39 | -2.77 ± 0.73 |
| rotation | 200 | 21,664 | 89.37 | 74.02 | 49.62 | -2.28 ± 0.40 | -2.92 ± 0.73 |
| rotation | 500 | 50,464 | 89.44 | 79.43 | 50.27 | -2.56 ± 0.42 | -2.84 ± 0.71 |
| rotation | 1000 | 98,464 | 89.44 | 82.44 | 50.53 | -3.20 ± 0.43 | -2.88 ± 0.72 |

## 64 lists with the row budget of 64 lists

Mean rows per query per worker 577,346. Changes are in percentage points relative to scanning 64 full lists at the same L and layout. Intervals use ±1.96 paired standard errors across queries.

| Layout | L | Bytes | Coverage % | Overlap % | Recall % | Δ overlap | Δ recall |
|---|---:|---:|---:|---:|---:|---:|---:|
| contiguous | 10 | 4,960 | 76.66 | 43.15 | 41.97 | +0.00 ± 0.00 | +0.00 ± 0.00 |
| contiguous | 25 | 6,400 | 88.55 | 54.16 | 46.33 | +0.00 ± 0.00 | +0.00 ± 0.00 |
| contiguous | 50 | 8,800 | 92.80 | 61.68 | 48.74 | +0.00 ± 0.00 | +0.00 ± 0.00 |
| contiguous | 100 | 13,600 | 94.75 | 68.26 | 50.98 | +0.00 ± 0.00 | +0.00 ± 0.00 |
| contiguous | 122 | 15,712 | 95.10 | 70.02 | 51.21 | +0.00 ± 0.00 | +0.00 ± 0.00 |
| contiguous | 200 | 23,200 | 95.51 | 73.95 | 51.86 | +0.00 ± 0.00 | +0.00 ± 0.00 |
| contiguous | 500 | 52,000 | 95.81 | 80.34 | 52.55 | +0.00 ± 0.00 | +0.00 ± 0.00 |
| contiguous | 1000 | 100,000 | 95.87 | 84.31 | 53.31 | +0.00 ± 0.00 | +0.00 ± 0.00 |
| rotation | 10 | 4,960 | 78.92 | 45.85 | 43.27 | +0.00 ± 0.00 | +0.00 ± 0.00 |
| rotation | 25 | 6,400 | 90.00 | 57.11 | 48.05 | +0.00 ± 0.00 | +0.00 ± 0.00 |
| rotation | 50 | 8,800 | 93.57 | 64.72 | 49.98 | +0.00 ± 0.00 | +0.00 ± 0.00 |
| rotation | 100 | 13,600 | 95.04 | 70.79 | 51.54 | +0.00 ± 0.00 | +0.00 ± 0.00 |
| rotation | 122 | 15,712 | 95.28 | 72.52 | 51.90 | +0.00 ± 0.00 | +0.00 ± 0.00 |
| rotation | 200 | 23,200 | 95.62 | 76.30 | 52.54 | +0.00 ± 0.00 | +0.00 ± 0.00 |
| rotation | 500 | 52,000 | 95.85 | 81.98 | 53.10 | +0.00 ± 0.00 | +0.00 ± 0.00 |
| rotation | 1000 | 100,000 | 95.87 | 85.63 | 53.41 | +0.00 ± 0.00 | +0.00 ± 0.00 |

## 128 lists with the row budget of 128 lists

Mean rows per query per worker 1,148,454. Changes are in percentage points relative to scanning 64 full lists at the same L and layout. Intervals use ±1.96 paired standard errors across queries.

| Layout | L | Bytes | Coverage % | Overlap % | Recall % | Δ overlap | Δ recall |
|---|---:|---:|---:|---:|---:|---:|---:|
| contiguous | 10 | 7,008 | 76.99 | 42.94 | 42.12 | -0.21 ± 0.17 | +0.14 ± 0.39 |
| contiguous | 25 | 8,448 | 89.40 | 53.95 | 46.41 | -0.21 ± 0.18 | +0.09 ± 0.41 |
| contiguous | 50 | 10,848 | 93.94 | 61.48 | 48.84 | -0.19 ± 0.20 | +0.10 ± 0.43 |
| contiguous | 100 | 15,648 | 96.23 | 68.26 | 50.99 | +0.01 ± 0.20 | +0.01 ± 0.44 |
| contiguous | 122 | 17,760 | 96.62 | 69.99 | 51.49 | -0.03 ± 0.20 | +0.29 ± 0.40 |
| contiguous | 200 | 25,248 | 97.20 | 74.00 | 52.21 | +0.05 ± 0.20 | +0.36 ± 0.43 |
| contiguous | 500 | 54,048 | 97.60 | 80.42 | 53.24 | +0.09 ± 0.21 | +0.69 ± 0.41 |
| contiguous | 1000 | 102,048 | 97.68 | 84.58 | 54.03 | +0.27 ± 0.22 | +0.72 ± 0.38 |
| rotation | 10 | 7,008 | 79.41 | 45.70 | 43.40 | -0.15 ± 0.17 | +0.13 ± 0.40 |
| rotation | 25 | 8,448 | 91.04 | 57.16 | 48.09 | +0.05 ± 0.18 | +0.04 ± 0.42 |
| rotation | 50 | 10,848 | 94.95 | 64.62 | 50.29 | -0.10 ± 0.19 | +0.32 ± 0.41 |
| rotation | 100 | 15,648 | 96.61 | 70.93 | 52.07 | +0.15 ± 0.19 | +0.53 ± 0.41 |
| rotation | 122 | 17,760 | 96.92 | 72.60 | 52.32 | +0.08 ± 0.20 | +0.42 ± 0.42 |
| rotation | 200 | 25,248 | 97.34 | 76.48 | 52.95 | +0.18 ± 0.20 | +0.42 ± 0.41 |
| rotation | 500 | 54,048 | 97.62 | 82.30 | 53.90 | +0.32 ± 0.21 | +0.80 ± 0.39 |
| rotation | 1000 | 102,048 | 97.68 | 86.05 | 54.24 | +0.42 ± 0.21 | +0.83 ± 0.37 |

## 64 lists with the row budget of 16 lists

Mean rows per query per worker 149,108. Changes are in percentage points relative to scanning 16 full lists at the same L and layout. Intervals use ±1.96 paired standard errors across queries.

| Layout | L | Bytes | Coverage % | Overlap % | Recall % | Δ overlap | Δ recall |
|---|---:|---:|---:|---:|---:|---:|---:|
| contiguous | 10 | 4,960 | 23.69 | 19.79 | 15.80 | -23.34 ± 0.76 | -24.57 ± 1.78 |
| contiguous | 25 | 6,400 | 24.57 | 21.89 | 16.81 | -31.68 ± 0.85 | -27.58 ± 1.83 |
| contiguous | 50 | 8,800 | 24.80 | 23.00 | 17.18 | -37.83 ± 0.86 | -29.59 ± 1.83 |
| contiguous | 100 | 13,600 | 24.87 | 23.74 | 17.57 | -43.30 ± 0.84 | -30.60 ± 1.85 |
| contiguous | 122 | 15,712 | 24.88 | 23.90 | 17.76 | -44.75 ± 0.84 | -30.87 ± 1.86 |
| contiguous | 200 | 23,200 | 24.89 | 24.21 | 18.06 | -48.25 ± 0.83 | -31.10 ± 1.87 |
| contiguous | 500 | 52,000 | 24.89 | 24.60 | 18.07 | -53.61 ± 0.79 | -31.57 ± 1.87 |
| contiguous | 1000 | 100,000 | 24.89 | 24.76 | 18.19 | -56.77 ± 0.78 | -31.94 ± 1.87 |
| rotation | 10 | 4,960 | 23.99 | 20.66 | 16.32 | -24.82 ± 0.77 | -25.52 ± 1.80 |
| rotation | 25 | 6,400 | 24.65 | 22.46 | 17.17 | -33.75 ± 0.85 | -28.75 ± 1.83 |
| rotation | 50 | 8,800 | 24.82 | 23.31 | 17.79 | -39.88 ± 0.85 | -29.97 ± 1.85 |
| rotation | 100 | 13,600 | 24.88 | 24.01 | 17.92 | -45.01 ± 0.84 | -31.06 ± 1.86 |
| rotation | 122 | 15,712 | 24.89 | 24.13 | 17.92 | -46.43 ± 0.83 | -31.22 ± 1.86 |
| rotation | 200 | 23,200 | 24.89 | 24.43 | 18.06 | -49.59 ± 0.82 | -31.56 ± 1.86 |
| rotation | 500 | 52,000 | 24.89 | 24.70 | 18.07 | -54.73 ± 0.79 | -32.19 ± 1.86 |
| rotation | 1000 | 100,000 | 24.89 | 24.81 | 18.04 | -57.62 ± 0.77 | -32.49 ± 1.87 |

## 128 lists with the row budget of 64 lists

Mean rows per query per worker 577,346. Changes are in percentage points relative to scanning 64 full lists at the same L and layout. Intervals use ±1.96 paired standard errors across queries.

| Layout | L | Bytes | Coverage % | Overlap % | Recall % | Δ overlap | Δ recall |
|---|---:|---:|---:|---:|---:|---:|---:|
| contiguous | 10 | 7,008 | 43.69 | 30.92 | 24.66 | -12.23 ± 0.60 | -17.32 ± 1.59 |
| contiguous | 25 | 8,448 | 47.08 | 36.36 | 27.26 | -17.79 ± 0.68 | -19.07 ± 1.68 |
| contiguous | 50 | 10,848 | 48.20 | 39.88 | 27.97 | -21.79 ± 0.71 | -20.78 ± 1.66 |
| contiguous | 100 | 15,648 | 48.71 | 42.49 | 28.95 | -25.77 ± 0.71 | -22.02 ± 1.69 |
| contiguous | 122 | 17,760 | 48.77 | 43.20 | 29.00 | -26.83 ± 0.71 | -22.21 ± 1.68 |
| contiguous | 200 | 25,248 | 48.86 | 44.69 | 29.48 | -29.26 ± 0.72 | -22.37 ± 1.69 |
| contiguous | 500 | 54,048 | 48.93 | 46.62 | 30.15 | -33.72 ± 0.70 | -22.40 ± 1.72 |
| contiguous | 1000 | 102,048 | 48.94 | 47.58 | 30.29 | -36.74 ± 0.69 | -23.02 ± 1.72 |
| rotation | 10 | 7,008 | 44.69 | 32.61 | 25.93 | -13.24 ± 0.61 | -17.33 ± 1.63 |
| rotation | 25 | 8,448 | 47.56 | 38.11 | 28.17 | -19.00 ± 0.69 | -19.88 ± 1.69 |
| rotation | 50 | 10,848 | 48.41 | 41.37 | 29.06 | -23.35 ± 0.71 | -20.92 ± 1.70 |
| rotation | 100 | 15,648 | 48.76 | 43.66 | 29.37 | -27.12 ± 0.70 | -22.16 ± 1.69 |
| rotation | 122 | 17,760 | 48.82 | 44.23 | 29.39 | -28.29 ± 0.71 | -22.52 ± 1.70 |
| rotation | 200 | 25,248 | 48.89 | 45.46 | 29.72 | -30.85 ± 0.71 | -22.82 ± 1.70 |
| rotation | 500 | 54,048 | 48.93 | 47.13 | 29.99 | -34.85 ± 0.70 | -23.11 ± 1.70 |
| rotation | 1000 | 102,048 | 48.93 | 47.91 | 30.27 | -37.72 ± 0.68 | -23.14 ± 1.71 |
