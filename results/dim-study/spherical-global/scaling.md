# Scaling checks for the one-round protocol

The corpus has 8,841,823 documents. We use 3,490 queries, 384 dimensions, 1,024 spherical IVF lists, 64 probes and top 10. Each candidate is a uint32 row ID and an FP32 score. Byte counts model application messages in both directions. The [scaling laws](../../../SCALING_LAWS.md) define the notation and assumptions.

## Fixed workload and variable worker count

The busiest-worker ratio divides the mean maximum number of scanned rows by the mean number per provisioned worker. LPT and striped loads come from the frozen routes. Equal dimension blocks give a ratio of one for coordinate work. The last column is a budget calculation assuming all owners are active. No dimension ranking at two or four workers is inferred.

| Workers | LPT peak / mean | Striped peak / mean | Doc split B | LPT B | Striped B | Dim B at L=150 | L matching full-fanout LPT |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | 1.1134 | 1.0001 | 3,336 | 3,592.0 | 3,848.0 | 4,552 | 90 |
| 4 | 1.2749 | 1.0002 | 6,672 | 6,928.0 | 7,696.0 | 7,568 | 130 |
| 8 | 1.5418 | 1.0004 | 13,344 | 13,598.6 | 15,392.0 | 13,600 | 150 |

## Fixed worker count and variable prefix length

These are measurements for eight workers with the same rotation and distance-censored estimator. U counts distinct returned document IDs. The missing column counts absent block scores across that union before bound-based pruning. Every row scans the same lists.

| L | Oversampling | B/query | Mean U | Mean missing | Coverage | Overlap | Labeled recall |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 10 | 1× | 4,640 | 48.33 | 306.65 | 88.55% | 70.90% | 51.04% |
| 50 | 5× | 7,200 | 269.11 | 1,752.87 | 94.99% | 83.25% | 53.22% |
| 100 | 10× | 10,400 | 563.48 | 3,707.82 | 95.70% | 86.46% | 53.42% |
| 150 | 15× | 13,600 | 866.18 | 5,729.45 | 95.88% | 87.86% | 53.64% |

## Coverage after losing replies

We remove the same workers for every query, with fixed routing, no replicas and no retries. Each dimension column averages all worker subsets of the given size. The worst column takes the minimum dataset-wide mean among those subsets. The document and LPT columns are expected coverage under uniform failures, using single-owner placement. These are fractions of exhaustive top-ten IDs still represented in received replies. A partial score is sufficient for representation. A represented ID may still rank poorly.

| Failed | Subsets | Doc split | LPT | Dim L=10 | Dim L=50 | Dim L=100 | Dim L=150 | Worst L=150 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 1 | 100.00% | 96.13% | 88.55% | 94.99% | 95.70% | 95.88% | 95.88% |
| 1 | 8 | 87.50% | 84.12% | 86.83% | 94.58% | 95.49% | 95.74% | 95.72% |
| 2 | 28 | 75.00% | 72.10% | 84.58% | 93.98% | 95.17% | 95.52% | 95.47% |
| 3 | 56 | 62.50% | 60.08% | 81.53% | 93.06% | 94.64% | 95.15% | 95.06% |
| 4 | 70 | 50.00% | 48.07% | 77.28% | 91.60% | 93.74% | 94.49% | 94.37% |
| 5 | 56 | 37.50% | 36.05% | 71.09% | 89.06% | 92.06% | 93.20% | 93.02% |
| 6 | 28 | 25.00% | 24.03% | 61.47% | 84.07% | 88.48% | 90.29% | 89.95% |
| 7 | 8 | 12.50% | 12.02% | 44.68% | 71.51% | 78.40% | 81.52% | 80.75% |
| 8 | 1 | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |

### Number of workers returning each exhaustive top-ten ID

| L | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 10 | 3,997 | 4,781 | 5,312 | 4,868 | 3,966 | 3,144 | 2,575 | 2,350 | 3,907 |
| 50 | 1,748 | 1,143 | 1,884 | 2,353 | 2,815 | 3,356 | 4,007 | 5,144 | 12,450 |
| 100 | 1,500 | 580 | 1,150 | 1,669 | 2,112 | 2,696 | 3,674 | 5,112 | 16,407 |
| 150 | 1,439 | 383 | 815 | 1,313 | 1,791 | 2,350 | 3,384 | 4,964 | 18,461 |
