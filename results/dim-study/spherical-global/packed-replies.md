# Lossless dimension-split replies at fixed query budgets

8,841,823 documents, 3,490 queries, eight workers, fixed rotation, global spherical IVF K=1024 with 64 probes, Euclidean local scores. All ranks use one response per worker. The offline scan retained 512 hits per worker for independent prefix replays. Each replay decoded and checked every transmitted ID and FP32 bit pattern before ranking. Payload includes the encoded lists, actual packed reply lengths, 48 FP32 query coordinates and 52 modeled header bytes per worker. Transport overhead and latency were unmeasured.

## Same prefixes and the original common midpoint

| L | Original bytes | Packed mean bytes | Saved | Coverage / overlap / recall (%) |
|---:|---:|---:|---:|---:|
| 10 | 4,640 | 3,053.0 | 34.2% | 88.55 / 71.05 / 50.96 |
| 50 | 7,200 | 4,579.3 | 36.4% | 94.99 / 82.58 / 52.87 |
| 100 | 10,400 | 6,374.7 | 38.7% | 95.70 / 85.87 / 53.55 |
| 150 | 13,600 | 8,122.6 | 40.3% | 95.88 / 87.41 / 53.72 |

## Spend the savings on longer ranked prefixes

Each worker stops before its next complete hit would exceed its share of the cap. Both columns give coverage / overlap / labeled recall at 10 in percent.

| IDs | Cap | Mean bytes | Max bytes | Hits/worker, mean (min–max) | Common midpoint | Distance scale, censored |
|---|---:|---:|---:|---:|---:|---:|
| Route position | 4,640 | 4,625.4 | 4,637 | 51.3 (46–57) | 95.09 / 82.76 / 53.01 | 95.09 / 83.46 / 53.39 |
| Route position | 7,200 | 7,186.3 | 7,198 | 123.2 (110–134) | 95.81 / 86.70 / 53.85 | 95.81 / 87.21 / 53.72 |
| Route position | 10,400 | 10,386.8 | 10,399 | 215.9 (197–233) | 96.01 / 88.65 / 53.88 | 96.01 / 88.93 / 53.91 |
| Route position | 12,672 | 12,658.9 | 12,671 | 282.8 (261–302) | 96.05 / 89.57 / 53.80 | 96.05 / 89.87 / 53.89 |
| 24-bit absolute | 13,600 | 13,584.8 | 13,598 | 276.3 (258–287) | 96.05 / 89.48 / 53.92 | 96.05 / 89.82 / 53.89 |
| Route position | 13,600 | 13,587.0 | 13,598 | 310.3 (287–330) | 96.07 / 89.76 / 53.82 | 96.07 / 90.07 / 53.89 |

## Paired changes versus the original fixed prefixes

Each cap uses its original common-midpoint prefix as the reference. Changes and approximate 95% intervals use query-level paired standard errors in percentage points. These are exploratory comparisons on the existing evaluation set.

| Cap | Method | Overlap change | Recall change |
|---:|---|---:|---:|
| 4,640 | common_midpoint | +11.71 ± 0.41 | +2.05 ± 0.77 |
| 4,640 | distance_midpoint | +12.07 ± 0.38 | +2.05 ± 0.70 |
| 4,640 | distance_censored | +12.40 ± 0.39 | +2.43 ± 0.74 |
| 4,640 | list_prior | +6.11 ± 0.47 | +0.36 ± 0.80 |
| 7,200 | common_midpoint | +4.12 ± 0.29 | +0.98 ± 0.53 |
| 7,200 | distance_midpoint | +4.38 ± 0.25 | +0.81 ± 0.46 |
| 7,200 | distance_censored | +4.63 ± 0.27 | +0.85 ± 0.51 |
| 7,200 | list_prior | -0.57 ± 0.39 | -0.21 ± 0.64 |
| 10,400 | common_midpoint | +2.78 ± 0.24 | +0.33 ± 0.44 |
| 10,400 | distance_midpoint | +2.79 ± 0.22 | +0.21 ± 0.41 |
| 10,400 | distance_censored | +3.06 ± 0.23 | +0.36 ± 0.42 |
| 10,400 | list_prior | -1.40 ± 0.35 | -0.70 ± 0.58 |
| 13,600 | common_midpoint | +2.35 ± 0.23 | +0.10 ± 0.39 |
| 13,600 | distance_midpoint | +2.41 ± 0.21 | +0.14 ± 0.36 |
| 13,600 | distance_censored | +2.66 ± 0.22 | +0.17 ± 0.39 |
| 13,600 | list_prior | -1.37 ± 0.33 | -0.61 ± 0.49 |

The previous LPT IVF run measured 96.13% overlap and 54.34% recall. With the same FP32 query and header model its requests and headers alone average 12,702.6 bytes. The 12,672-byte case stays below this average even if list and reply data cost zero. No speed comparison was made.

## Encoding and scoring

Each route contains 64 ten-bit list numbers. The worker flattens those lists in shared order and uses the bit width of the largest possible offset. A uint32 mapping back to original IDs takes 35.37 MB at the coordinator. Absolute IDs dispense with that mapping. A two-byte count precedes the hits. Write the first ordered float key in full, then encode successive nonnegative key gaps with order-12 Exp-Golomb codes. Count byte padding per reply.

The distance-scale estimator uses |cutoff| × √(2/48) as a local scale. This approximation comes from the relative standard deviation of squared distance under independent centered Gaussian coordinate differences of equal variance. The actual cutoff is an order statistic. The model uses the observed scores and the upper bounds on missing scores to infer a shared shift. The censored variant uses the resulting conditional estimate directly. The midpoint variant averages it with the cutoff. The list prior subtracts the gap from the best centroid similarity divided by eight for each missing contribution. All observed contributions stay exact.
