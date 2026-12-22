# Grid partitioning and censored Euclidean scores

8,841,823 documents, 3,490 evaluation queries, eight workers, spherical IVF with 1,024 lists and 64 probes. Each document goes to group ID modulo G, where G is 1, 2 or 4. Within a group the existing rotated 384 coordinates are split into contiguous blocks. Each worker stores about one eighth of the embedding values. All eight workers participate. A worker receives the relevant query slice and all 64 list IDs. Each response contains L uint32 document IDs and L FP32 scores. Total modeled bytes per query are 8 × (52 + 4 × block width + 4 × 64 + 8 × L). No live network or failure test was performed.

## Equal budgets and smaller replies

The baseline uses whole-list placement and the same uint32 ID model. Overlap@10 compares to exhaustive retrieval. Recall@10 uses the relevance labels. Coverage is the fraction of the exhaustive top ten appearing in any worker reply. All grid rows use the original distance-censored estimator scaled to the block width.

| Groups × parts | Width | L | B/query | Coverage | Overlap | Recall | Certified queries | Same top-ten set as IVF |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| IVF (LPT) | 384 | 10 | 13,598.6 | — | 96.13% | 54.34% | — | — |
| 1 × 8 | 48 | 150 | 13,600 | 95.88% | 87.86% | 53.64% | 749 | 1,747 |
| 2 × 4 | 96 | 126 | 13,600 | 96.13% | 94.66% | 54.34% | 2,600 | 2,981 |
| 4 × 2 | 192 | 78 | 13,600 | 96.13% | 96.08% | 54.34% | 3,411 | 3,460 |
| 4 × 2 | 192 | 50 | 11,808 | 96.13% | 96.01% | 54.36% | 3,354 | 3,428 |
| 4 × 2 | 192 | 30 | 10,528 | 96.13% | 95.82% | 54.33% | 3,243 | 3,364 |
| 4 × 2 | 192 | 20 | 9,888 | 96.13% | 95.49% | 54.30% | 3,064 | 3,265 |
| 4 × 2 | 192 | 10 | 9,248 | 96.12% | 94.21% | 54.03% | 2,435 | 2,899 |

## When an estimate is unnecessary

Each returned score is minus one half of the local squared distance. The last returned score bounds every missing score from above. Let T be the tenth highest fully observed total. If fewer than ten complete documents exist, retain all candidates. Otherwise discard any incomplete document whose observed sum plus its missing workers' cutoffs is strictly below T. For an unseen document the bound is the sum of cutoffs in its group. If all incomplete and unseen bounds are strictly below T, the top ten are exact under the local scoring kernel within the probed lists. Equality is deliberately inconclusive. The full-vector IVF replies are used only for evaluation. Every certified set agreed with the IVF reference on this dataset.

| Groups × parts | L | Complete exhaustive top-ten hits / 34,900 | Incomplete candidates | Requiring estimation | Certified % |
|---|---:|---:|---:|---:|---:|
| 1 × 8 | 10 | 3,907 | 164,768 | 164,768 | 0.00% |
| 1 × 8 | 50 | 12,450 | 923,409 | 847,717 | 9.03% |
| 1 × 8 | 100 | 16,407 | 1,939,692 | 1,572,313 | 16.82% |
| 1 × 8 | 150 | 18,461 | 2,986,703 | 2,184,012 | 21.46% |
| 2 × 4 | 10 | 18,343 | 144,768 | 131,783 | 10.43% |
| 2 × 4 | 50 | 29,246 | 817,038 | 269,609 | 57.88% |
| 2 × 4 | 100 | 31,104 | 1,722,575 | 325,504 | 71.29% |
| 2 × 4 | 126 | 31,530 | 2,206,446 | 342,184 | 74.50% |
| 2 × 4 | 150 | 31,813 | 2,659,220 | 336,578 | 76.82% |
| 4 × 2 | 10 | 32,330 | 120,164 | 17,979 | 69.77% |
| 4 × 2 | 20 | 33,199 | 253,282 | 8,115 | 87.79% |
| 4 × 2 | 30 | 33,398 | 392,574 | 3,975 | 92.92% |
| 4 × 2 | 50 | 33,485 | 681,884 | 1,670 | 96.10% |
| 4 × 2 | 78 | 33,519 | 1,101,674 | 971 | 97.74% |
| 4 × 2 | 100 | 33,535 | 1,439,884 | 457 | 98.45% |
| 4 × 2 | 150 | 33,544 | 2,225,728 | 179 | 99.05% |

## Scoring ablation

For isotropic Gaussian coordinate differences, half the squared distance in a block has a Gamma distribution with shape equal to half the block width. The censored likelihood uses each observed distance and the probability of exceeding each missing worker's distance threshold. Estimate one common rate per candidate and impute conditional tail means. The relative variant first divides each distance by its worker's cutoff and restores the original scale after estimation. Both variants are approximations for real embeddings. The models have no fitted query parameters. The columns below give overlap / recall at ten in percent.

| Groups × parts | L | Cutoff | Distance censored | Gamma | Relative Gamma |
|---|---:|---:|---:|---:|---:|
| 1 × 8 | 10 | 64.997 / 49.957 | 70.897 / 51.039 | 70.616 / 50.561 | 70.960 / 51.010 |
| 1 × 8 | 50 | 79.404 / 52.142 | 83.246 / 53.221 | 82.997 / 52.930 | 83.258 / 53.183 |
| 1 × 8 | 100 | 83.341 / 52.887 | 86.461 / 53.417 | 86.192 / 53.336 | 86.487 / 53.417 |
| 1 × 8 | 150 | 85.183 / 53.245 | 87.857 / 53.637 | 87.602 / 53.565 | 87.880 / 53.637 |
| 2 × 4 | 10 | 80.748 / 53.340 | 85.149 / 53.617 | 84.908 / 53.264 | 85.169 / 53.560 |
| 2 × 4 | 50 | 91.516 / 54.119 | 93.003 / 54.262 | 92.943 / 54.205 | 93.054 / 54.234 |
| 2 × 4 | 100 | 93.458 / 54.200 | 94.315 / 54.300 | 94.261 / 54.272 | 94.344 / 54.300 |
| 2 × 4 | 126 | 93.877 / 54.257 | 94.665 / 54.343 | 94.610 / 54.343 | 94.668 / 54.343 |
| 2 × 4 | 150 | 94.149 / 54.286 | 94.888 / 54.286 | 94.865 / 54.315 | 94.900 / 54.286 |
| 4 × 2 | 10 | 92.613 / 54.162 | 94.206 / 54.033 | 94.195 / 54.019 | 94.221 / 54.033 |
| 4 × 2 | 20 | 94.894 / 54.300 | 95.490 / 54.300 | 95.510 / 54.300 | 95.490 / 54.300 |
| 4 × 2 | 30 | 95.461 / 54.329 | 95.822 / 54.329 | 95.828 / 54.329 | 95.834 / 54.329 |
| 4 × 2 | 50 | 95.797 / 54.372 | 96.011 / 54.358 | 96.009 / 54.329 | 96.009 / 54.358 |
| 4 × 2 | 78 | 95.977 / 54.358 | 96.080 / 54.343 | 96.074 / 54.343 | 96.083 / 54.343 |
| 4 × 2 | 100 | 96.037 / 54.372 | 96.109 / 54.343 | 96.109 / 54.343 | 96.112 / 54.343 |
| 4 × 2 | 150 | 96.095 / 54.343 | 96.117 / 54.343 | 96.120 / 54.343 | 96.120 / 54.343 |

The substantial gain comes from increasing the coordinates seen together before worker selection. Changing the score model alone barely changes the original eight-part results. Grid partitioning changes failure behavior. With four groups, losing one worker removes half the coordinates of about one quarter of the documents. The eight-part layout loses one eighth of the coordinates of all documents. The offline study assumes a healthy system and counts payloads with fixed headers. The settings are exploratory comparisons on the same evaluation queries.
