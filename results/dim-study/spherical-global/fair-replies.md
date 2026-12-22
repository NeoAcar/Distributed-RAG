# Lossless worker responses across retrieval methods

8,841,823 documents, 3,490 queries, 8 workers. All IVF runs use spherical K=1024 and 64 probes. Dimension workers score rotated 48-dimensional slices by squared Euclidean distance. Full-vector workers score 384-dimensional vectors by dot product. Each active baseline worker returns its best ten across all selected lists combined. Both IVF placements reproduce the earlier ordered top-ten digest. Exhaustive search reproduces the reference overlap and recall. Every decoded ID and FP32 score was checked bit for bit. This experiment models one round locally and excludes transport overhead, latency and codec runtime.

## Mean payload by method

Raw candidates use uint32 IDs and FP32 scores. Packed IDs index the worker's own scanned documents. Scores use a full first key and order-12 Exp-Golomb gaps. Reply bytes per active worker include a two-byte count and byte padding. Per-query totals include 52 header bytes per active worker, uncompressed FP32 query coordinates, route IDs (32 bits raw, 10 bits packed, padded per worker) and replies.

| Method | Hits/worker | Bits/ID | Bits/score | Raw reply B | Packed reply B | Reply saving | Packed routes B/query | Raw total B/query | Packed total B/query |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Doc split | 10 | 21.00 | 22.56 | 80 | 56.95 | 28.82% | 0.00 | 13,344.0 | 13,159.6 |
| IVF whole lists (LPT) | 10 | 16.51 | 22.64 | 80 | 51.44 | 35.70% | 82.99 | 13,598.6 | 13,197.1 |
| IVF striped | 10 | 16.86 | 22.89 | 80 | 52.19 | 34.77% | 640.00 | 15,392.0 | 13,761.5 |
| Dim split | 10 | 19.86 | 24.24 | 80 | 57.62 | 27.98% | 640.00 | 4,640.0 | 3,053.0 |
| Dim split | 50 | 19.86 | 19.49 | 400 | 248.41 | 37.90% | 640.00 | 7,200.0 | 4,579.3 |
| Dim split | 100 | 19.86 | 17.77 | 800 | 472.84 | 40.90% | 640.00 | 10,400.0 | 6,374.7 |
| Dim split | 150 | 19.86 | 16.88 | 1,200 | 691.32 | 42.39% | 640.00 | 13,600.0 | 8,122.6 |

Doc split uses shard offsets. IVF uses offsets in the probed lists assigned to each worker. Striped IVF keeps every eighth entry within each list. Dimension workers scan all probed IDs. IVF and dimension decoding assume a shared list order and a coordinator mapping from list positions to document IDs.

## Retrieval at comparable budgets

Dimension workers each receive one eighth of a baseline's mean total byte budget, rounded down to a whole byte. Each stops before the first hit that would exceed its share. The response-only row caps the candidate packet at the mean LPT response bytes per provisioned worker, rounded down. Fixed caps leave unused space. The previous 13,600-byte cap is included for context.

| Method or dimension budget | Hits/worker | Reply B/worker | Total B/query | Overlap@10 | Labeled recall@10 |
|---|---:|---:|---:|---:|---:|
| Doc split | 10.00 | 56.95 | 13,159.6 | 100.00% | 56.51% |
| Dim split at Doc split total budget | 297.00 | 1,318.36 | 13,138.9 | 90.01% | 53.86% |
| IVF whole lists (LPT) | 10.00 | 51.44 | 13,197.1 | 96.13% | 54.34% |
| Dim split at IVF whole lists (LPT) total budget | 298.19 | 1,323.37 | 13,179.0 | 90.00% | 53.86% |
| IVF striped | 10.00 | 52.19 | 13,761.5 | 96.13% | 54.34% |
| Dim split at IVF striped total budget | 315.02 | 1,394.37 | 13,747.0 | 90.13% | 53.90% |
| Dim split at LPT reply cap (51 B) | 8.32 | 48.83 | 2,982.6 | 68.78% | 50.72% |
| Dim split at 13,600 B | 310.28 | 1,374.38 | 13,587.0 | 90.07% | 53.89% |

Dimension rows use the same distance-scale censored estimator throughout. Overlap measures agreement with the exhaustive top ten. Recall uses the labeled relevant documents. The JSONL also includes the three other ranking variants. Longer prefixes can have smaller average score gaps. Compare top-ten packets when isolating the effect of placement on compression.
