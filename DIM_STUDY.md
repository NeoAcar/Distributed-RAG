# Coded dimension splitting

This CPU experiment lives in [src/dim_study](src/dim_study). It reads the frozen course inputs and writes JSON Lines to stdout. It never updates the course index, search protocol, report or slides.

[Scaling laws for one-round search](SCALING_LAWS.md) · [Worker loads, message sizes and failure coverage](results/dim-study/spherical-global/scaling.md)

## Findings

The learned layout raised the common energy of held-out queries for every worker count. [Energy results](results/dim-study/energy.jsonl) use 3,490 validation queries for fitting and 3,490 separate evaluation queries for testing.

| Workers | Independent expectation | Contiguous | Random | Magnitude | Learned |
|---:|---:|---:|---:|---:|---:|
| 2 | 50% | 49.99% | 49.94% | 49.80% | **57.55%** |
| 4 | 25% | 25.05% | 24.86% | 24.72% | **33.57%** |
| 8 | 12.5% | 12.49% | 12.42% | 12.37% | **20.22%** |

### Healthy search at 64 probes

The [eight-worker sweep](results/dim-study/healthy-p64.jsonl) scored an average of 575,899.30 candidates per query across the original 64 evaluation queries. The FP32 baseline reproduced the [course ordered-ID digest](results/full-cloud/lpt8.csv). Rounding to signed integers changed **4** of the 64 ordered top tens. Overlap@10 moved from 0.97031 to 0.96875. Both had labeled Recall@10 of 0.55469. Every integer method returned the same scores and IDs as direct integer scoring.

| Integer method | Mean refined rows | Mean bytes | Local p50 ms | Local p95 ms |
|---|---:|---:|---:|---:|
| Document lists | — | 8,096 | 30.15 | 38.20 |
| Striped documents | — | 9,888 | 37.13 | 45.35 |
| Protected striped documents | — | 9,888 | 36.94 | 42.77 |
| Contiguous dimensions | — | 36,860,787 | 57.27 | 83.75 |
| Contiguous with idle parity | — | 36,860,787 | 58.37 | 83.92 |
| Contiguous with mean | — | 36,860,787 | 66.97 | 82.99 |
| Contiguous, two bits | 2,248.31 | 1,443,336 | 102.00 | 126.26 |
| Contiguous, four bits | 39.66 | 2,383,102 | 102.63 | 125.46 |
| Contiguous, eight bits | 10.80 | 4,683,927 | 101.01 | 124.21 |
| Learned with mean | — | 36,860,787 | 70.20 | 88.26 |
| Learned with norm bounds | 575,899.30 | 55,289,564 | 184.06 | 219.21 |
| Learned, two bits | 1,607.02 | 1,381,771 | 103.40 | 130.49 |
| Learned, four bits | 36.23 | 2,382,774 | 104.67 | 125.51 |
| Learned, eight bits | 10.75 | 4,683,922 | 103.07 | 131.79 |

At two bits, learning cut the number of refinements by 28.5% compared with contiguous mean subtraction. Total modeled traffic fell by only 4.3% because the first round sends a fixed number of bits per worker and candidate. The norm bound retained every candidate. The 12.5% dimension parity overhead amounts to 848,815,008 additional bytes for the integer vectors. The striped document code needs 849,143,808 extra bytes including padding.

### Single failures at four probes

The [failure sweep](results/dim-study/failures-p4.jsonl) uses the same 64 queries at four probes to keep the FP32 working set small. It includes healthy controls, each of eight unavailable data workers and parity-only failures for protected methods. The healthy FP32 digest matches the corresponding course run. FP32 dimension splitting changed at most one ordered ranking per protected failure case. The integer baseline differed from the healthy FP32 ordering on six queries.

All 99 protected integer failure configurations recovered the direct integer top ten including scores on all 64 queries. The table shows worst outcomes over the eight data-worker failures. Each column takes its own worst worker. Ordered recovery uses the healthy integer result as the reference.

| Integer method | Min ordered recovery | Min overlap@10 | Min Recall@10 | Max mean bytes | Max local p95 ms |
|---|---:|---:|---:|---:|---:|
| Document lists | 73.44% | 0.66094 | 0.39844 | 2,832 | 6.55 |
| Striped documents | 20.31% | 0.66563 | 0.37500 | 6,972 | 3.98 |
| Protected striped documents | 100% | 0.78125 | 0.47656 | 278,199 | 5.88 |
| Unprotected dimensions | 0% | 0.69688 | 0.47656 | 2,170,246 | 6.21 |
| Learned dimensions, four bits | 100% | 0.78125 | 0.47656 | 145,539 | 10.48 |

The learned four-bit method used about 48% fewer bytes than protected striping with one data worker down. Healthy traffic at this probe count was 165,207 versus 7,968 bytes. The two methods have similar parity storage. The observed healthy communication penalty and higher local latency do not justify a paid Google Cloud run at this point. No distributed timings or network measurements are claimed. The experiment makes no novelty claim.

## Reproduce the local study

Run from the repository root. The energy command needs only the aligned `data/paired/queries.npy` and `queries.json`. The search commands also use the complete `data/rowcache`, `data/full-truth.npz`, `artifacts/cloud-mirror/routing.npz`, `artifacts/fit/assign-8.u16` and `results/full-cloud/freeze.json`. See the [cloud workflow](CLOUD.md) for the original data preparation. If the local mirror is missing, see [the replay script](scripts/replay.sh) for the command that builds it from the frozen model.

```bash
cargo build --locked --release
target/release/distrag dim-study --help
target/release/distrag dim-study energy
export RAYON_NUM_THREADS=8
export MALLOC_MMAP_THRESHOLD_=131072
target/release/distrag dim-study suite --workers 8 --queries 64 --precision int16 --probes 64
target/release/distrag dim-study suite --workers 8 --queries 64 --precision both --probes 4 --failed all
```

One configuration can be run independently. This example measures the healthy case and loss of data worker 2 using the same queries twice.

```bash
target/release/distrag dim-study bench --workers 4 --permutation learned \
  --parity mean --bits 4 --probes 16 --failed 2 --queries 8 --repeats 2
```

- `--method documents` uses the course largest-list-first placement. `striped` assigns row position modulo worker count within each list. `protected` additionally stores the elementwise sum of each stripe at the coordinator. A missing row's score equals the parity score minus the surviving scores. Partial final stripes use zero padding.
- `--method dimension` supports `--parity off`, `recovery` or `mean`. The common query is zero, zero until failure, or the coordinate-wise worker mean respectively. With protection, loss of data worker f sets the common query to its query slice. The remaining workers score their query slices minus that common query. Loss of parity alone sets the common query to zero. One unavailable worker is the limit. The ID of the failed worker is supplied in advance.
- `--failed all` runs a healthy control and disables every data worker individually. Protected configurations also run with only parity disabled. `--probes 0` selects all lists. Each query follows the original FP32 router before scoring in either precision.
- Every run verifies the full vector, centroid and assignment SHA-256 hashes and checks query vectors and IDs against the exhaustive reference. Only the union of selected lists is materialized. Integer mode streams the FP32 baseline while loading rows. The full primary payload is 6.79 GB in integer mode or 13.58 GB in FP32. Allow additional space for parity, metadata, repacking and scores. The optional glibc setting above limits retention of large freed buffers. Fewer queries or probes can reduce resident memory. All 270 row blocks are read even for one query.

## Learning and certification

Validation queries alone determine the signed layout. Greedy groups start with the largest remaining second moment. Each added coordinate maximizes the absolute sum of cross terms with the signed group. Single sign flips and cross-group swaps with optimized signs continue while they improve the objective. A group contributes one coordinate per worker at the same offset. Both vectors receive the same signed permutation. The random control uses seed 411. Magnitude order sorts descending validation mean absolute value. For normalized queries, common energy is the sum of squared group sums divided by the worker count.

Integer mode rounds both vectors after scaling by 4,095. At most eight signed coordinates add to 32,760 in absolute value. The mean rounds to a shared integer vector, which preserves the parity identity. All products and sums use signed 64-bit scores. For each healthy and protected search the runner requires identical scores and ordered top-ten IDs to a direct integer dot product over the selected rows. Ties favor smaller passage IDs. This certificate covers only the selected lists unless all lists are searched. FP32 runs use the course dot product and report any differences from the original unsplit ranking.

For 2, 4 or 8 bits, workers pack correction scores in blocks of up to 1,024 positions. A block stores a signed minimum and positive integer width `1 + ((max - min) >> bits)`. A code records the floor of the offset divided by the width. Its inclusive interval extends from the bucket start to one less than the next start. The coordinator adds these intervals to the exact parity contribution. It rejects a candidate only when its upper bound is strictly below the tenth largest lower bound. It refines **every** survivor using the original worker scores. No local top-ten filter participates. The separate `--bounds norm` control rounds both norms upward with integer square roots and requests scores only for survivors of the Cauchy–Schwarz test.

## Reading the measurements

- Overlap@10 compares with the stored exhaustive FP32 neighbors. Recall@10 averages the fraction of each query's labeled positives found. Ordered recovery compares with a healthy, direct, same-precision search of identical lists. Exact score and ID recovery additionally requires identical scores. Changed rankings count query executions including repeats against the healthy FP32 baseline. For failures this includes the effect of missing contributions.
- Latency covers local query transformation, worker scoring, packing, pruning, refinement and merging on one host. It excludes data loading, repacking, reference computation, IVF routing, failure detection and networking. Configurations and failures are shuffled with seed 411 within each resident layout for every query and repetition. Layout order is fixed. These timings cannot be compared directly with the cloud TCP measurements.
- Modeled bytes are application payloads per query. Each exchange includes a 40-byte request and 12-byte reply header per participating worker. Initial requests include query slices and explicit 32-bit list numbers. Document replies contain 64-bit IDs paired with scores, with additional aligned survivor scores during protected recovery. FP32 scores use four bytes and integer scores use eight. Dimension replies share scan order. Intervals include 16 metadata bytes per block and byte-rounded packed codes. Refinement sends 32-bit positions and receives exact scores from every active worker. Norm filtering occurs before the first exchange. Transport framing is excluded.
- Worker counts measure rows, so a dimension row contains only 1/P of a document. Imbalance divides the largest count by the mean across all configured workers, including disabled workers. Coordinator dot-product multiply-adds exclude merging and interval arithmetic. Storage covers vectors, parity and any 32-bit per-slice norms for the full corpus. It excludes IDs, shared routing, temporary buffers and allocator overhead. Deltas use the corresponding healthy configuration.

## Single-round FP32 experiment

Run `target/release/distrag dim-study single --workers 8 --probes 64 --queries 64` for the [local simulation](results/dim-study/single.jsonl). The original Google Cloud Spark assignments and centroids determine the same candidate lists for all workers. There is no worker-specific clustering, quantization, parity or second request. Local block streaming bounds memory. It does not measure network latency.

The document layout uses the verified 131,072-passage Spark fit sample. It greedily distributes coordinates across equal-width groups and swaps pairs to reduce the sum of squared within-group second moments. This targets balanced contributions for independent document pairs. No query vectors or relevance judgments enter the layout. The comparison uses contiguous coordinates.

Each simulated worker scans the selected rows once and retains its highest 1,000 partial scores. Each trial exposes only the requested prefix to the coordinator. For each ID in the union, substitute the worker's last returned score for every missing entry. Subtracting the same sum of cutoffs from all candidates leaves a sum of positive excesses. This ranks by an optimistic bound over the union. It cannot guarantee exact recovery and can favor outliers on a single worker.

Coverage measures the fraction of exhaustive FP32 top-ten neighbors present anywhere in the union. Overlap measures the fraction in the merged ten. Agreement compares the merged ten with direct scoring in the selected IVF lists. Recall uses labeled positives. Modeled bytes include the split FP32 query, explicit list IDs, request and reply headers, and 12 bytes per returned hit. Cutoffs are implicit in the sorted replies.

### Distributed FP32 replay

The TCP implementation uses eight workers and the document-only permutation at 64 probes and 100 results per worker. The coordinator receives 800 partial scores per query in one round. The worker replies contain 64-bit document IDs and FP32 scores. Each worker keeps only its own 48 dimensions. The worker protocol assumes little-endian Linux hosts and an isolated, trusted network. Keep the unauthenticated service off public interfaces.

1. Run `cargo build --release --locked`, then `target/release/distrag dim-study tcp-pack artifacts/single-workers` with a new output directory. The packer checks the original inputs and the document sample. Allow about 14 GB for eight shards. Use only outputs from a successful run.
2. Copy the binary and one numbered shard to each worker. Verify file hashes after transfer. On worker zero run `./distrag dim-study tcp-worker 0.bin 10.83.0.11:7878`. Increment the file number and private IP together through worker seven. Wait for READY on each.
3. Copy the binary to the coordinator with `data/fit.f32`, `results/full-cloud/{fit-8,freeze}.json`, `artifacts/cloud-mirror/routing.npz`, `artifacts/fit/assign-8.u16`, `data/full-truth.npz` and both paired query files. Preserve relative paths. The coordinator independently derives the permutation. The request checks the worker ID and permutation via a digest, and the coordinator verifies each scan count.
4. In Bash on the coordinator run `./distrag dim-study tcp-bench 10.83.0.{11..18}:7878`. The order of addresses matters. Each of three passes performs four warm-ups followed by 64 serial queries over persistent connections. Latency includes query permutation, parallel requests, scoring, transfer and cutoff merging. It excludes precomputed routing, startup, connection setup, encoding and scoring of evaluation metrics. Payload counts exclude TCP/IP overhead.
5. Stop the services and delete temporary machines, disks, firewall rules and network after saving results.

At limit 100 the local document-only permutation achieved 96.56% coverage and 69.69% overlap, versus 96.25% and 68.75% for contiguous coordinates. Labeled Recall@10 was 52.34% versus 53.91%. With 640 exhaustive neighbor positions, 618 reached the coordinator and 446 survived cutoff ranking. Direct FP32 scoring in the same lists found 621. The largest loss in this sample occurred during merging. A missing score's upper bound may substantially exceed its actual value.

[Google Cloud measurements](results/dim-study/google-single.jsonl) used the original us-central1-a topology of one e2-standard-8 coordinator and eight e2-highmem-2 workers. Across three passes the ordered-ID digests were identical. All three matched local coverage, overlap, labeled recall and the 13,600-byte application payload per query. Median latency ranged from 30.10 to 30.41 ms and p95 from 33.09 to 33.23 ms. These are single-round TCP timings with precomputed routes. The earlier course measurements included routing and were collected separately.

## Dimension homogenization

Run `cargo run --release --locked -- dim-study balance --workers 8 --probes 64` for the [local retrieval sweep](results/dim-study/balance.jsonl). Run `target/release/distrag dim-study pairs --workers 8` for [balance diagnostics](results/dim-study/pairs.jsonl) without the candidate search. Both use the original exhaustive top ten per query, even if the router or local truncation misses a neighbor. Each layout is applied identically to queries and documents after determining the original IVF routes. Query vectors and labels play no role in fitting.

For one query and neighbor, let (s_i) be worker i's signed partial dot product. Measure contribution balance as

```text
B = 100 × (sum of s_i)² / (P × sum of s_i²)
```

This applies Jain's fairness formula to signed contributions. The score is 100 for equal nonzero contributions and 100/P if only one worker contributes. Opposing contributions can cancel and produce zero. The implementation also assigns zero to an all-zero vector. For positive total similarity this equals 100 divided by one plus the squared coefficient of variation. A score of 80 means the standard deviation across workers is half the mean. It does not measure recall or CPU utilization. For example, 26/24/27/23 gives 99.60 and 70/15/10/5 gives 47.62.

The main metric averages B across 640 pairs. The lower tenth percentile highlights uneven pairs. The paired standard error uses 64 query-level differences versus contiguous splitting, each averaged over ten neighbors. It describes this sample, with no correction for multiple comparisons. For comparison, the energy diagnostics substitute each worker's squared slice norm for its dot product. The runner checks the sum of transformed partial scores against each full FP32 dot product with an absolute tolerance of 0.00001.

The seven layouts progress from simple coordinate assignments to orthogonal mixing.

1. Contiguous dimensions form the baseline.
2. Random shuffling uses seed 411.
3. Energy balancing sorts by total squared coordinate magnitude and assigns each coordinate to the lightest worker with space.
4. Global second-moment partitioning separates coordinates with high squared cross moments using greedy placement and swaps.
5. IVF-aware partitioning uses the same optimization with the sample-population-weighted average of the squared within-list second moments. It reconstructs the fit sample's original row IDs with the frozen seed and uses the Spark assignments.
6. Signed Hadamard mixing uses the same random shuffle, independent signs and three normalized 128-dimensional Walsh–Hadamard blocks. Interleaving coefficients shares every block across all workers without padding.
7. Optimized rotation starts from the global second-moment permutation. Four seeded sweeps pair coordinates across workers and search 32 angles per pair for a reduction in the squared within-worker second moments. This is a heuristic, with no guarantee of a global optimum.

The fit sample consists of 131,072 document embeddings. The candidate sweep uses the original single-round cutoff rule and FP32 scores at eight local return limits. The transformations were evaluated locally. The earlier Google Cloud run only covered the global second-moment permutation.

### Eight workers, 64 probes, 100 hits per worker

| Layout | Mean contribution balance | 10th percentile | Query energy balance | Neighbor energy balance | Coverage@10 | Overlap@10 | Labeled Recall@10 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Contiguous | 95.14 | 91.57 | 96.86 | 96.44 | 96.25% | 68.75% | 53.91% |
| Random | 95.20 | 92.29 | 96.69 | 96.47 | 96.56% | 67.66% | 54.69% |
| Energy balancing | 94.65 | 90.77 | 96.35 | 96.57 | 95.94% | 71.56% | 53.91% |
| Global second moment | 95.31 | 91.62 | 96.69 | 96.87 | 96.56% | 69.69% | 52.34% |
| IVF-aware second moment | 95.05 | 90.79 | 96.54 | 96.81 | 96.41% | 73.13% | 52.34% |
| Signed Hadamard | 95.13 | 91.61 | 96.58 | 96.79 | 96.41% | 68.75% | 49.22% |
| Optimized rotation | 95.57 | 92.08 | 96.97 | 96.99 | 96.72% | 70.00% | 52.34% |

The rotation improved mean balance by 0.43 points with paired standard error 0.34. It won on 35 of 64 queries, so the sample provides weak evidence for a consistent gain. The IVF-aware permutation had the highest overlap at seven of eight return limits (25 through 1,000), despite slightly lower mean balance than contiguous splitting. At 100 it recovered 468 of 640 exhaustive neighbors versus 440 for contiguous splitting. Its labeled recall fell by 1.56 percentage points. Balance measures contributions on true neighbors alone. Local ranks also depend on the partial scores of competing documents.

Two independent runs reproduced the balance measurements. All 16 original contiguous and global second-moment retrieval rows matched the earlier sweep. Maximum absolute FP32 score discrepancy on the measured pairs was below 0.00000023.

## Expanded balance study

The [expanded results](results/dim-study/pairs-all.jsonl) cover all 3,490 evaluation queries. Each layout uses exactly the same 34,900 top-ten pairs and 349,000 top-100 pairs. A query contributes equally to each mean. The top ten are included in the top 100. This expands contribution-balance measurement only. The return limits in the earlier retrieval tables count local hits per worker and are independent of the number of reference neighbors.

Run these commands from the repository root. Generate the reference once and reuse it for subsequent runs.

```bash
.venv/bin/python scripts/dim-truth.py
cargo run --release --locked -- dim-study pairs --queries all --workers 8
```

The Python script uses PyTorch CPU matrix multiplication to score all 8,841,823 rows per query in blocks of 32,768. It keeps the best 100 from each block, merges by descending FP32 score and ascending passage ID, verifies the frozen corpus hash and saves an uncompressed reference in `data/dim-truth-100.npz`. Its ordered ID matrix has SHA-256 `d9d9224d8abbee5412d9250f3a6ef413ebaf63b7a9e756dfada5c6233ae6a520` over little-endian signed 64-bit entries in query-major order. The old reference is unchanged. The Rust pass verifies the query vectors and IDs, rechecks the corpus hash, retrieves the reference rows and computes all worker contributions without candidate truncation.

All 64 original top-ten sets matched. Positions nine and ten swapped for evaluation row 51 (zero-based), where the two FP64 dot products differ by about 0.000000017. That reordering has no effect on the balance metric. A separate FP64 dot-product check of one retained neighbor per query found a maximum absolute discrepancy below 0.00000048.

| Layout | Top 10 mean | Top 100 mean | Top 100 p10 | Top 100 gain | Paired SE | Queries improved |
|---|---:|---:|---:|---:|---:|---:|
| contiguous | 94.812 | 93.484 | 88.719 | +0.000 | 0.000 | — |
| random | 94.726 | 93.377 | 88.470 | -0.107 | 0.050 | 1678 |
| energy | 94.791 | 93.476 | 88.705 | -0.008 | 0.049 | 1733 |
| document | 95.003 | 93.762 | 89.173 | +0.278 | 0.048 | 1904 |
| ivf | 95.381 | 94.211 | 89.791 | +0.727 | 0.046 | 2112 |
| hadamard | 94.963 | 93.642 | 88.997 | +0.158 | 0.049 | 1815 |
| rotation | 95.190 | 93.982 | 89.593 | +0.498 | 0.047 | 1983 |

The IVF-aware permutation led both depths. At depth 100 it gained 0.727 balance points versus contiguous splitting. The approximate 95% interval for that paired mean difference is 0.64 to 0.82 points, treating queries as independent. This measures the balance of similarity contributions. The following sweep measures retrieval quality on the same queries.

## Retrieval quality against untouched dimension splitting

[All paired comparisons](results/dim-study/comparison.md) · [Raw results](results/dim-study/retrieval-all.jsonl)

The control uses the original dimensions in contiguous order with one round of upper-bound merging. For every layout and local return limit we subtract this control at the **same limit on the same query**. The full-vector IVF score is recorded as a diagnostic. All 56 runs share 3,490 evaluation queries, 8 workers, 64 probes and 48 FP32 coordinates per worker. Only the first ten IDs of the expanded top-100 reference enter coverage and overlap. Labeled recall uses the dataset's relevance judgments. A worker's prefix of size L determines its own cutoff, so shorter trials never use information from the rest of the 1,000 retained scores.

Optimized rotation had the highest overlap at every limit. At 50 hits per worker, overlap rose from 61.68% to 64.72% and labeled recall rose from 48.74% to 49.98%. At 100 hits per worker, overlap improved by 2.53 percentage points, while the 0.56-point recall gain had a paired 95% interval of −0.33 to +1.44 points. The IVF-aware permutation had the best contribution balance but lost 0.17 recall points at 100. This illustrates why balance alone cannot select the best retrieval method. The results are exploratory because multiple layouts and limits were compared on the same evaluation set.

After generating the expanded reference as described above, run locally with the following commands.

```bash
RAYON_NUM_THREADS=10 RUSTFLAGS='-C target-cpu=native' cargo run --locked --release -- dim-study balance --queries all > results/dim-study/retrieval-all.jsonl
python3 scripts/dim-comparison.py > results/dim-study/comparison.md
```

The local scoring kernel processes up to 16 documents at a time, preserving the original FP32 accumulation order. The 64-query replay reproduced all 56 earlier coverage, overlap, labeled recall and candidate count results. Payload size is modeled. No new latency measurements were collected.

## IVF breadth and worker return depth

[Comparison tables](results/dim-study/probes.md) · [Raw results](results/dim-study/probes-all.jsonl)

```bash
RAYON_NUM_THREADS=10 RUSTFLAGS='-C target-cpu=native' cargo run --locked --release -- dim-study probes > results/dim-study/probes-all.jsonl
python3 scripts/dim-probes.py > results/dim-study/probes.md
```

This local simulation uses the same 8,841,823 documents, all 3,490 evaluation queries, frozen 1,024-list IVF index, contiguous control and document-trained rotation. Each worker scores 48 FP32 dimensions. The router ranks lists once per query using full-vector centroid distance. Each worker selects L candidates across its entire scan and the coordinator merges once with worker cutoffs. L ranges from 10 to 1,000 for a final top ten.

* Full scans use the nearest 4, 16, 64 or 128 lists. The simulator shares scores across settings by keeping the best 1,000 hits in each disjoint band of centroid ranks. The top 1,000 of the union can be recovered from these prefixes.
* Partial scans redistribute the exact row count of the nearest 16 lists over 64 lists, or of 64 over 128. Within each list the experiment uses a uniform shuffle shared across workers (seed 411). The cumulative row quota after each list equals the floor of the target count times the cumulative fraction of rows in the wider scope. This preserves each query's exact budget despite unequal lists. These results test uniform subsampling with one seed. They do not evaluate a learned or query-dependent ordering within a list.
* The candidate response always includes 8 × L hits. Modeled bytes include the split query, headers, list IDs and responses. With variable-length routing, widening 16 to 64 adds 1,536 bytes and widening 64 to 128 adds 2,048 bytes. The alternate fixed_route_bytes model reserves 128 list IDs per worker. Both assume the sampling policy and list sizes are shared in advance. The simulator reuses the wider full scan to evaluate subsets, so row counts describe the logical search budget and cannot establish latency.
* The extra limits 116 and 120 allow a separate comparison with exactly equal variable-length message sizes. Paired differences are exploratory across multiple settings.

## One-round centroid-based estimates

[Comparison tables](results/dim-study/estimates.md) · [Raw results](results/dim-study/estimates-all.jsonl)

```bash
RAYON_NUM_THREADS=10 RUSTFLAGS='-C target-cpu=native' cargo run --locked --release -- dim-study estimates > results/dim-study/estimates-all.jsonl
python3 scripts/dim-estimates.py > results/dim-study/estimates.md
```

All 3,490 queries use 64 probes, eight workers, both contiguous and rotation layouts, and the previous eight candidate limits. Each method uses the same union and observed partial scores. For each missing score we cap the estimate at that worker's cutoff. Global means use the frozen IVF centroids. Local means use four independent K-means subclusters per worker within each global list, fitted on the existing 131,072-document sample using ten iterations, followed by full-corpus assignment. This is a local refinement of the global partition. Independent clustering across the entire local shard has yet to be tested.

Radius methods add query-slice norm times the maximum residual within the corresponding cluster. Residual methods use the document-specific residual norm. These are upper bounds in real arithmetic by Cauchy–Schwarz; the FP32 implementation adds a small numerical margin, rather than implementing certified interval arithmetic. Remaining mean uses the sum of all vectors and count in each local subcluster, subtracts the scores and count of observed hits, and estimates the missing scores by the remaining mean. It uses no fitted query parameters. All methods preserve the one-round message protocol and require coordinator-side metadata.

With 32-bit metadata and packed 16-bit global assignments, global mean adds approximately 17.7 MB for the assignment table if it is not already resident. Global cluster radii add 32 KiB, global document residuals add 282.9 MB. Local subcluster assignments add 70.7 MB with one byte per worker per document, plus approximately 6.3 MB of FP32 centroids. Local cluster radii add 128 KiB and local document residuals add another 282.9 MB. Remaining mean adds approximately 12.8 MB of FP64 vector sums and 64-bit counts. Values exclude allocator overhead and the shared global centroid table. Local tags could be encoded in two bits each. No new distributed latency was measured.

## Independent local K-means

[Comparison tables](results/dim-study/local-kmeans.md) · [K=1024 results](results/dim-study/local-kmeans-1024.jsonl) · [K=256 results](results/dim-study/local-kmeans-256.jsonl)

```bash
RAYON_NUM_THREADS=10 RUSTFLAGS='-C target-cpu=native' cargo run --locked --release -- dim-study local-kmeans 1024 > results/dim-study/local-kmeans-1024.jsonl
RAYON_NUM_THREADS=10 RUSTFLAGS='-C target-cpu=native' cargo run --locked --release -- dim-study local-kmeans 256 > results/dim-study/local-kmeans-256.jsonl
python3 scripts/dim-local-kmeans.py > results/dim-study/local-kmeans.md
```

This experiment fits independent Euclidean K-means models in each worker's 48-dimensional space. Each model initializes from the first K rows of the fixed 131,072-document random sample, runs ten Lloyd iterations, and assigns all 8,841,823 documents to their nearest local center. The assignment does not use global cluster labels. Global-local NMI (arithmetic mean entropy normalization) and ARI are computed from full-corpus contingency tables per worker. The retrieval experiment preserves the original 64 global IVF probes and per-worker top-L candidate selection, comparing global cutoff against local centroid, cluster radius, document residual, and remaining mean estimates. No query training or second round is used.

The remaining mean is computed over the intersection of each local cluster with the query's selected global lists, after subtracting observed hits. The simulator accumulates this aggregate during scoring. For an implementation with no additional query-time communication, the coordinator would need offline vector sums and populations for each nonempty (global list, local cluster, worker) intersection. This is algebraically equivalent to the simulated aggregate up to FP32 rounding. Its metadata cost can be substantial and this experiment does not implement or measure that distributed execution. A dense table with 48 FP32 values and a u32 count per intersection uses 1.64 GB for K=1024 and 0.41 GB for K=256. The center-only estimate requires 141.5 MB for eight u16 local IDs per document and 1.57 MB or 0.39 MB for local centroids. Per-document residuals require another 282.9 MB. Radius bounds use the same numerical slack as the previous experiment. The report verifies coverage and every cutoff score against the original all-query run. Candidate selection is kept fixed here, and local geometry-aware selection remains a separate experiment.

## Missing partial score distribution

[All distributions](results/dim-study/missing.md) · [Raw counts](results/dim-study/missing-all.jsonl)

```bash
RAYON_NUM_THREADS=10 RUSTFLAGS='-C target-cpu=native' cargo run --locked --release -- dim-study missing --workers 8 --probes 64 --queries all > results/dim-study/missing-all.jsonl
python3 scripts/dim-missing.py > results/dim-study/missing.md
```

For each exhaustive top-one or top-ten neighbor, count the number of workers that did not return its score at each candidate limit. Top-one has 3,490 observations and top-ten has 34,900 query-document observations. Separate counts identify neighbors outside the selected IVF lists. Also record how many queries contain all reference neighbors in the candidate union and how many contain all their partial scores. Every top-ten distribution reproduces the previous coverage as one minus the fraction missing all eight scores. All estimates tested earlier preserve these counts because they reuse the same candidate selection.

## Oracle diagnostics for missing score estimates

[Tables](results/dim-study/score-errors.md) · [Raw statistics by missing-part count](results/dim-study/score-errors-256.jsonl)

```bash
RAYON_NUM_THREADS=10 RUSTFLAGS='-C target-cpu=native' cargo run --locked --release -- dim-study score-errors 256 > results/dim-study/score-errors-256.jsonl
python3 scripts/dim-score-errors.py > results/dim-study/score-errors.md
```

Reproduce the original candidate lists and independent K=256 local clusters. After selection, a separate offline pass computes all eight true partial scores for every candidate in the union of the maximum prefixes. The exact scores are used only to evaluate estimation errors, and observed scores are checked against the same FP32 dot product. For each candidate limit, report signed error (estimate minus truth), MAE, RMSE and over/underestimation frequencies for missing parts and their summed document score error. Complete scores and absent documents are excluded from error averages and counted separately. Cohorts are exhaustive top-ten versus other candidates, and labeled relevant versus candidates absent from the relevance judgments. The per-missing-count breakdown reconciles exactly with the prior missing-part histograms.

A prospective document-only geometry experiment will use the distance margin between a document's assigned global centroid and a competing global centroid. For document x, assigned center a, competitor b, define coordinate margin m_i = (x_i-b_i)^2 - (x_i-a_i)^2. A dimension partition can minimize the variance of the per-worker sum of these signed margins around the full margin divided by eight. This is expressible with the document-only second moment E[m m^T] and the existing balanced partition optimizer. It targets preservation of global centroid decisions after splitting, while preserving exact full-vector geometry through coordinate permutation. Compare independent local K-means NMI/ARI, centroid assignment agreement, missing-part counts, score bias and retrieval metrics before drawing conclusions. This proposed transformation has not yet been implemented or evaluated.

## Global/local intersections and cluster-specific orthogonal alignment

[Comparison tables](results/dim-study/cluster-geometry.md) · [Raw results](results/dim-study/cluster-geometry.jsonl)

```bash
OPENBLAS_NUM_THREADS=4 .venv/bin/python scripts/dim-geometry-target.py
RAYON_NUM_THREADS=10 RUSTFLAGS='-C target-cpu=native' cargo run --locked --release -- dim-study cluster-geometry > results/dim-study/cluster-geometry.jsonl
python3 scripts/dim-cluster-geometry.py > results/dim-study/cluster-geometry.md
```

All three methods use the same independent K=256 initial clusters, 3,490 queries, eight workers, contiguous and rotation layouts, and the same 64 global IVF probes and worker top-L candidates. The intersection method estimates missing partial scores with the original-coordinate mean of documents sharing both the original global IVF list and the worker-local cluster. An additional population-mean control uses the full local cluster mean, allowing comparison with the earlier sample-fitted centroid.

For the two alignment methods, prepare a shared 48-dimensional PCA projection of the frozen global centroids, weighted by their document counts. It retains 66.58% of the between-centroid variance. For each original local cluster and worker, use the document sample to maximize the cross-moment with that document's projected global centroid. A Hungarian assignment chooses a signed permutation (an orthogonal matrix) maximizing this objective. Transform each document with the permutation of its initial local cluster, then fit independent K=256 K-means again in the transformed representation. The same final labels are used for both aligned methods. The aligned-score estimate uses the full-population warped centroid and transforms the query slice with the source document's local-cluster permutation. The aligned-labels method stores the full-population mean in the original coordinates instead. Observed scores in both methods use the original kernel because exact inner products are invariant when the same orthogonal map is applied to both vectors. Each worker could transform the already received 48-dimensional query locally, without additional candidate traffic. Distinct per-cluster transforms change floating-point accumulation order, so the simulation retains the original kernel and does not claim distributed latency.

Metadata for intersection estimation includes the original global and local tags and one 48-float centroid per nonempty pair, plus an index. At rotation K=256, 1,476,835 nonempty intersections require 283.6 MB for those FP32 centroid values alone, or 402.7 MB for a dense table. The aligned-score method needs both old and new worker cluster tags, the signed permutations and new warped centroids. The labels-only method needs only the new tags and their original-coordinate centroids at retrieval time. Both use the same candidate response protocol. The new labels lower NMI and ARI in both base layouts, so the specific PCA/signed-permutation objective tested here did not improve global-local agreement. Other alignment objectives remain untested.

## Exact-score candidate oracle

[Oracle comparison](results/dim-study/oracle.md) · [Raw results](results/dim-study/oracle-all.jsonl) · [Verified IVF reference](results/dim-study/ivf-reference.jsonl)

```bash
RAYON_NUM_THREADS=10 RUSTFLAGS='-C target-cpu=native' cargo run --locked --release -- dim-study ivf-reference > results/dim-study/ivf-reference.jsonl
RAYON_NUM_THREADS=10 RUSTFLAGS='-C target-cpu=native' cargo run --locked --release -- dim-study oracle --queries all > results/dim-study/oracle-all.jsonl
python3 scripts/dim-oracle.py > results/dim-study/oracle.md
```

The oracle retains exactly the candidate union at each local return limit, then uses a second offline pass to recover the original full-vector dot product for those IDs and rerank. There are 3,490 queries, eight workers, 64 probes, and contiguous and rotation layouts. Candidate coverage, unique counts and cutoff results reproduce the earlier benchmark. All oracle overlaps equal the corresponding coverage. Labeled recall is measured independently. The experiment establishes the quality available from exact ranking within the existing candidate union, not an implementable zero-communication reranker. The direct IVF reference is recovered from the exhaustive top-100 plus a routed scan for the one query with fewer than ten qualifying IDs. Its ordered ID digest exactly matches the earlier full IVF scan.

## Conditional residual prediction with missing-score censoring

[Comparison tables](results/dim-study/predict.md) · [Raw results](results/dim-study/predict-256.jsonl)

```bash
RAYON_NUM_THREADS=10 RAYON_STACK_SIZE=8388608 RUSTFLAGS='-C target-cpu=native' cargo run --locked --release -- dim-study predict 256 > results/dim-study/predict-256.jsonl
python3 scripts/dim-predict.py > results/dim-study/predict.md
```

Use the existing independent K=256 local centers and candidate unions. Let the original local-centroid score be the starting estimate. On the existing 131,072-document sample, subtract each worker's local centroid vector from each document's transformed vector, and estimate the mean residual and full 384-by-384 residual covariance. This takes approximately 0.59 MB of FP32 metadata. For a particular query, the covariance of its eight residual partial scores is obtained by projecting each covariance block along the corresponding two query slices. No evaluation query or relevance judgment is used for fitting.

The midpoint uses the arithmetic mean of the capped centroid score and cutoff. Observed fraction interpolates between those same values using the fraction of workers that returned the document. Residual transfer adds the observed average standardized residual to each missing local estimate. Conditional linear uses the Gaussian linear conditional mean from the projected covariance and exact observed scores, with a small numerical diagonal regularizer. Conditional censored uses the corresponding marginal normal expectation truncated above at the worker cutoff. The common censored model instead uses a shared standardized residual shift for the document. It infers this shift from the known scores and the inequalities that the unseen scores fall below their cutoffs, using six Newton updates of the censored Gaussian log likelihood. Missing values are conditional truncated means. It estimates a query-specific latent value from the received scores and needs no training queries or additional messages. These are statistical estimates, not certified bounds. All estimates cap missing scores at the cutoff. The candidate prefix is unchanged and the report verifies previous coverage, cutoff and local centroid results. The covariance table and local tags/centroids reside at the coordinator. Distributed query latency was not measured.

## Spherical local K-means

[Comparison tables](results/dim-study/spherical.md) · [Raw results](results/dim-study/spherical-256.jsonl)

```bash
RAYON_NUM_THREADS=10 RUSTFLAGS='-C target-cpu=native' cargo run --locked --release -- dim-study spherical 256 > results/dim-study/spherical-256.jsonl
python3 scripts/dim-spherical.py > results/dim-study/spherical.md
```

Unit-normalized full vectors have equivalent squared Euclidean distance and cosine rankings, but their dimension slices generally have different norms. Spherical local K-means normalizes each worker's sample vectors, keeps unit cluster centers, and assigns documents by maximum inner product with these unit centers (equivalent to maximum local cosine for a nonzero document slice). Retain true partial dot products on the original slices for retrieval, since independent local normalization would change the score sum. Estimate a missing score either with the mean original vector in its spherical cluster or with the mean unit direction scaled by the document's actual slice norm. The latter requires another 282.9 MB of FP32 norms at the coordinator. The spherical midpoint uses the arithmetic average of the capped raw centroid estimate and cutoff. Models use K=256 and ten iterations on the same document sample, with full-corpus assignments. The previous cutoff and coverage reproduce exactly. All methods share the same candidate traffic. Global-local NMI/ARI and retrieval quality are similar to Euclidean clustering, suggesting the local distance metric alone does not explain the large oracle gap.

## Additive squared Euclidean retrieval

[Comparison tables](results/dim-study/euclidean.md) · [Raw results](results/dim-study/euclidean-256.jsonl)

```bash
RAYON_NUM_THREADS=10 RUSTFLAGS='-C target-cpu=native' cargo run --locked --release -- dim-study euclidean 256 > results/dim-study/euclidean-256.jsonl
python3 scripts/dim-euclidean.py > results/dim-study/euclidean.md
```

For normalized full vectors, maximizing negative half squared Euclidean distance is mathematically equivalent to maximizing dot product. In dimension splitting, use the local score s_j = q_j·d_j - (||q_j||²+||d_j||²)/2, whose sum is the full negative half squared distance. This changes local candidate selection by including a document-slice norm penalty. The experiment preserves the 64 frozen global IVF probes, eight workers, 3,490 queries, K=256 independent Euclidean local clusters and all eight local candidate limits. All scores and messages remain FP32 and one round. For absent scores, compare cutoff, centroid distance, expected distance with the full cluster's mean squared document norm, exact per-document norm with centroid dot product, triangle-inequality lower bounds on distance using cluster or document residual radius, midpoint of expected score and cutoff, and the selected-local-cluster remaining mean. Each estimated negative distance is capped at the worker cutoff. The triangle bounds add the same numerical margin used earlier. The oracle uses exact original full-vector negative squared distance only on the returned union; overlap is measured against the prior exhaustive dot-product reference. The expected-distance estimate adds inexpensive offline cluster mean squared norms, while the exact document norm estimate adds 282.9 MB of metadata. The remaining mean requires offline global/local intersections as previously described. The oracle overlap matches coverage in every result. Minor differences in labeled recall from the normal IVF reference can arise from different candidate unions (and FP32 normalization/score arithmetic). No real deployment latency or additional network traffic was measured.

## Conditional predictors under squared Euclidean selection

[Comparison tables](results/dim-study/euclidean-predict.md) · [Euclidean-cluster raw results](results/dim-study/euclidean-predict.jsonl) · [Spherical-cluster raw results](results/dim-study/euclidean-spherical-predict.jsonl)

```bash
RAYON_NUM_THREADS=10 RAYON_STACK_SIZE=8388608 RUSTFLAGS='-C target-cpu=native' cargo run --locked --release -- dim-study euclidean-predict 256 > results/dim-study/euclidean-predict.jsonl
RAYON_NUM_THREADS=10 RAYON_STACK_SIZE=8388608 RUSTFLAGS='-C target-cpu=native' cargo run --locked --release -- dim-study euclidean-spherical-predict 256 > results/dim-study/euclidean-spherical-predict.jsonl
python3 scripts/dim-euclidean-predict.py > results/dim-study/euclidean-predict.md
```

Combine the earlier document-only prediction methods with local negative half squared Euclidean scoring. Both local-cluster partitions use the same sample and K=256, and both preserve exactly the Euclidean candidate coverage and cutoff quality from the previous experiment. Raw centroids and the corresponding mean squared document norms establish the expected-distance score. Extend the earlier residual covariance with eight coordinates representing squared local norm minus the relevant cluster population mean. The 392-dimensional covariance then projects into query-specific eight-score covariance using the coefficient -1/2 for the norm coordinates. This is the correct linear residual form for Euclidean scores. The norm-aware alternative uses exact per-document squared norms and projects only the vector residual part. Use the previous conditional linear, marginal truncated normal and shared censored residual-shift estimators. The common midpoint averages the inferred shared censored score with the cutoff. All missing estimates are capped at the cutoff. The norm-aware method requires 282.9 MB of additional per-document FP32 metadata; the augmented covariance is approximately 0.61 MB. Other variants need no per-document norms at the coordinator beyond the labels, centroid table and cluster moments. All use the same one-round candidate response, with no query training. The report checks all 288 rows and the prior Euclidean expected-distance and midpoint results. These comparisons are exploratory since multiple estimators were evaluated on the same evaluation set.

## Euclidean selection with global/local intersections and alignment

[Comparison tables](results/dim-study/euclidean-geometry.md) · [Raw results](results/dim-study/euclidean-geometry.jsonl)

```bash
RAYON_NUM_THREADS=10 RUSTFLAGS='-C target-cpu=native' cargo run --locked --release -- dim-study euclidean-geometry > results/dim-study/euclidean-geometry.jsonl
python3 scripts/dim-euclidean-geometry.py > results/dim-study/euclidean-geometry.md
```

Apply the previous cluster-specific signed-permutation alignment, raw-coordinate labels-only variant and global/local intersection mean to negative half squared Euclidean candidate scores. Each centroid estimate incorporates the full population mean of squared document slice norms for its cluster or intersection; signed permutations preserve those norms. Also test the arithmetic midpoint with the cutoff. The previous Euclidean candidate coverage, cutoff, expected local centroid and midpoint reproduce exactly across all 160 settings. This evaluates the original PCA alignment objective, which previously decreased global-local agreement, and does not establish whether another alignment objective would do better.

## Local cosine selection with true dot-product replies

[Comparison tables](results/dim-study/cosine-selection.md) · [Raw results](results/dim-study/cosine-selection.jsonl)

```bash
RAYON_NUM_THREADS=10 RUSTFLAGS='-C target-cpu=native' cargo run --locked --release -- dim-study cosine-selection > results/dim-study/cosine-selection.jsonl
python3 scripts/dim-cosine-selection.py > results/dim-study/cosine-selection.md
```

Rank each worker's original 48-dimensional slices by local cosine, `dot(q_j,d_j)/(||q_j||||d_j||)`, and send their true original partial dot products. Complete replies can still be added to recover the original full-vector score. The former last-returned-dot cutoff is only a heuristic under this different local ranking. The valid norm-aware upper bound in real arithmetic multiplies the last returned cosine by the candidate's query and document slice norms. The coordinator reconstructs that cosine from the final returned ID and its dot score using its offline norms, so the 12-byte candidate entry is unchanged. Storing all eight document slice norms adds 282.9 MB of FP32 metadata. The oracle reranks only the selected candidate union. No new real distributed latency is measured.

## Separate global spherical IVF index

The `artifacts/spherical-ivf` directory contains a separately verified global cosine-assigned index. The prior frozen Spark Euclidean index and all results are retained. The new global model uses 1024 unit centers, the same 131,072-document sample, and 12 spherical Lloyd iterations. Initialization uses the first 1024 rows of the fixed random sample, so it is not identical to the original Spark random initialization. Assignment uses maximum dot product against the unit centers. All 8,841,823 full embeddings remain normalized and are verified by the original corpus hash. Both query routing and assignments use the spherical objective. Independent worker-local models use ordinary Euclidean K-means at K=256 as requested.

The local baseline reports exact full-score IVF quality, scanned rows, busiest-worker load and modeled application traffic for single-worker direct IVF, contiguous/round-robin/LPT complete-list placement and even list striping over two, four and eight workers, plus exhaustive direct and document split. Each worker merges its selected lists and returns a single top ten. Exact ranking is invariant under these disjoint placements. The direct baseline uses the exhaustive top-100 and rescans selected lists when that prefix is insufficient. The old Euclidean 64-probe baseline reproduces the earlier ordered-ID digest exactly. Network payloads are modeled, with no new cloud latency claims. Local CPU execution suffices for these quality and payload comparisons.

```bash
RAYON_NUM_THREADS=10 RUSTFLAGS='-C target-cpu=native' cargo run --locked --release -- dim-study global-spherical build > results/dim-study/spherical-global/fit.json
RAYON_NUM_THREADS=10 RUSTFLAGS='-C target-cpu=native' cargo run --locked --release -- dim-study global-spherical baselines > results/dim-study/spherical-global/baselines.jsonl
RAYON_NUM_THREADS=10 RUSTFLAGS='-C target-cpu=native' cargo run --locked --release -- dim-study global-spherical old-baselines > results/dim-study/spherical-global/old-baselines.jsonl
RAYON_NUM_THREADS=10 RAYON_STACK_SIZE=8388608 RUSTFLAGS='-C target-cpu=native' cargo run --locked --release -- dim-study global-spherical suite > results/dim-study/spherical-global/suite.jsonl
RAYON_NUM_THREADS=10 RUSTFLAGS='-C target-cpu=native' cargo run --locked --release -- dim-study global-spherical cosine > results/dim-study/spherical-global/cosine.jsonl
RAYON_NUM_THREADS=10 RUSTFLAGS='-C target-cpu=native' cargo run --locked --release -- dim-study global-spherical probes > results/dim-study/spherical-global/probes.jsonl
python3 scripts/dim-global-spherical.py > results/dim-study/spherical-global/comparison.md
```

The suite shares a single candidate scan per layout between partial dot product and negative squared Euclidean selection, then evaluates the previous centroid, expected-distance, conditional, censoring and midpoint methods with the original exact-score oracle. The additional cosine-selection experiment returns original partial dot products, adds the norm-aware cutoff and optionally estimates missing scores using independent Euclidean local centroids. Its expected-distance estimate is converted back into a dot score using the specific document slice norm. At query time the coordinator needs the stored document slice norms for that cosine ranking bound. The probe sweep reruns the full nearest-list and fixed-row-budget cases using squared Euclidean candidate scoring and 4, 16, 64 and 128 global spherical lists. The new [comparison report](results/dim-study/spherical-global/comparison.md) includes all baseline and core estimator results.

## Evidence from returned local-cluster neighbors

[Comparison tables](results/dim-study/spherical-global/cluster-evidence.md) · [Raw results](results/dim-study/spherical-global/cluster-evidence.jsonl)

```bash
RAYON_NUM_THREADS=10 RUSTFLAGS='-C target-cpu=native' cargo run --locked --release -- dim-study global-spherical cluster-evidence > results/dim-study/spherical-global/cluster-evidence.jsonl
python3 scripts/dim-cluster-evidence.py > results/dim-study/spherical-global/cluster-evidence.md
```

Use the same spherical global IVF index, cosine-selected candidate union and Euclidean K=256 local clusters. For each worker and local cluster, the coordinator computes its prevalence among the selected global lists from offline intersection counts. Compare three evidence measures from the observed candidate prefix: number of returned members, sum of their descending rank weights, and total cosine excess above the cutoff. For each measure, interpolate between the expected-distance-derived dot score and the norm-aware cutoff using weight observed evidence / (observed evidence + total evidence times cluster prevalence). If both evidence values vanish, use the midpoint. This adds no query-time messages, and dense 32-bit intersection counts require approximately 8.4 MB. All three measures underperform the previous fixed midpoint considerably, especially at small local return limits. The current rule gives zero cutoff weight to clusters with no returned members, a potentially excessive consequence of sparse top-L lists. A separate ablation that preserves the midpoint for unrepresented clusters has not yet been evaluated.

## Compact global document and local cluster IDs

[Recalculated traffic](results/dim-study/spherical-global/uint32-network.md)

The current FP32 reply format uses a four-byte unsigned document ID and a four-byte score. Rust and Python document-sharded/IVF TCP clients request compact IDs using the high bit of the request top-K field; workers mark compact replies using the high bit of the hit count. The same coordinator/worker protocol retains 64-bit replies for larger or negative IDs and for legacy client requests. Dimension-split TCP uses the same compact flag conventions for its fixed candidate count. The loopback batch protocol uses a versioned digest to identify compact replies. Every conversion checks the unsigned range. Existing on-disk IDs, exhaustive truth arrays and ordered-ID digests retain their original representation for compatibility. Local cluster labels are now actually stored as one-byte values for K=256 and two-byte values for K=1024; existing geometry/cosine experiments already used one-byte labels for K=256. Global IVF list IDs remain independent and are unchanged.

New modeled payload calculations use eight bytes per FP32 candidate. Historical JSONL and reports record their original twelve-byte candidate protocol and are preserved. The separate compact traffic table recalculates the communication cost from those same retrieval runs. It does not claim quality measurements at a new oversampling limit or actual distributed latency.

## 15× oversampling at equal modeled communication

[Results](results/dim-study/spherical-global/15x.md) · [Raw results](results/dim-study/spherical-global/15x.jsonl)

```bash
RAYON_NUM_THREADS=10 RAYON_STACK_SIZE=8388608 RUSTFLAGS='-C target-cpu=native' cargo run --locked --release -- dim-study global-spherical 15x > results/dim-study/spherical-global/15x.jsonl
python3 scripts/dim-15x.py > results/dim-study/spherical-global/15x.md
python3 scripts/dim-uint32-network.py > results/dim-study/spherical-global/uint32-network.md
```

The joint Euclidean/cosine scan retains exactly 150 candidates across each worker's selected global lists. It shares the same raw dot products, local Euclidean K=256 assignments and full corpus, using the true squared norm correction for Euclidean selection and true cosine for cosine selection. An offline oracle pass evaluates both candidate unions. The rotation Euclidean common midpoint reaches 87.53% overlap and 53.65% labeled recall at 95.88% coverage; the cosine expected midpoint reaches 84.64% overlap and 53.72% recall at 96.01% coverage. Both have 13,600 modeled application bytes with compact IDs. The LPT distributed IVF baseline has 96.13% overlap, 54.34% recall and roughly 13,599 bytes. All 34 new measurements use 3,490 queries and 64 spherical global probes. No new distributed latency was measured.

## Healthy query-mean parity and automatic worker dropout

[Comparison](results/dim-study/spherical-global/parity.md) · [Raw results](results/dim-study/spherical-global/parity.jsonl)

```bash
RAYON_NUM_THREADS=10 RUSTFLAGS='-C target-cpu=native' cargo run --locked --release -- dim-study global-spherical parity > results/dim-study/spherical-global/parity.jsonl
python3 scripts/dim-parity.py > results/dim-study/spherical-global/parity.md
```

For each document the parity shard stores the sum of the eight 48-dimensional slices. Query mean subtraction sends q_i minus the mean query slice to each regular worker and sends the mean to the parity worker. The normal workers score negative half squared Euclidean distance and the parity worker scores its dot product. The score sum differs from the original negative half squared distance only by a query-dependent constant. Each participant selects its own top-L and returns FP32 scores with compact IDs. Test both layouts, six return limits, healthy requests and every possible single-worker dropout. A dropout ignores the lost contribution and uses the already issued query slices; it simulates an unannounced failure during the query. No failure-aware query rewrite or second round is used. The 228 rows also evaluate the full-score oracle only on the received candidate IDs. The no-parity control reproduces the previous measured Euclidean cutoff settings exactly. At matched modeled network budgets, query mean subtraction reduces healthy and dropout retrieval quality for both layouts. The parity-only missing-observation alternative and failure-aware query rewriting remain separate experiments.

## Auxiliary parity observation at 15×

[Results](results/dim-study/spherical-global/parity-predict.md) · [Raw results](results/dim-study/spherical-global/parity-predict.jsonl)

```bash
RAYON_NUM_THREADS=10 RAYON_STACK_SIZE=8388608 RUSTFLAGS='-C target-cpu=native' cargo run --locked --release -- dim-study global-spherical parity-predict > results/dim-study/spherical-global/parity-predict.jsonl
python3 scripts/dim-parity-observation.py > results/dim-study/spherical-global/parity-predict.md
```

Keep all eight regular Euclidean queries and candidate lists unchanged; the parity worker receives the average query slice and returns its top 150 dot-product scores against the sum of document slices. The coordinator's existing Euclidean residual covariance provides the variance of the parity residual and its covariance with the mean standardized primary residual. Projecting the parity residual onto this mean gives a document-only coefficient and noise estimate. The common residual-shift likelihood incorporates a returned parity score as a noisy observation or its cutoff as a censored observation. Parity-only IDs are tested separately with a prior for cases with no observed regular scores. If a regular worker dies, do not assign it a cutoff: either ignore that contribution or predict it without a censor constraint. All eight possible regular-worker losses are evaluated; if parity dies, the untouched original primary list remains available and the healthy no-parity result is the fallback. Healthy primary coverage and the previous common midpoint reproduce exactly. At 15×, parity grows modeled healthy traffic from 13,600 to 15,300 bytes and changes rotation recall from 53.65% to 53.75%. Average recall after any regular-worker loss is 53.25% for no-parity conditional ignore and 53.18% with the parity union. No additional query round is used. The parity worker stores an additional 1.70 GB of vectors; the existing document-only covariance is sufficient for this auxiliary model.

## Known-failure query rewrite at 15×

[Results](results/dim-study/spherical-global/fault-rewrite.md) · [Raw results](results/dim-study/spherical-global/fault-rewrite.jsonl)

```bash
RAYON_NUM_THREADS=10 RUSTFLAGS='-C target-cpu=native' cargo run --locked --release -- dim-study global-spherical fault-rewrite > results/dim-study/spherical-global/fault-rewrite.jsonl
python3 scripts/dim-fault-rewrite.py > results/dim-study/spherical-global/fault-rewrite.md
```

For the representative pre-query failure of worker 0, seven surviving workers receive q_i-q_f and the parity worker receives q_f. Compare dot-only cutoff and corrected Euclidean cutoff. The latter assigns the missing document slice's squared norm penalty to parity, preserving the original full score up to a query-only constant; storing all eight squared norms on parity requires approximately 282.9 MB in addition to its 1.70 GB vector sum. The algebra is verified by a unit test. Each active worker sends its own top 150 scores, keeping one-round healthy-budget traffic at 13,600 bytes. This is a known-failure scenario, not a mid-query recovery without resending queries. Rotation Euclidean rewrite yields 83.55% coverage, 27.40% overlap and 28.68% labeled recall, with 51.73% oracle recall. In contrast, ignoring worker 0 while preserving the original Euclidean queries and common midpoint gives 53.09% labeled recall. Exact algebraic recovery of full scores does not ensure accurate ranking with missing top-L contributions. Only worker 0 is tested for the rewrite; the preceding auxiliary parity experiment covers every normal worker failure.

## Deferred missing-score experiments

Requested on 2026-12-20. Keep the current Euclidean common-midpoint method as the control and evaluate these as separate ablations on the spherical global IVF index, with the fixed orthogonal rotation, eight workers, identical candidate prefixes and query-independent metadata:

1. **Raw observed-score mean:** Estimate each missing partial score directly from the arithmetic mean of the document's received scores, clipped at that worker's cutoff. No centroid metadata is required.
2. **Raw observed-score mean with missing-count penalty:** Test the first estimator with a penalty that increases with the number of missing worker scores. Choose and disclose the penalty rule before evaluating it.
3. **Current estimator with missing-count penalty:** Keep the existing centroid/censored conditional mean and cutoff midpoint, and independently test the same missing-count penalty. Do not mix the raw-mean estimator into the current method.

Compare coverage, overlap and labeled recall at the same oversampling limits and compact-ID network budget. The penalty is a ranking heuristic and should preserve the true received scores. The raw mean experiment was subsequently evaluated in the centroid-free sweep below. The two missing-count penalty experiments remain pending.

## Larger global spherical IVF index (K=8192)

[Comparison](results/dim-study/spherical-global-k8192/comparison.md) · [Index fit](results/dim-study/spherical-global-k8192/fit.json) · [Baseline rows](results/dim-study/spherical-global-k8192/baselines.jsonl)

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 IVF_ASSIGN_THREADS=8 .venv/bin/python scripts/dim-global-spherical-8192.py
RAYON_NUM_THREADS=10 RUSTFLAGS='-C target-cpu=native' cargo build --offline --release
out=results/dim-study/spherical-global-k8192
mkdir -p "$out"
cp artifacts/spherical-ivf-k8192/freeze.json "$out/fit.json"
RAYON_NUM_THREADS=10 target/release/distrag dim-study global-spherical baselines 8192 > "$out/baselines.jsonl"
for p in 32 128 512 1024; do
    RAYON_NUM_THREADS=10 RAYON_STACK_SIZE=8388608 target/release/distrag dim-study global-spherical best 8192 "$p" > "$out/best-p$p.jsonl"
done
python3 scripts/dim-global-spherical-k8192-report.py > "$out/comparison.md"
```

The global spherical index uses a deterministic 524,288-document training sample (64 documents per centroid), 12 spherical Lloyd iterations and exact parallel inner-product assignment. This is a separate index artifact. The original corpus and exhaustive reference are verified by hash, and the original K=1024 results remain available. Multiply the old probe counts by eight to preserve the nominal scanned fraction. The existing local Euclidean K=256 training sample and fixed document-only rotation are reused. Evaluate Euclidean cutoff, Euclidean conditional common midpoint and local cosine selection with expected midpoint, including intermediate estimators and oracle candidates from the same scans. Candidate limits are 10, 25, 50, 100, 122, 150, 200, 500, 1000 for both contiguous and rotation layouts. All 3,490 queries are used. Model traffic using four-byte document IDs, FP32 scores and four-byte routing IDs. Distributed transport time is unmeasured in this local full-corpus experiment.

## Local Euclidean cluster count sweep (K=1/4/8/16/64)

[Comparison](results/dim-study/spherical-global-local-k/comparison.md)

```bash
RAYON_NUM_THREADS=10 RUSTFLAGS='-C target-cpu=native' cargo build --offline --release
out=results/dim-study/spherical-global-local-k
mkdir -p "$out"
for k in 1 4 8 16 64; do
    RAYON_NUM_THREADS=10 RAYON_STACK_SIZE=8388608 target/release/distrag dim-study global-spherical local-k "$k" > "$out/k$k.jsonl"
done
python3 scripts/dim-local-k-sweep.py > "$out/comparison.md"
```

Restore the global spherical K=1024 index with nprobe=64. Test local Euclidean K=1, 4, 8, 16 and 64 against the previous K=256 results for the contiguous and fixed rotation layouts, eight workers, all 3,490 queries, and L=10/50/100/150. Use the same document-only sample and local Lloyd iterations. Candidate selection and FP32 messages are independent of local cluster counts. Compare the cutoff control, conditional common midpoint and cosine expected midpoint; the report also includes theoretical packed tag sizes for local IDs with zero, two, three, four or six bits. Tags remain uint8 in the implementation.

## Centroid-free Euclidean score estimation (local K=0)

[Comparison](results/dim-study/spherical-global-local-k/no-centroid.md)

```bash
RAYON_NUM_THREADS=10 RUSTFLAGS='-C target-cpu=native' cargo build --offline --release
RAYON_NUM_THREADS=10 RAYON_STACK_SIZE=8388608 target/release/distrag dim-study global-spherical local-k 0 > results/dim-study/spherical-global-local-k/k0.jsonl
python3 scripts/dim-no-centroid.py > results/dim-study/spherical-global-local-k/no-centroid.md
```

Remove the local centroid baseline, tags and per-document norms from Euclidean coordinator predictions. Use the same candidate selection and the same global spherical K=1024, nprobe=64, query set, layouts and four oversampling limits. Compare clipped raw observed score mean and its cutoff midpoint, the existing censored common midpoint with either zero or cutoff anchors and unclustered sample-derived score variance, and a reply-only estimator using the cutoff anchor with the variance of the returned scores. The latter uses only worker messages for ranking. The raw mean methods are evaluated without missing-count penalties. Existing local K=1 and K=4 outputs serve as controls. The cosine control still uses document norms for its upper bound; all centroid-free Euclidean estimators avoid that metadata.

## Within-document partial-score variance

[Comparison](results/dim-study/spherical-global-local-k/horizontal.md)

```bash
RAYON_NUM_THREADS=10 RUSTFLAGS='-C target-cpu=native' cargo build --offline --release
RAYON_NUM_THREADS=10 RAYON_STACK_SIZE=8388608 target/release/distrag dim-study global-spherical local-k 0 > results/dim-study/spherical-global-local-k/horizontal.jsonl
python3 scripts/dim-horizontal-variance.py > results/dim-study/spherical-global-local-k/horizontal.md
```

Use candidate-specific variance across returned partial scores in the centroid-free cutoff-centered common midpoint estimator. Compare raw within-document variance, cutoff-relative excess variance, and a hybrid that scales the existing worker-specific standard deviations by within-document normalized variance. Use the unbiased sample variance and fall back to the corresponding worker-level reply or corpus scale when fewer than two scores are available, or the variance is numerically zero. The first two estimates use only existing response payloads. Keep the original `k0.jsonl` results, verify all original methods reproduce exactly, and compare at the same four oversampling levels in both layouts.

## Query-dependent variance of local clusters

[Comparison](results/dim-study/spherical-global-local-k/cluster-variance.md)

```bash
RAYON_NUM_THREADS=10 RUSTFLAGS='-C target-cpu=native' cargo build --offline --release
out=results/dim-study/spherical-global-local-k
for k in 16 64 1024; do
    RAYON_NUM_THREADS=10 RAYON_STACK_SIZE=8388608 target/release/distrag dim-study global-spherical local-variance "$k" > "$out/variance-k$k.jsonl"
done
python3 scripts/dim-local-variance.py > "$out/cluster-variance.md"
```

Fit the 49-dimensional covariance of the local document slice and its squared norm independently for each Euclidean local cluster, using the same frozen documents. Apply the query-dependent linear score coefficients to this covariance to estimate each missing worker's cluster-specific variance. Hold the score anchor at the cutoff and the censored common midpoint unchanged. Test the local scale directly and a fixed 50/50 variance blend with the global scale. Verify the global control reproduces the previous centroid-free experiment; no centroid mean or per-document norm is used for the new score estimate. Both layouts and the four prior oversampling levels are evaluated at global K=1024 and nprobe=64. Local K=1024 uses uint16 tags and bounded sample assignment blocks.

## Lossless ranked replies at a fixed byte budget

[Comparison and paired changes](results/dim-study/spherical-global/packed-replies.md) · [Raw metrics](results/dim-study/spherical-global/packed-replies.jsonl)

```bash
set -e
RUSTFLAGS='-C target-cpu=native' cargo build --offline --release
export RAYON_NUM_THREADS=10
out=results/dim-study/spherical-global
target/release/distrag dim-study global-spherical reply-scan > artifacts/replies-rotation.bin.part
mv artifacts/replies-rotation.bin.part artifacts/replies-rotation.bin
target/release/distrag dim-study global-spherical reply-study < artifacts/replies-rotation.bin > "$out/packed-replies.jsonl.part"
mv "$out/packed-replies.jsonl.part" "$out/packed-replies.jsonl"
python3 scripts/dim-packed-replies.py > "$out/packed-replies.md"
```

The first command scans the frozen corpus once for the eight rotated Euclidean workers and retains up to 512 hits per worker. The second replays sorted prefixes, encodes and decodes the lists and replies, and checks every returned ID and score bit before scoring. The on-disk replay uses little-endian uint32 IDs and FP32 scores in query, worker and rank order. Regenerate the replay when the index, queries, or transform change.

The simulation uses the existing header lengths, one exchange and 64 global probes. Workers share a canonical within-list order by original ID. The coordinator can resolve list-relative positions through the index’s list-ordered ID array. The experiment also measures absolute 24-bit IDs. The 512-hit scan supports multiple budgets offline. Each worker sends only the ranked prefix that fits its own budget, so the coordinator uses a separate cutoff per worker. The report validates the four original prefixes against the earlier centroid-free experiment and shows paired effects of encoding and ranking. The experiment measures serialized payloads locally. Live TCP latency remains unmeasured.

## Lossless coding for all worker placements

[Comparison](results/dim-study/spherical-global/fair-replies.md) · [Raw metrics](results/dim-study/spherical-global/fair-replies.jsonl)

Reuse the rotation replay from the preceding experiment with the same frozen queries and index.

```bash
set -e
RUSTFLAGS='-C target-cpu=native' cargo build --offline --release
export RAYON_NUM_THREADS=10
out=results/dim-study/spherical-global
target/release/distrag dim-study global-spherical baseline-scan > artifacts/replies-baselines.bin.part
mv artifacts/replies-baselines.bin.part artifacts/replies-baselines.bin
target/release/distrag dim-study global-spherical fair-replies < artifacts/replies-rotation.bin > "$out/fair-replies.jsonl.part"
mv "$out/fair-replies.jsonl.part" "$out/fair-replies.jsonl"
python3 scripts/dim-fair-replies.py > "$out/fair-replies.md"
```

The baseline scan shares full-vector scoring across contiguous document shards, whole-list LPT and striped IVF. It uses blocked FP32 matrix multiplication for screening and recomputes competitive hits with the index dot product. The offline file stores a one-byte length followed by little-endian uint32 and FP32 pairs per query, placement and worker. The replay applies the same lossless codec to each placement and checks the decoded hits. The report checks full-vector retrieval against the frozen baselines and dimension results against the earlier fixed-prefix runs. It compares mean end-to-end payload budgets and a separate LPT response-only budget. For the new dimension budgets the JSONL paired control is the original 150-hit common midpoint.

## Document groups and dimension blocks with fixed-width replies

[Geometry and budget results](results/dim-study/spherical-global/geometry-score.md) · [Metrics](results/dim-study/spherical-global/geometry-score.jsonl)

Reuse the rotation and full-vector baseline replays from the two preceding sections. All three scans must use the same frozen index, rotation and query order. The grid scan evaluates two alternative placements in one pass. The replay contains the top 150 candidates in query, placement, worker and rank order. Each pair uses a little-endian uint32 ID and FP32 score. All reported traffic uses uncompressed messages.

```bash
set -e
RUSTFLAGS='-C target-cpu=native' cargo build --offline --release
export RAYON_NUM_THREADS=10
out=results/dim-study/spherical-global
target/release/distrag dim-study global-spherical grid-scan > artifacts/replies-grid.bin.part
mv artifacts/replies-grid.bin.part artifacts/replies-grid.bin
target/release/distrag dim-study global-spherical geometry-score > "$out/geometry-score.jsonl.part"
mv "$out/geometry-score.jsonl.part" "$out/geometry-score.jsonl"
python3 scripts/dim-grid-geometry.py > "$out/geometry-score.md"
```

A group holds the documents whose row IDs have its remainder modulo the group count. Each worker in a group sums the scores of its adjacent 48-coordinate blocks locally before selecting the best L across the 64 probed lists. The coordinator uses the score of the tenth complete document to prune incomplete candidates under the worker cutoffs. Certification also checks the cutoff sums for entirely unseen documents in every group. It applies within the probed lists. The offline IVF comparison checks set equality independently of ordering. Failure behavior and TCP timings remain unmeasured.

## Eight-part centroid projection and query-local calibration

[Retrieval and error audit](results/dim-study/spherical-global/projection-study.md) · [Metrics](results/dim-study/spherical-global/projection-study.jsonl)

Reuse the rotation replay. Rebuild the offline audit whenever the queries, transform, index or document corpus change.

```bash
set -e
RUSTFLAGS='-C target-cpu=native' cargo build --offline --release
export RAYON_NUM_THREADS=10
out=results/dim-study/spherical-global
target/release/distrag dim-study global-spherical projection-scan > artifacts/score-projection.bin.part
mv artifacts/score-projection.bin.part artifacts/score-projection.bin
target/release/distrag dim-study global-spherical projection-study > "$out/projection-study.jsonl.part"
mv "$out/projection-study.jsonl.part" "$out/projection-study.jsonl"
python3 scripts/dim-projection-study.py > "$out/projection-study.md"
```

The audit scan verifies the full corpus digest. It materializes the two FP32 projection features and eight true partial scores for the evaluated candidate union only. The latter are used exclusively for validation. The report charges full-corpus metadata for all geometric methods. Each correction estimates its own worker-level error within the current query from ranks 101–150, retaining the original distance estimator as a control. All rankings use the original eight-worker replies without packing.
