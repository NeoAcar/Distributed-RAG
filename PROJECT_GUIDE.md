# Distributed vector search for RAG

**YZV411E · Big Data Analytics · Team guide · 17 December 2026**
Submission deadline **22 December 2026**.
[Measured results](REPORT.html) · [Print report](REPORT.pdf) · [Run the project](README.md) · [Presentation](SLIDES.html)


> **Can more workers find better passages in the same amount of time?** Adding workers might let us search more clusters before a latency deadline. It also adds network traffic and waiting time. We will measure where the extra workers help and where one machine wins.

## 1. The project in one minute

Imagine an employee asks, “How do I reset my password?” A retrieval-augmented generation (RAG) system finds passages, supplies them to a language model and shows the source IDs alongside its answer. Our project focuses on finding those passages. The final demo connects that search to an answer.

Our benchmark is [BEIR MS MARCO](https://huggingface.co/datasets/BeIR/msmarco), an English passage collection. The employee question is an illustration. The experiments use the benchmark queries and [relevance judgments](https://huggingface.co/datasets/BeIR/msmarco-qrels).

| Scale | What it means |
|---|---|
| 8,841,823 passages | Corpus size reported in the project audit. Each passage keeps its original ID. |
| 384 dimensions | The pilot selected [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2). Each float32 vector needs 1,536 bytes. |
| 13.58 GB | Estimated vector storage alone, about 12.65 GiB. Budget separately for IDs, text, working memory and the index. |
| 1, 2, 4 or 8 workers | Add one coordinator. Eight workers plus the coordinator use 24 vCPUs. |

**What changed since the proposal?** The proposal centers on distributed index construction. We keep that experiment and add distributed exact and IVF search. The course goal is a reproducible comparison. New algorithms can wait until the baseline works.

## 2. Implementation roadmap

**Build the simplest search first. Keep each working version as a benchmark.** The two middle paths reuse the same exact scorer. One adds networking, the other adds clustering. Stage 4 combines them.

```text
               0   Audit → encode once
                            │
                            ▼
               1   Local exact search
                  ┌─────────┴─────────┐
                  ▼                   ▼
          2   Distributed       3   Local
              exact search          IVF-Flat
                  └─────────┬─────────┘
                            ▼
               4   Distributed IVF-Flat
                            │
                            ▼
               5   Benchmarks → RAG demo
```

| Stage | What we build | How we know it works |
|---|---|---|
| 0 · Shared data | Audit the passages. Save normalized MiniLM embeddings with IDs, queries, relevance labels and fixed subset IDs. | Every retained ID maps to one finite, unit-length vector. Every benchmark reads the same inputs. |
| 1 · Local exact | Score all rows with NumPy. Compare against FAISS CPU `IndexFlatIP` and save exact top-10 IDs and scores. | A small hand-checked dataset, NumPy and FAISS agree within float tolerance, accounting for ties. |
| 2 · Distributed exact | Split rows across persistent workers. Broadcast a query, return local top ten and merge. | Match stage 1, even when all ten winners live on one worker. Mark missing replies as incomplete. |
| 3 · Local IVF | Train centroids, build contiguous lists and sweep `nprobe`. Run FAISS `IndexIVFFlat` as an independent reference. | Every ID appears once. Scanning all lists reproduces stage 1. A separately trained FAISS index may select different candidates. |
| 4 · Distributed IVF | Use Spark to train, assign, shuffle and write whole lists. Route queries by owner and reuse the stage 2 merge. | Load the same Spark-built index locally. Verify equal results for the same probed lists before comparing latency. |
| 5 · Evaluation and demo | Run controlled comparisons. Connect retrieved text to a small RAG demo with source IDs. | Save raw runs, settings, quality and latency plots, the demo, report and presentation. Mark any skipped runs. |

### Start on the laptop

- **Audit** means counting missing or duplicate IDs, empty or repeated text, passage lengths and total rows. Retain repeated text under distinct valid IDs because the labels refer to IDs.
- **GPU** · Use the laptop's RTX 3050 Ti. Check available memory, start with a small batch and try 32, 64, 128 and 256 only while they fit. Record peak memory, passages/s and truncation settings. Compare a sample of FP16 outputs against FP32 before choosing precision. Reuse any existing embeddings after verifying their IDs, model and settings.
- **Local testing** · Use a tiny deterministic dataset first, then a representative subset. Run separate coordinator and worker processes on localhost. Configure a list of worker addresses so changing P requires no code edits. A local multi-process run tests correctness, not multi-node speedup.
- **Existing code** · The earlier pilot code was unavailable. We built a new implementation. The report names an RTX 4070. Its encoding speed is not a forecast for the RTX 3050 Ti.

## 3. Google Cloud and the scaling plan

**P counts workers only.** Add one coordinator VM for networked runs. Use up to eight workers. The cluster fits the eight-address quota by releasing one external IP after setup. Internal addresses handle queries and Spark traffic. Run the benchmark client on the coordinator to keep the laptop's internet latency out of the measurement.

- **Coordinator** · One `e2-standard-8` with 8 vCPUs and 32 GiB. Run the Spark master and driver during construction, then query routing, merging and timing during serving.
- **Workers** · Identical `e2-highmem-2` VMs with 2 vCPUs and 16 GiB each. Keep all VMs in the same zone and VPC. Use internal addresses for [worker traffic](https://cloud.google.com/vpc/network-pricing). Measure memory headroom on one worker before scaling up.

| Workers + coordinator | VMs | Total vCPUs | Total RAM | Compute / hour | Compute / 10 h |
|---|---|---|---|---|---|
| 1 + 1 | 2 | 10 | 48 GiB | $0.36 | $3.58 |
| 2 + 1 | 3 | 12 | 64 GiB | $0.45 | $4.49 |
| 4 + 1 | 5 | 16 | 96 GiB | $0.63 | $6.30 |
| 8 + 1 | 9 | 24 | 160 GiB | $0.99 | $9.91 |

**Cost assumptions** · [Google Compute Engine on-demand prices](https://cloud.google.com/products/compute/pricing/general-purpose) for Linux in Iowa (`us-central1`), checked 17 December 2026. Multiply hours by `0.26804568 + 0.09039966 × running workers` in USD, then round. Disk, external IP, other network charges, taxes and credits are excluded. Idle running VMs still count. Each estimate assumes only the selected machines are running. Idle nodes still incur charges during a sweep.

### Cloud checklist

1. Check [regional and global quotas](https://docs.cloud.google.com/compute/resource-usage), disk capacity and the console price before provisioning. Choose the largest feasible worker count. A trial account cannot [request quota increases](https://docs.cloud.google.com/free/docs/free-cloud-features).
2. Start with a coordinator and one worker. Verify private connectivity and load the artifacts. Add a second worker for a small end-to-end test before renting the rest.
3. For each P, assign every row or list to an active owner, reload the manifest and verify full coverage. Simply switching off owners would drop data. Keep a separate single-machine run with no network hop.
4. Save the results before teardown. [Stop compute and remove unneeded resources](https://docs.cloud.google.com/compute/docs/instances/suspend-stop-reset-instances-overview). Persistent disks can continue to incur charges while VMs are stopped.

## 4. How the search works

### From a sentence to a score

An encoder converts a passage or query into a vector. Normalize every passage vector and query to unit length. Cosine similarity then equals the dot product. A larger score means the vectors point in more similar directions.

**Exact search** computes `scores = X @ q` for the passage matrix X and query q. Optimized matrix operations avoid a Python loop over millions of rows. They still examine every vector. A cold full scan of the target corpus reads roughly 13.58 GB of vector data. Batching queries can reuse those reads, so measure single-query latency and batch throughput separately.

**Distributed exact search** splits the rows across workers. Send each worker the same query, keep its best ten ID–score pairs and merge the replies. If a passage ranks eleventh on its own worker, ten passages already outrank it globally. Sorting ties by ascending ID everywhere makes this argument work even for equal scores.

For two workers, the raw traffic is about **3,312 bytes** per query. That includes two copies of a 384-float query and twenty pairs of an int64 ID and float32 score. Protocol overhead, list IDs and passage text are extra.

### From all passages to selected lists

[KMeans](https://spark.apache.org/docs/latest/ml-clustering.html) learns representative vectors called centroids. During training, alternate between assigning each sample vector to the closest centroid and moving each centroid to the mean of its assigned vectors. After training, freeze the centroids and assign the full corpus once. An **inverted file index (IVF)** reverses that mapping so a centroid ID leads directly to the list of its passages. **IVF-Flat** keeps full-precision vectors in those lists.

| Term | Meaning | Starting value |
|---|---|---|
| `nlist` | Number of clusters learned during construction | 4,096 |
| `nprobe` | Number of nearest clusters searched for one query | Sweep from 1 to all lists |
| `k` | Number of passages returned to the user | 10 |

Choose clusters by squared Euclidean distance to the trained centroids. Score the selected passage vectors by dot product. For unit vectors, squared distance equals `2 − 2 × dot product`. A KMeans centroid can have a different length, so keep its original training metric for routing. See [FAISS distance conventions](https://github.com/facebookresearch/faiss/wiki/MetricType-and-distances).

**Why store lists together?** Suppose the assigned list IDs arrive as `[42, 17, 42, 91, 17, 42]`. After sorting by list they become `[17, 17, 42, 42, 42, 91]`. In this shard the directory entry for list 42 is the half-open row range `[2, 5)`. One slice now reads its three vectors and IDs. No scan of all assignments is needed.

**Where can IVF miss?** Imagine a query just inside the boundary of cluster A. The closest passage could sit just across that boundary in B. Scanning A perfectly still misses it. Increasing `nprobe` widens the candidate pool. Scanning every list should reproduce exact search.

## 5. Architecture B and the index build

The diagram uses two workers for clarity. Each IVF list has one serving owner. The coordinator keeps the centroids, about 6 MiB at 4,096 × 384 float32 values, and a directory that maps each list to a worker. Each worker serves whole lists from local memory or disk.

```text
             VM 1   Coordinator
       Spark driver and standalone master
        Centroids · ownership · top-k
               /                \
      VM 2   Worker 1        VM 3   Worker 2
      Spark executor         Spark executor
      Search service         Search service
      Local IVF lists        Local IVF lists
```

### Offline build

1. **Audit and embed.** Check IDs and missing text. Preserve distinct IDs even when text repeats, because relevance labels use those IDs. Encode in bounded GPU batches and save normalized vectors with IDs in Parquet. Existing passages need no further splitting.
2. **Train on a sample.** Fix the sample, random seed and training settings. Use [Spark MLlib KMeans](https://spark.apache.org/docs/latest/ml-clustering.html) as the starting point. Compare the reported Arrow and BLAS path if the existing implementation supports it.
3. **Assign every vector.** Share the centroids with executors. Compute nearest centroids in batches. A full float32 distance table would need about 145 GB. A 4,096-row batch against 4,096 centroids needs 64 MiB for that table.
4. **Choose owners.** Count vectors in each list, sort lists largest first and give each to the worker with the fewest assigned vectors so far. This balances stored rows approximately. One popular list can still dominate a query.
5. **Shuffle and write.** Group by owner and sort by list ID within each output shard. Store vectors and IDs together with offsets for direct access to each list. A uniform initial split would move roughly half the vector bytes across two workers. Measure actual shuffle traffic separately.
6. **Publish and load.** Write a manifest containing the index version, encoder, dimension, metric, centroids, list owners, counts, file locations and offsets. Load the designated shards on each serving worker and verify the version before accepting queries.

**A Spark partition is a logical unit of work.** The [Spark scheduler](https://spark.apache.org/docs/latest/cluster-overview.html) runs tasks on executors. Repartitioning alone does not bind a list to a specific VM. The manifest and loading step establish physical ownership.

### Online serving

Keep a search process running on each worker. The coordinator embeds a query once, selects lists globally, groups them by owner and sends one request to each participating worker in parallel. Workers scan local vectors and return their best k pairs. The coordinator merges, fetches the winning passages by ID and supplies them to the RAG demo. Keep Spark jobs out of the per-query path.

If a required worker fails, report the query as failed or incomplete. A partial answer cannot count as a successful search over the selected lists.

## 6. Follow one query

Suppose `nprobe = 6`. These invented numbers illustrate routing. The IDs are in order of increasing squared distance to the query.

| Rank | List | Distance² | Owner | Vectors |
|---|---|---|---|---|
| 1 | 42 | 0.12 | W1 | 2,100 |
| 2 | 981 | 0.15 | W2 | 1,850 |
| 3 | 17 | 0.18 | W1 | 2,400 |
| 4 | 320 | 0.21 | W2 | 1,900 |
| 5 | 821 | 0.24 | W2 | 2,200 |
| 6 | 712 | 0.26 | W1 | 1,550 |

**Worker 1** scans lists 42, 17 and 712 for 6,050 vectors. **Worker 2** scans lists 981, 320 and 821 for 5,950. The coordinator receives at most twenty pairs and returns ten. Only 12,000 passage vectors enter scoring, plus 4,096 centroids for routing.

Try stopping at rank three. The two workers now scan 4,500 and 1,850 vectors. The coordinator waits for the slower reply. **Balanced storage does not guarantee balanced queries.**

### How the search cost grows

With equal list sizes, the estimated candidate count is `N × nprobe / nlist`. The actual count is the sum of the selected list sizes. Neither number predicts recall by itself.

| Lists probed out of 4,096 | Expected vectors, rounded | Corpus scanned |
|---|---|---|
| 1 | 2,159 | 0.024% |
| 16 | 34,538 | 0.39% |
| 64 | 138,153 | 1.56% |
| 128 | 276,307 | 3.13% |
| 512 | 1,105,228 | 12.50% |
| 4,096 | 8,841,823 | 100% |

At small probe counts, local search may finish before a remote worker could reply. With more probes, two workers may exploit independent memory bandwidth. At large probe counts, both workers will often participate even with whole-list ownership. We need measured latency to locate the crossover, if one exists.

## 7. What we know so far

**Evidence from the supplied progress report.** The figures below come from Tables I and II and Section II-E of `progress_report_revised.pdf`. They describe one machine. The team still needs to reproduce them from the implementation.

- The audit found 162 repeated passages and no missing IDs, empty texts or duplicate IDs. The pilot kept repeated passages under their own IDs.
- On 999,574 vectors with 1,024 centroids, 20 training iterations reportedly took 314 s with MLlib, 25.8 s with Spark Arrow and 20.9 s with NumPy. Inspect the code and verify timing boundaries before explaining the differences.
- Going from one to two worker processes on the same machine gave 1.20× assignment speedup. Both processes shared a CPU and memory bus. Separate-machine scaling remains open.

| Pilot index | Lists / probes | Recall@10 | Overlap@10 | Median ms | QPS |
|---|---|---|---|---|---|
| FAISS Flat | All rows | 0.829 | 1.000 | 36.60 | 874 |
| FAISS IVF-Flat | 1,024 / 64 | 0.793 | 0.938 | 2.29 | 559 |
| Spark-built IVF | 1,024 / 64 | 0.792 | 0.938 | 2.17 | 560 |
| FAISS IVF-Flat | 4,096 / 128 | 0.794 | 0.937 | 1.33 | 1,100 |
| Spark-built IVF | 4,096 / 128 | 0.794 | 0.939 | 1.33 | 1,103 |

**Read the columns carefully.** Median latency used one thread and throughput used eight. The Spark-built lists were loaded into the FAISS scanner. These figures compare index construction choices. They cannot establish networked serving performance.

The pilot added all 7,433 dev-relevant passages to a hash-based sample because only 3.4% of dev queries had a relevant passage in the first million rows. Fewer distractors can inflate subset recall. The pilot explored all 6,980 dev queries, so any later split of these queries must disclose that prior use.

## 8. How we will test the idea

Use a two-by-two comparison to separate the benefit of skipping vectors from the benefit of parallel execution.

| Search | One machine | P workers |
|---|---|---|
| Exact | Scan all rows locally | Scan all row shards and merge |
| IVF-Flat | Scan selected lists locally | Route the same selected lists to their owners and merge |

Use the same scoring implementation for the paired comparisons. Run [FAISS Flat and IVF-Flat](https://github.com/facebookresearch/faiss/wiki/Faiss-indexes) as independent references. HNSW is a graph-based alternative in the proposal and pilot. We have deferred further HNSW work to keep the core comparison manageable.

### Which runs come first?

| Setting | Target values |
|---|---|
| Active workers P | 1, 2, 4, 8, plus a direct local baseline |
| Corpus fraction | 10%, 25%, 50%, 100% using reproducible subsets |
| IVF lists | 1,024 and 4,096 |
| Probes | 4, 8, 16, 32, 64, 128, 256, plus 1 and all lists for correctness checks |
| Returned passages | Top 10 for every method |

1. **Prove correctness first.** Test all four search paths locally. Repeat on two separate workers before running the full sweep.
2. **Prioritize strong scaling.** Hold corpus size fixed, start with 4,096 lists and 64 probes on a feasible subset, then increase P. Time builds independently. For serving, reuse the same centroids and list contents across P. Measure direct local execution on a worker-class VM and the one-worker network path separately.
3. **Find the crossover.** Sweep probes on the same index. Compare quality at equal p95 latency and latency at equal quality. Repeat at other corpus sizes and list counts as resources allow. A probe change requires no rebuild.
4. **Check weak scaling if feasible.** Keep rows per worker fixed, for example 1M, 2M, 4M and 8M rows at 1, 2, 4 and 8 workers respectively. Keep this series separate from the corpus-fraction sweep. Report actual scan counts since list sizes may be uneven.

The fastest build and the fastest search may use different numbers of workers. Report both, alongside total resources and cost per run.

### Questions and measurements

1. **Does building scale?** Compare single-machine batched Python, one Spark worker and P Spark workers on separate machines. Record startup, training, assignment, shuffle, writing, total time, passages/s, peak memory and disk. Report speedup as one-worker time divided by P-worker time.
2. **Where does parallel search pay off?** Sweep `nprobe` at fixed `nlist`. Report median, p95 and p99 latency, queries per second (QPS), workers contacted, per-worker candidate counts and network bytes. Compare latency at matched quality.
3. **Can we buy better results with parallelism?** Pick a budget such as 20 ms p95 before testing. On validation queries select the best-quality configuration that meets the budget for each architecture. Freeze it, then report quality and actual p95 on the evaluation queries, including any budget violations. Report when no configuration qualifies.
4. **What did the user gain?** Measure retrieval separately from encoding, text lookup and answer generation. Show one end-to-end RAG example with the returned passage IDs and text.

### Two different measures of quality

- **Overlap@10** is the fraction of the exact embedding search's top ten IDs recovered. If eight match, overlap is 0.8.
- **Recall@10** is the fraction of a query's labeled relevant passages found in the first ten. If two of three are found, recall is 0.667. Average over queries with relevant judgments, using the same eligible set for each method.

Exact similarity search has perfect overlap with itself. It can still miss human-relevant passages. More probes can improve agreement with exact search without improving relevance.

### Checks before believing the plots

- Verify every valid ID occurs once, every list has one owner, and counts, offsets and index versions agree.
- Compare distributed exact with local exact. Compare distributed IVF with local IVF on identical selected lists. Probe all lists to check against exact search. Document float tolerance and use the same tie rule.
- Include equal-score ties, empty lists, uneven list sizes, a query hitting one worker and all ten winners on one worker. Test a missing worker.
- Fix vectors, query split, metric, seeds, corpus IDs, batch size, concurrency and thread settings per comparison. Record VM specifications and total resources. Repeat runs and report variation. Separate cold starts from warm service.
- Keep raw measurements and configuration files. Plot quality against latency, build time against dataset size and per-query imbalance against tail latency. Report slowdowns as well as wins.

## 9. Tools and industry context

| Component | Role in the project |
|---|---|
| Python, NumPy and BLAS | Reference scoring, batched matrix operations and local validation |
| PySpark, MLlib and [Spark Standalone](https://spark.apache.org/docs/latest/spark-standalone.html) | Parallel build, task scheduling and data redistribution |
| Parquet and Arrow | Columnar storage and batched data exchange during construction |
| FAISS CPU | Exact ground truth and established IVF baseline |
| [Google Compute Engine](https://docs.cloud.google.com/compute/docs/create-linux-vm-instance) | One coordinator and a configurable pool of up to eight workers |
| Persistent search services | Local vector scans and coordinator requests. Transport choice remains open. |

### What the Databricks example teaches us

[Databricks' Storage Optimized design](https://www.databricks.com/blog/decoupled-design-billion-scale-vector-search) builds indexes on temporary Spark clusters, groups lists in object storage and uses a separate Rust service for queries. This gives us a useful pattern for separating construction from serving. Our proposed workers own local lists. Databricks describes stateless query nodes using shared storage.

Their **product quantization (PQ)** splits a vector into blocks and stores a short code for each block using a learned codebook. Their example compresses 768 float32 values from 3,072 bytes to 48 bytes. They score compressed candidates, fetch more than the requested ten and rerank with original vectors. Nearby reads are combined to reduce storage requests. Reranking can fix ordering only among fetched candidates.

Our baseline uses IVF-Flat. Keeping full precision makes it easier to isolate the effects of routing and distribution. Compression is an option if memory becomes the limiting factor.

## 10. Research ideas for later

These are hypotheses to investigate after the course baseline. Related ideas already exist in [distributed partitioning research](https://pmc.ncbi.nlm.nih.gov/articles/PMC11469379/) and [Lance's distributed index design](https://lance.org/guide/distributed_indexing/). Check prior work before claiming novelty.

| Approach | What changes | What to test |
|---|---|---|
| A · Local fragments | Workers keep their portion of every list using shared centroids. | Can avoiding the global vector shuffle offset contacting all workers? |
| B · Whole lists | Each list has one owner. This is our baseline. | How often does routing avoid a worker? How uneven is the scan? |
| C · Hybrid | Split large lists or replicate hot ones, with a single scan per logical fragment. | Does lower tail latency justify extra storage and coordination? |

### Placement and routing

- **Locality during construction.** If 90% of a list already lives on one worker, compare moving it for balance with keeping it there. Count how many queries it takes to recover any extra build cost.
- **Lists searched together.** Use validation logs to count which lists co-occur. Spreading those lists can balance scans. Grouping them can reduce network requests. Test both under changing query mixes.
- **Adaptive probing.** Compare fixed probe counts with distance thresholds or gaps between centroids. Test whether network delay, queue depth and list sizes improve the decision to contact another worker.
- **Slow workers.** Measure how long the coordinator waits for the last response. Compare storage balance, per-query work balance and throughput under concurrency.

### Can geometry rule out a cluster safely?

Suppose we already have ten results and the tenth is at distance r. A new candidate must lie within that radius to improve the result or win a tie. Only portions of the query ball in unsearched centroid regions can still matter.

Store a **covering radius** R for each list, the largest distance of any member from its centroid c. For ordinary Euclidean distance the triangle inequality gives a lower bound on every member's distance from query q.

```text
lower bound = max(0, distance(q, c) − R)
Skip the list only if the lower bound is strictly greater than r.
```

For example, if the centroid is 0.9 away and the list radius is 0.2, every member is at least 0.7 away. With a current tenth distance of 0.5, we can safely skip the list. Equality needs tie handling. Use ordinary distances here, since squared distances do not obey this triangle inequality.

Two experiments follow from this observation.

1. Store each passage's distance to its centroid and sort within a list. A passage at radius s can be skipped when the absolute difference between s and the query's centroid distance exceeds r.
2. Give distant outliers their own searchable list or extra centroid. This may shrink the original list's bound. Keep every outlier reachable and measure the metadata and routing overhead.

**An exact guarantee requires checking or safely excluding every remaining list.** A fixed probe cutoff alone gives no such guarantee. Measure whether the bounds actually exclude enough vectors in 384 dimensions to justify computing them.

## 11. What we completed

1. Audited, embedded and indexed all 8,841,823 passages. Kept the 1,048,576-row pilot for in-memory timing.
2. Verified ordered top-ten results and scan counts against direct search.
3. Tested the 100,000-row index with 1, 2, 4 and 8 worker VMs plus a coordinator.
4. The full-corpus batch took 158.60 s serially and 36.14 s with eight local TCP workers. The two paths matched on all 320 query and probe combinations. The larger cloud run expired before completion.

**Project records** · The original scope is in `bdproposal.tex`. The preliminary measurements are in `progress_report_revised.pdf`. This guide records the team's working design. The [BEIR paper](https://arxiv.org/abs/2104.08663) provides benchmark context.
