# Spark-Built IVF Index for RAG: Implementation Plan

> **Status note (30 Nov 2026):** this is the plan as approved on 16 Nov. Changes since: `io.py` became `src/ivf/paths.py` (avoids shadowing Python's `io`); the env uses OpenJDK 11, not 17; the Databricks reference is https://www.databricks.com/blog/decoupled-design-billion-scale-vector-search. The dates in the step headings have slipped; see `docs/HANDOFF.md` section 6 for current priorities.

## Context

Term project for YZV411E (40% of grade), team of three. The proposal (Spark MLlib KMeans builds IVF-Flat lists over MS MARCO embeddings, compared with exact search) scored 100, with three TA requests:

1. Only KMeans is distributed and everything runs on one workstation. **Make a multi-node run part of the main plan.**
2. Compare against **FAISS's own `IndexIVFFlat`** as a baseline.
3. Add **direct links** to data and papers.

Constraints found while reading the course material:

- **Progress report is due 1 December 2026, 23:59** on Ninova (not 18 December as the proposal assumed): IEEE two-column LaTeX, strict 2 pages, must state work done, work in progress, work planned. That is 15 days from today (16 Nov).
- Final report: exactly 4 pages, IEEE conference template, plus oral presentation in finals week. Required content: dataset download instructions and citations, RAM consumption when loading the dataset, team member contributions, AI acknowledgement (ICLR AI policy). Optional: 5 repeats per configuration with mean and std; supplementary `.ipynb`.
- The TA announcement assumes GCP worker nodes and warns that quota increases are slow.
- Template requirement: the project must "clearly demonstrate the benefit of chunked or distributed data processing", with at least 1 GB of data.

Decisions made with the user: multi-node runs on **GCP Dataproc**; heavy local work on a **teammate's 32 GB machine** (this laptop has 16 GB RAM, RTX 3060 6 GB, 26 GB free disk, and no Java, Docker, WSL distro, gcloud, PySpark or torch installed).

## What changes from the proposal

| Proposal | Revised |
|---|---|
| Spark local mode on one workstation | Dataproc cluster is the main platform; local mode is only for development and the single-node reference point |
| Only KMeans distributed | Six distributed stages: audit, KMeans training, assignment, list shuffle/write, exact ground truth, batch IVF search |
| Exact Flat baseline only | FAISS `IndexFlatIP` + FAISS `IndexIVFFlat` (same `nlist`), plus the Spark-built index loaded into FAISS so both use the same scanner |
| References by name | Direct URLs for dataset, qrels, and every paper |

## Feasibility analysis (the numbers that drive the design)

- **Corpus:** 8,841,823 passages. At 384 dims float32: 8.84M x 384 x 4 B = 13.6 GB raw; Parquet will be about the same (floats barely compress).
- **Embedding:** MiniLM-class encoder, fp16, max 128 tokens, on a 6 GB GPU: estimated 1,500 to 3,000 passages/s, so 1 to 2 hours for the full corpus. Estimate, to be measured in the pilot. Written in 100k-row shards so it is resumable.
- **KMeans cost:** one Lloyd iteration is N x k x d multiply-adds. Full corpus with k = 4096: 1.4e13 per iteration, about 15 minutes per iteration on 16 JVM cores. Too slow to iterate on. **Train on a sample instead** (FAISS itself caps training at 256 points per centroid): 1M sample x 4096 x 384 = 1.6e12, roughly 1.5 to 2 minutes per iteration on 16 cores. Use `initMode="random"` because k-means|| initialisation is expensive at large k.
- **Assignment:** one pass over all 8.84M vectors, same cost as one full iteration. `KMeansModel.transform` (per-row JVM) estimated at about 15 minutes on 16 cores; a vectorised `mapInArrow` path using BLAS (`X @ C.T`) is estimated at a few minutes. Both will be measured; this is the "optimise an existing technique" angle.
- **FAISS baselines at full scale** need about 14 GB for vectors plus overhead, so 32 GB RAM: teammate's machine, or the Dataproc master sized `n2-highmem-4`.
- **Cluster size and quota:** 1 master + 4 workers of `n2-standard-4` is 20 vCPUs. Free-trial projects are often capped below that. Check the regional CPU quota on day 1; fallback is `e2-standard-4` workers with a 2-vCPU master, or a maximum of 3 workers.
- **Cost:** about $1.2 per cluster hour with 4 workers; budget 40 cluster hours, about $50, inside the $300 free trial. Always create clusters with `--max-idle=30m` so a forgotten cluster deletes itself.
- **Upload:** 14 GB to GCS on a home uplink can take hours. Fallback: run the embedding job on Colab or Kaggle and write straight to GCS.

## Architecture

```
BEIR/MS MARCO parquet (1.63 GB)
   | [Spark] 01 audit: nulls, empty text, exact duplicates, length stats
   v
clean passages --> [GPU, single node] 02 embed, L2-normalise, 100k-row parquet shards
   v
gs://<bucket>/emb/  (id, emb array<float>[384])       ~13.6 GB
   | [Spark] 03 KMeans train on 1M sample  -> centroids.npy (k x 384)
   | [Spark] 04 assign all vectors (broadcast centroids; MLlib vs Arrow+BLAS variants)
   | [Spark] 05 repartitionByRange(cluster) + sortWithinPartitions -> list shards + manifest
   v
gs://<bucket>/index/k=4096/  shard-*.parquet + manifest.json (cluster -> shard, offset, count)
   | [Spark] 06 exact top-100 ground truth for 6,980 dev queries (broadcast query matrix, per-partition top-k, merge)
   | [Spark] 07 batch IVF search (queries x nprobe clusters, join with lists, top-k)
   v
[single node] 08 FAISS Flat, FAISS IVFFlat, Spark-built lists loaded into FAISS
[single node] 09 out-of-core searcher (loads only probed lists) + small RAG demo
```

Metric: vectors are L2-normalised and L2 distance is used everywhere (training, assignment, FAISS quantiser). On unit vectors L2 ranking equals cosine ranking, which keeps Spark and FAISS directly comparable.

## Repository layout

Create under `Term Project/` in the course folder. Data lives outside the repo in a configurable `DATA_DIR` with an ASCII-only path (the course folder path contains spaces and Turkish characters, which Spark and Hadoop handle poorly).

```
Term Project/
  README.md                 dataset links, download + run instructions (TA requirement)
  environment.yml           python 3.11, pyspark pinned to the Dataproc image's Spark version, pyarrow, numpy, faiss-cpu, sentence-transformers
  conf/config.yaml          paths (local or gs://), model, k, sample size, nprobe grid, seeds
  src/ivf/
    paths.py                path handling for local and GCS (Layout), config loading
    timing.py               stage timer writing JSON lines (wall time, rows, executors, cores, peak memory)
    audit.py                01
    embed.py                02
    train_kmeans.py         03
    assign.py               04 (two variants behind a flag)
    build_lists.py          05
    exact_gt.py             06
    batch_search.py         07
    faiss_baselines.py      08
    searcher.py             09 out-of-core IVF searcher
    eval.py                 Recall@10, MRR@10, nDCG@10, top-10 overlap
  jobs/                     thin spark-submit entry points, one per stage
  scripts/
    download_data.py        fetch corpus, queries, qrels
    gcp_create_cluster.sh   parameterised by worker count; always sets --max-idle
    gcp_submit.sh           gcloud dataproc jobs submit pyspark wrapper
    run_scaling.sh          loops over worker counts, corpus fractions, repeats
  notebooks/results.ipynb   plots and tables from the JSON logs (supplementary)
  demo/rag_demo.py          retrieve + generate, prints passage IDs as sources
  tests/                    unit tests on a 10k-row fixture
  report/                   progress (IEEE, 2 pp) and final (IEEE, 4 pp) LaTeX
```

All stages take input and output URIs, so the same code runs with `local[*]` and on Dataproc.

## Implementation steps

### Step 0: Environment and accounts (16 to 18 Nov)
- GCP: create project, enable billing, Dataproc and Storage APIs, create a regional bucket, **check CPU quota and request an increase the same day if below 20 vCPUs**.
- Local dev: a conda env with Python 3.11, OpenJDK 17 and PySpark pinned to match the chosen Dataproc image (confirm the image's Spark and Python versions before pinning). On Windows, native Spark needs `winutils`; the simpler route is installing WSL2 Ubuntu or Docker (the recitation already uses `quay.io/jupyter/pyspark-notebook`). The teammate's machine needs the same env.
- Git repository with the layout above; shared with the team.

### Step 1: Data and audit (18 to 19 Nov)
- `download_data.py` pulls corpus, queries and qrels from the links in the References section.
- `audit.py` (Spark): row count, null or empty `_id`/`text`, exact duplicate text (`groupBy(sha2(text))`), passage length distribution. Writes a JSON summary and a cleaned Parquet dataset. Duplicates are reported, not dropped, so qrels IDs stay valid.
- Record RAM when loading the dataset (required by the TA).

### Step 2: Embeddings (19 to 22 Nov)
- Pilot on 100k passages comparing two 384-d candidates (`sentence-transformers/all-MiniLM-L6-v2`, `sentence-transformers/msmarco-MiniLM-L6-cos-v5`): throughput and Recall@10 on dev queries with exact search. Pick one.
- `embed.py`: length-sorted batches, fp16, L2-normalise, write `(id, emb)` Parquet in 100k-row shards; skips shards that already exist. Same script embeds the 6,980 dev queries.
- Run on the 6 GB GPU, upload shards to GCS, then free local disk. Produce subsets (1%, 10%, 25%, 50%) by taking shard prefixes.

### Step 3: Spark index build (20 to 26 Nov, on a 1M subset first, then full)
- `train_kmeans.py`: sample, `pyspark.ml.clustering.KMeans(k, initMode="random", maxIter=20, seed)`, save centroids as `.npy` plus the Spark model. Log per-run cost (WSSSE) and time. Primary k = 4096; sensitivity runs at 1024 and 16384 if time allows.
- `assign.py`: variant A `model.transform`; variant B `mapInArrow` with broadcast centroids and NumPy BLAS. Output `(id, cluster, emb)`.
- `build_lists.py`: `repartitionByRange(S, "cluster")`, `sortWithinPartitions("cluster")`, write S shard files (S about 64) and `manifest.json`. Avoids 4096 tiny directories that `partitionBy` would create.
- Correctness checks: every valid ID appears exactly once; cluster counts sum to N; variant A and B agree on more than 99.9% of rows; list-size histogram (imbalance statistic).

### Step 4: Baselines and retrieval evaluation (24 to 28 Nov on 1M; full scale in December)
- `faiss_baselines.py`:
  - `IndexFlatIP`: exact reference, latency and ground truth on subsets.
  - `IndexIVFFlat` trained by FAISS with the same `nlist` and training sample: build time, recall vs `nprobe`.
  - **Spark-built index in FAISS**: `IndexFlatL2` quantiser filled with Spark centroids, lists loaded directly via `invlists.add_entries`. Same scanner as the FAISS baseline, so any recall difference comes only from the clustering.
- `exact_gt.py` (Spark): distributed brute-force top-100 for all dev queries on the full corpus; cross-checked against `IndexFlatIP` on the 1M subset.
- `eval.py`: nprobe in {1, 2, 4, 8, 16, 32, 64, 128}; Recall@10 and MRR@10 against qrels, top-10 overlap against exact, latency p50/p95, QPS.

### Step 5: Progress report (28 Nov to 1 Dec)
IEEE two-column, 2 pages. Minimum content to have by then: audit results, embedding throughput, end-to-end build on 1M locally and on Dataproc, a first 2-worker vs 4-worker timing, FAISS IVFFlat vs Spark-built recall curve on 1M. Explicitly states how each of the three TA comments is addressed, with direct links.

### Step 6: Scaling experiments on Dataproc (2 to 20 Dec)
- **Strong scaling:** full corpus, workers in {single-node cluster, 2, 4}; per-stage time for train, assign, list write, exact GT. Speedup and efficiency plots.
- **Size scaling:** 4 workers, corpus fractions 10%, 25%, 50%, 100%.
- **Single-machine reference:** FAISS IVFFlat build and a batched NumPy build on the 32 GB machine, same k and sample.
- **Assignment optimisation:** MLlib transform vs Arrow+BLAS, same cluster.
- Three repeats per configuration as the default (five where a run is under 10 minutes); report mean and std. Startup and write time are included, as promised in the proposal.
- `batch_search.py` (Spark): throughput of distributed batch retrieval for all dev queries vs single-node FAISS.

### Step 7: Out-of-core searcher and RAG demo (15 to 27 Dec)
- `searcher.py`: centroids in memory, loads only probed lists via the manifest with an LRU cache. Report peak RAM against FAISS Flat holding all vectors in memory. This is the "benefit of chunked processing" result.
- `rag_demo.py`: top-5 passages into a small generator, answer printed with passage IDs. Generator choice (local small model or an API) decided then; it is a demo, not an evaluated component.

### Step 8: Final report and presentation (finals week, January 2027)
4 pages exactly, IEEE conference template: problem, related work, method, experiments, RAM table, contributions per member, AI acknowledgement. `results.ipynb` as supplementary.

## Suggested split across the team

- **Member A (data and embeddings):** steps 1 and 2, FAISS baselines, RAG demo.
- **Member B (Spark index build):** step 3, assignment optimisation, searcher.
- **Member C (cluster and evaluation):** GCP setup, cluster scripts, exact GT, scaling runs, plots.
- Report sections follow ownership.

## Risks and fallbacks

| Risk | Fallback |
|---|---|
| GCP quota below 20 vCPUs or increase denied | 2 to 3 workers, or `e2-standard-2` master; report the node counts actually used |
| KMeans at k = 4096 too slow or unstable | k = 1024 as primary; smaller training sample (256 x k points) |
| Executor OOM on 384-d array columns | More partitions (about 128 MB each), `spark.sql.execution.arrow.maxRecordsPerBatch` at 10k, raise executor memory overhead |
| Upload of 14 GB too slow | Embed on Colab or Kaggle and write straight to GCS |
| Full-scale FAISS does not fit in 32 GB | Run it on an `n2-highmem-8` VM for one hour, or report FAISS at 50% and state it |
| Time before 1 Dec runs out | Progress report uses the 1M subset only; full-scale runs are listed as planned work |

## References to add (TA comment 3)

- Dataset: https://huggingface.co/datasets/BeIR/msmarco and qrels https://huggingface.co/datasets/BeIR/msmarco-qrels ; original zip https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/msmarco.zip
- BEIR: https://arxiv.org/abs/2104.08663 ; MS MARCO: https://arxiv.org/abs/1611.09268
- FAISS: https://arxiv.org/abs/1702.08734 and https://arxiv.org/abs/2401.08281 ; index types: https://github.com/facebookresearch/faiss/wiki/Faiss-indexes
- Product quantisation / IVFADC (Jégou et al., TPAMI 2011): https://doi.org/10.1109/TPAMI.2010.57
- k-means||: https://arxiv.org/abs/1203.6402 ; MLlib: https://arxiv.org/abs/1505.06807 ; Spark clustering docs: https://spark.apache.org/docs/latest/ml-clustering.html
- Sentence-BERT: https://arxiv.org/abs/1908.10084 ; MiniLM: https://arxiv.org/abs/2002.10957 ; RAG: https://arxiv.org/abs/2005.11401
- SPANN (disk-based cluster index, related work): https://arxiv.org/abs/2111.08566
- Databricks "Decoupled by Design": https://www.databricks.com/blog/decoupled-design-billion-scale-vector-search

All URLs get opened and checked once before they go into the report.

## Verification

- `pytest tests/`: on a 10k-row fixture, the Spark-built index with `nprobe = nlist` returns exactly the brute-force top-10; assignment covers each ID once; manifest counts match.
- Local end-to-end run on the 1% subset with `local[4]`, then the same commands on a 2-worker Dataproc cluster, comparing output row counts and recall numbers.
- Spark-built vs FAISS IVFFlat recall curves on 1M should be within a few points at equal nprobe; a large gap means a bug in the metric or normalisation.
- Distributed exact ground truth matches `IndexFlatIP` on the 1M subset.
- Every reported number traces to a JSON log line produced by `timing.py`; plots regenerate from logs via `results.ipynb`.

## First actions after approval

1. Create the repository skeleton, `environment.yml`, config, `timing.py`, `paths.py`, and the download script. (done)
2. Implement `audit.py` and `embed.py`, with tests on a small fixture. (done)
3. Write the GCP cluster and submit scripts so the quota check can happen immediately. (written, not run)
