# Spark-Based IVF Index Construction for RAG

YZV411E Big Data Analytics term project. Spark builds an IVF-Flat vector index over the
8.8M-passage MS MARCO corpus on a multi-node Dataproc cluster; the result is compared with
FAISS `IndexFlatIP` (exact) and FAISS `IndexIVFFlat`.

Team: Ömer Faruk San (150220307), Mustafa Kerem Bulut (150220303), Mehmet Emin Acar (150220316).

## Data

| What | Link | Size |
|---|---|---|
| Corpus and queries (BEIR/MS MARCO) | https://huggingface.co/datasets/BeIR/msmarco | corpus 1.63 GB Parquet, 8,841,823 passages |
| Relevance labels (qrels) | https://huggingface.co/datasets/BeIR/msmarco-qrels | `dev.tsv`, `test.tsv` |
| Original BEIR archive (alternative) | https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/msmarco.zip | |

The data is not stored in this repository. `scripts/download_data.py` fetches it.

## Setup

```bash
conda env create -f environment.yml
conda activate bda
pip install -e .
```

**Windows note.** Spark starts on native Windows with this environment and can read data, but it
cannot write files without Hadoop's `winutils.exe` (`HADOOP_HOME`). Run the Spark stages in WSL2
(`wsl --install -d Ubuntu`, then create the same conda env inside it), in the course Docker image
`quay.io/jupyter/pyspark-notebook`, or on Dataproc. The embedding stage does not use Spark and
runs on native Windows.

The machine that embeds also needs a CUDA build of `torch` and `sentence-transformers`; the
machine that runs the baselines needs `faiss-cpu`.

Choose a data directory **outside this folder, with an ASCII-only path** (Spark and Hadoop do
not cope well with spaces and non-ASCII characters), and export it once:

```bash
export IVF_DATA_ROOT=D:/ivf-data        # PowerShell: $env:IVF_DATA_ROOT = "D:/ivf-data"
```

Every stage also accepts `--data-root`, which may be a `gs://` URI on the cluster.

## Pipeline

| # | Stage | Module | Runs on | Status |
|---|---|---|---|---|
| 01 | Data audit, clean Parquet | `ivf.audit` | Spark | implemented, run on the full corpus |
| 01b | Nested subsets by ID hash (+ relevant passages) | `ivf.subset` | Spark | implemented |
| 02 | Embedding in resumable shards | `ivf.embed` | one GPU | implemented, run on 1M passages |
| 03 | KMeans training on a sample | `ivf.train_kmeans` | Spark | implemented |
| 04 | Cluster assignment (MLlib vs Arrow+BLAS) | `ivf.assign` | Spark | implemented |
| 05 | Inverted-list shards + manifest | `ivf.build_lists` | Spark | implemented |
| 06 | Exact top-k ground truth | `ivf.exact_gt` | Spark | planned (FAISS exact for now) |
| 07 | Batch IVF search | `ivf.batch_search` | Spark | planned |
| 08 | FAISS Flat / IVFFlat / HNSW baselines, Spark lists in FAISS | `ivf.faiss_baselines` | one machine | implemented |
| 08b | Single-machine batched NumPy build (reference) | `ivf.single_machine` | one machine | implemented |
| 09 | Out-of-core searcher, RAG demo | `ivf.searcher`, `demo/` | one machine | planned |

Helpers: `ivf.compare_encoders` (encoder pilot with a paired confidence interval), `ivf.load_ram` (RAM needed
to load the dataset), `ivf.evaluate` (Recall@10, MRR@10, overlap with exact search), `ivf.vectors` (load embedding
shards into NumPy). Subsets are nested and deterministic: `ivf.sampling` hashes the passage ID, and Spark and Python
give the same value.

### Run locally

```bash
python scripts/download_data.py                      # add --skip-corpus for queries and qrels only
python -m ivf.audit --master "local[4]"
python -m ivf.subset --master "local[8]" --name 1m --fraction 0.1123528 --include-relevant dev
python -m ivf.embed --kind corpus --input $IVF_DATA_ROOT/subset/1m --tag 1m    # GPU environment
python -m ivf.embed --kind queries
python -m ivf.embed --kind corpus                    # full corpus; rerun to resume
python -m ivf.train_kmeans --master "local[8]" --tag 1m --k 1024 --engine arrow   # default engine: mllib (12x slower here)
python -m ivf.assign --master "local[8]" --tag 1m --k 1024 --variant arrow     # or mllib; --compare checks both
python -m ivf.build_lists --master "local[8]" --tag 1m --k 1024             # --index-tag / --out-tag for a second index
python -m ivf.faiss_baselines --tag 1m --index flat          # writes the exact ground truth, run first
python -m ivf.faiss_baselines --tag 1m --index ivf --k 1024  # likewise: hnsw, lists
OPENBLAS_NUM_THREADS=8 python -m ivf.single_machine --tag 1m --k 1024
```

`--model` selects the encoder in every stage that needs it (default: `embedding.model` in `conf/config.yaml`).

### Run on a Spark Standalone cluster

The same jobs run against `--master spark://<master-host>:7077`; pass executor settings with
`--conf spark.executor.memory=4g --conf spark.executor.cores=4`. On a real cluster, `--data-root` must be a
shared file system (NFS, HDFS) and every node needs the Python environment with the package installed (or
`--py-files dist/ivf.zip`). `scripts/standalone_local.sh start <workers>` starts the same master and worker
processes on one machine; it is only a functional test, not a multi-node measurement.

### Run on Dataproc

Set `GCP_PROJECT` and `GCS_BUCKET` (environment variables, or `scripts/gcp_env.local.sh`).

```bash
bash scripts/gcp_check_quota.sh                      # do this first; quota increases are slow
gcloud storage cp -r "$IVF_DATA_ROOT/raw" "gs://$GCS_BUCKET/ivf/"
bash scripts/gcp_create_cluster.sh 4                 # 0 = single node, otherwise 2 or more workers
bash scripts/gcp_submit.sh 4 jobs/audit_job.py
gcloud dataproc clusters delete ivf-w4 --region "$GCP_REGION"
```

Clusters are created with `--max-idle 30m`, so a forgotten cluster deletes itself.

## Measurements

Each stage appends one JSON line to `logs/metrics.jsonl` and prints the same line to stdout with
the prefix `IVF_METRIC` (recoverable from the Dataproc driver log). Every number in the report
comes from these lines. `driver_peak_rss_mb` covers the driver Python process only; `tree_peak_mb` is the peak memory
of that process and all its children (the Spark JVM and Python workers in local mode; executors of a standalone
cluster are separate processes and not included).

## Tests

```bash
pytest
```

Spark tests are skipped automatically if Java or PySpark is missing.

## References

- BEIR: https://arxiv.org/abs/2104.08663
- MS MARCO: https://arxiv.org/abs/1611.09268
- FAISS: https://arxiv.org/abs/1702.08734, https://arxiv.org/abs/2401.08281, index types: https://github.com/facebookresearch/faiss/wiki/Faiss-indexes
- Product quantisation and IVFADC: https://doi.org/10.1109/TPAMI.2010.57
- k-means||: https://arxiv.org/abs/1203.6402
- Spark MLlib: https://arxiv.org/abs/1505.06807, clustering guide: https://spark.apache.org/docs/latest/ml-clustering.html
- Sentence-BERT: https://arxiv.org/abs/1908.10084, MiniLM: https://arxiv.org/abs/2002.10957
- RAG: https://arxiv.org/abs/2005.11401
- SPANN: https://arxiv.org/abs/2111.08566
