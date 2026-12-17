# Project handoff: Spark-Based IVF Index Construction for RAG

This document gives a teammate (and their Claude Code session) everything needed to continue the project on a different machine. Status as of **30 November 2026**.

Contents:
1. Course and assignment requirements
2. The proposal and the TA feedback
3. Decisions already made
4. What exists in this repo, and what is verified
5. Environment problems already hit (and fixes)
6. What to do next, in order
7. Where things are

---

## 1. Course and assignment requirements

Course: YZV411E Big Data Analytics, ITU, Fall 2026 (Assoc. Prof. Cihan Topal; TAs Abdullah Kavaklı, Zehra Demir, Emir Soydal). Term project is **40% of the grade**. Team of three:

- Ömer Faruk San, 150220307
- Mustafa Kerem Bulut, 150220303
- Mehmet Emin Acar, 150220316

General brief (course overview slides, `docs/course/course_overview.pdf`): find a real-life problem that benefits from big data analytics, research existing solutions, optimise one or develop your own, implement and test it, write a conference-style report. Bonus credit for results comparable to the state of the art.

Proposal template rules (`docs/course/proposal_template.tex`): at least **1 GB of data**; the project must **clearly demonstrate the benefit of chunked or distributed data processing**.

### Deadlines

| Item | Deadline | Format |
|---|---|---|
| Proposal | 20 Oct 2026 (done, scored 100/100) | |
| **Progress report** | **1 Dec 2026, 23:59, uploaded to Ninova as PDF** | LaTeX, **IEEE two-column**, **max 2 pages (strict)**. Must describe: (1) work completed, (2) work in progress, (3) work planned. |
| Final report + oral presentation | Finals week (January 2027) | **Exactly 4 pages**, IEEE conference template |

The course overview slide says 18 Dec for the progress report, but the Ninova assignment page says **1 Dec**. Ninova is the one that counts.

### TA requirements for the final report (Ninova announcement, 29 Oct 2026)

- Code must include the dataset or clear download instructions and links; cite the data sources.
- **Report RAM consumption when loading the dataset into memory.**
- Optional but recommended: run each configuration 5 times, report mean and standard deviation of execution time.
- Main report exactly 4 pages; extra results may go in a supplementary `.ipynb` referenced from the report, but everything essential must be inside the 4 pages.
- IEEE Conference template, do not change margins, fonts, spacing.
- AI acknowledgement following the ICLR AI policy.
- State each team member's role and contributions.
- Exceeding page limits gives a significant deduction.
- If using more than 4 worker nodes or bigger machines on GCP, request quota increases early.

---

## 2. The proposal and the TA feedback

Full proposal: `docs/proposal/proposal.pdf` (LaTeX source `proposal.tex`).

Summary: embed MS MARCO passages, use Spark MLlib KMeans to learn coarse centroids and assign every passage vector to an inverted list (IVF-Flat), write the lists as partitioned files, then at query time probe the nearest `nprobe` lists and score exactly. Compare with exact search on build cost, query speed, Recall@10 and top-10 overlap. Small RAG demo at the end. The original proposal ran everything in Spark local mode on one workstation.

**TA feedback on the proposal (score 100/100), verbatim:**

> - Only KMeans is distributed and everything runs on one workstation. Make a multi-node run part of the main plan.
> - Perhaps compare your index with FAISS's own Index/VFFlat as a baseline.
> - Please add direct links to the data and papers.

("Index/VFFlat" means `IndexIVFFlat`.) The implementation plan answers all three; the progress report must say explicitly how each one is addressed.

---

## 3. Decisions already made

These were decided with the team. Don't change them without discussing.

| Topic | Decision | Why |
|---|---|---|
| Multi-node platform | **GCP Dataproc**, clusters of 1 master + 2 to 4 workers (`n2-standard-4`), plus a single-node cluster as the 1-machine reference | TA asked for multi-node; course announcements assume GCP |
| Data | BEIR/MS MARCO, 8,841,823 passages, corpus Parquet 1.63 GB; dev queries + qrels for evaluation | > 1 GB without replication; has relevance labels |
| Encoder | 384-d MiniLM-class model; candidates `sentence-transformers/msmarco-MiniLM-L6-cos-v5` (current default in `conf/config.yaml`) and `all-MiniLM-L6-v2`; pick in a 100k pilot | Fits a 4-6 GB GPU, ~13.6 GB of float32 vectors for the full corpus |
| Metric | L2-normalise all vectors, L2 distance everywhere (KMeans, assignment, FAISS quantiser) | On unit vectors L2 ranking = cosine ranking; keeps Spark and FAISS comparable |
| KMeans | Train on a **1M sample**, k = 4096, `initMode="random"`, 20 iterations; then assign all 8.8M vectors in one pass | Full-corpus Lloyd iterations are ~15 min each; k-means\|\| init is too slow at large k |
| Distributed stages | audit, KMeans training, assignment, list writing, exact ground truth, batch IVF search (six, not one) | Answers TA comment 1 |
| Baselines | FAISS `IndexFlatIP` (exact), FAISS `IndexIVFFlat` with the same `nlist`, and the Spark-built lists loaded into a FAISS `IndexIVFFlat` (same scanner, so differences come only from the clustering) | Answers TA comment 2 |
| "Optimise an existing technique" angle | Assignment: MLlib `KMeansModel.transform` vs a vectorised `mapInArrow` + NumPy BLAS path; also an out-of-core searcher that loads only probed lists | Gives a measurable contribution |
| Hardware roles | Laptop with RTX 3060 (6 GB) for embedding; a **32 GB RAM machine** for full-scale FAISS baselines; Dataproc for all Spark scaling runs | FAISS Flat on 8.8M x 384 needs ~14 GB+ RAM |
| Budget | ~40 cluster hours, ~$50, within GCP free-trial credit. Always `--max-idle 30m`. | |

---

## 4. What exists in this repo, and what is verified

```
Term Project/
  CLAUDE.md                 instructions for Claude Code (auto-loaded)
  README.md                 data links, setup, how to run
  environment.yml           conda env "bda": Python 3.11, OpenJDK 11, PySpark 3.5.3
  pyproject.toml            package "ivf" (pip install -e .), pytest config
  conf/config.yaml          model, k, sample size, nprobe grid, shard sizes
  src/ivf/
    paths.py                Layout: every data path derived from one --data-root (local or gs://)
    spark.py                get_spark() session factory, common CLI args
    timing.py               stage() timer -> logs/metrics.jsonl + IVF_METRIC stdout line
    audit.py                Stage 01 (Spark): nulls, empty text, duplicate ids/texts, length stats, clean Parquet
    embed.py                Stage 02 (GPU, no Spark): resumable 100k-row Parquet shards (id, emb list<float32>)
  jobs/audit_job.py         Dataproc entry point for stage 01
  scripts/
    download_data.py        downloads corpus, queries, qrels from Hugging Face
    gcp_env.sh              project/bucket/region settings (override in gcp_env.local.sh)
    gcp_check_quota.sh      prints CPU quotas
    gcp_create_cluster.sh   cluster with N workers (0 = single node), --max-idle 30m
    gcp_submit.sh           zips src/ivf and submits a job with --data-root
  tests/                    test_helpers, test_embed, test_audit (+ conftest Spark fixture)
  docs/                     this file, the plan, proposal, course files
```

Data layout under `--data-root` (see `ivf/paths.py`):

```
raw/corpus/corpus-00000-of-00001.parquet
raw/queries/queries-00000-of-00001.parquet
raw/qrels/{dev,test}.tsv
clean/                      audit output (id, title, text)
emb/<model>/corpus/         part-00000.parquet ... + _meta.json
emb/<model>/queries/
index/<model>/k=<k>/        (planned) list shards + manifest.json
gt/<model>/                 (planned) exact top-100
reports/audit/              audit summary JSON
```

`download_data.py` keeps the Hugging Face subfolders, which is what `Layout.raw_corpus` / `raw_queries` expect. Confirm this the first time it runs, since the script has not been run against the real files yet.

### Verified

- `pytest`: **10 passed, 1 skipped** on Windows 11 with the `bda` env (Java 11).
  - Path layout, config loading, timing log.
  - Embedding shards: sizes, order, every id exactly once, unit-norm float32 vectors, resume after a deleted shard, refusal to resume with different settings (all with a **fake encoder**).
  - Audit counts and cleaning logic on a small Spark DataFrame.
- The Hugging Face dataset files exist at the expected paths (checked via the HF API).

### Not verified yet

- Audit end-to-end write (`test_run_end_to_end`) — skipped on native Windows, see section 5.
- Embedding with the real model on a GPU (`torch`, `sentence-transformers` were not installed). Throughput of 1,500 to 3,000 passages/s is an **estimate**.
- `download_data.py` never run against the real 1.63 GB file.
- All GCP scripts are untested (no `gcloud` on the original machine, no GCP project yet).
- Stages 03 to 09 do not exist yet.

---

## 5. Environment problems already hit (and fixes)

1. **Java 17 + Spark 3.5 on Windows failed to start** (`Unable to establish loopback connection` / `failed to open a new selector`). Switching the env to **OpenJDK 11** fixed it. `environment.yml` already pins 11 (also the Dataproc 2.2 Java version).
2. **Spark on native Windows cannot write files** without Hadoop's `winutils.exe` (`HADOOP_HOME and hadoop.home.dir are unset`). Reading works. Fix: run Spark stages in **WSL2 Ubuntu** (recommended) or the course Docker image `quay.io/jupyter/pyspark-notebook:c9ecde976a5f`, or on Dataproc. The embedding stage doesn't use Spark and runs fine on native Windows.
3. When running on Windows, set `JAVA_HOME` to the env's `Library` folder or Spark may pick up another Java:
   PowerShell: `$env:JAVA_HOME = "$env:CONDA_PREFIX\Library"`
4. **Paths with spaces or non-ASCII characters** (like the original course folder) break Spark/Hadoop. Keep data in e.g. `D:/ivf-data` or `~/ivf-data` inside WSL. Ideally the repo too.
5. Disk: full-scale embeddings are ~13.6 GB, plus 1.6 GB raw, plus clean copy and index (~14 GB more). Plan for **~40 GB free** if keeping everything local.

---

## 6. What to do next, in order

### Urgent: progress report, due 1 Dec 2026 23:59

The plan aimed to have 1M-subset results by now; that did not happen. The report should honestly describe:

- **Completed:** data choice and audit stage, embedding pipeline (resumable shards), project infrastructure (config, timing, tests), Dataproc scripts; revised plan answering all three TA comments (multi-node Dataproc, FAISS IVFFlat baseline, direct links).
- **In progress:** whatever actually ran by the deadline (e.g. data download + audit counts, the embedding pilot, GCP quota). Only real numbers, from `logs/metrics.jsonl`.
- **Planned:** stages 03 to 09, scaling experiments (single-node vs 2 vs 4 workers, corpus fractions), FAISS baselines, out-of-core searcher, RAG demo.

IEEE two-column template, 2 pages max, PDF upload on Ninova. Include direct links (see References in `README.md`, plus Databricks: https://www.databricks.com/blog/decoupled-design-billion-scale-vector-search).

### Then, implementation (details in `docs/IMPLEMENTATION_PLAN.md`)

1. **GCP**: project, billing, Dataproc + Storage APIs, bucket, run `scripts/gcp_check_quota.sh`, request quota increase if under 20 vCPUs. Confirm Dataproc image Spark/Python versions and adjust the PySpark pin if needed.
2. **Data**: `scripts/download_data.py`, run audit (in WSL/Docker), record dataset load RAM.
3. **Embedding pilot** on 100k passages for both candidate models (throughput + Recall@10 with exact search), pick one, embed the full corpus and dev queries, upload to GCS.
4. **Stage 03 `train_kmeans.py`**, **04 `assign.py`** (two variants), **05 `build_lists.py`** (`repartitionByRange` + `sortWithinPartitions` into ~64 shards + `manifest.json`), with correctness checks (each id exactly once, counts sum to N, variants agree >99.9%).
5. **Stage 08 `faiss_baselines.py`** and **`eval.py`** on the 1M subset (Recall@10, MRR@10, top-10 overlap, latency p50/p95, QPS for nprobe 1..128).
6. **Stage 06 `exact_gt.py`** and **07 `batch_search.py`** in Spark.
7. **Scaling runs on Dataproc**: strong scaling (0/2/4 workers, full corpus), size scaling (10/25/50/100%), assignment variant comparison, 3 to 5 repeats each.
8. **Stage 09 `searcher.py`** (out-of-core, loads only probed lists, LRU cache) and `demo/rag_demo.py`.
9. Final 4-page report + `notebooks/results.ipynb` + presentation.

### Suggested team split (from the plan)

- Member A: data, embeddings, FAISS baselines, RAG demo.
- Member B: Spark index build (03 to 05), assignment optimisation, searcher.
- Member C: GCP setup, cluster scripts, exact GT, scaling runs, plots.

---

## 7. Where things are

| File | What |
|---|---|
| `docs/IMPLEMENTATION_PLAN.md` | The approved, detailed plan (feasibility numbers, architecture, steps, risks, references) |
| `docs/proposal/proposal.pdf`, `.tex` | Graded proposal |
| `docs/course/course_overview.pdf` | Course slides with grading and project brief |
| `docs/course/proposal_template.tex` | Official template (1 GB rule, chunked/distributed rule) |
| `README.md` | Setup, run commands, data and paper links |
| `CLAUDE.md` | Working rules for Claude Code |
