# PySpark IVF pilot (progress report, 30 November 2026)

A separate line of work, kept in its own folder: a PySpark implementation of the IVF-Flat pipeline and the
1M-passage pilot behind the two-page progress report. Nothing outside this folder depends on it or was changed
by it; the Rust/Scala `distrag` pipeline and the full cloud study at the repository root came later.

## Contents

| Path | What |
|---|---|
| `progress_report/progress_report.pdf` | The two-page IEEE progress report (source `progress_report.tex`, figure in `figures/`) |
| `progress_report/WORK_LOG.md` | Everything that was done: decisions, all results, problems found, limits |
| `progress_report/results/` | The metric logs (JSON lines) every number comes from; `collect_numbers.py` prints them, `make_figures.py` redraws the figure |
| `ivf-project/` | Python package `ivf`: audit, subsets, embedding, KMeans training (MLlib or Arrow+BLAS), assignment, inverted lists, FAISS baselines, single-machine reference; tests and scripts |

## Main results (one laptop, 8 cores, 999,574-passage subset, k = 1024)

| | Result |
|---|---|
| Audit of all 8,841,823 passages | no missing or empty fields, 162 exact duplicate texts; 37.0 s on 8 threads |
| Encoder (exact search, 1M) | all-MiniLM-L6-v2: Recall@10 0.829, MRR@10 0.596 |
| KMeans training, 20 iterations | MLlib 314 s, Arrow+BLAS engine in Spark 25.8 s (same training cost), NumPy 20.9 s |
| Assignment of all vectors | MLlib `transform` 68.9 s, Arrow+BLAS 3.95 s, identical clusters |
| Spark-built lists in FAISS vs FAISS IVF-Flat | same quality at every nprobe (top-10 overlap within 0.5 points) |
| Spark Standalone, 1 → 2 worker processes on one machine | 1.47× (audit), 1.20× (assignment), 1.27× (KMeans); not multi-node |

## Run

```bash
cd ivf-project
conda env create -f environment.yml && conda activate bda
pip install -e . faiss-cpu
pytest                                   # 35 tests, no data needed
python scripts/download_data.py --data-root ~/ivf-data   # MS MARCO (BEIR) from Hugging Face, about 1.65 GB
```

Every stage takes `--data-root` and logs one line per step to `logs/metrics.jsonl`; the commands for the whole pilot
are in `ivf-project/README.md` and `progress_report/WORK_LOG.md` (section 8). The embedding stage needs a GPU build of
PyTorch and `sentence-transformers`. Rebuild the report with `tectonic -X compile progress_report.tex` in
`progress_report/`.

## Notes

* `ivf-project/docs/` and `ivf-project/CLAUDE.md` are the handoff documents written before the pilot. They describe a
  GCP Dataproc plan and subsets made of the first N passages. The team instead followed the proposal (Spark
  Standalone, three nodes) and used hash-sampled subsets that contain every dev-relevant passage, because only 3.4% of
  the dev queries have a relevant passage among the first million passages (`WORK_LOG.md`, sections 2 and 6).
* Recall on the subset is higher than on the full corpus. The logs keep the original absolute paths of the laptop.
* Data, vectors and indexes are not included (about 10 GB); course material is left out.
* Prepared with an AI coding assistant (Claude, Anthropic), as stated in the report's acknowledgment.
