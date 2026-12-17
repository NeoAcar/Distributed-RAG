# CLAUDE.md

YZV411E (ITU, Fall 2026) Big Data Analytics term project: **Spark-built IVF-Flat vector index for RAG over MS MARCO (8.8M passages)**, compared with FAISS `IndexFlatIP` and FAISS `IndexIVFFlat`, with multi-node runs on GCP Dataproc.

**Read `docs/HANDOFF.md` before doing anything.** It has the course requirements, the TA feedback, decisions already made, what is done and verified, known environment problems, and the next steps. The full implementation plan is `docs/IMPLEMENTATION_PLAN.md`; the graded proposal is `docs/proposal/`.

## Rules for working in this repo

- Do not re-open decisions listed under "Decisions already made" in `docs/HANDOFF.md` (Dataproc for multi-node, MS MARCO, 384-d MiniLM-class encoder, L2-normalised vectors with L2 distance everywhere, KMeans trained on a sample). Raise a concern if you see a real problem, but don't silently change direction.
- Every stage takes `--data-root` (local dir or `gs://` URI) and must run unchanged with `--master local[N]` and on Dataproc. Use `ivf.paths.Layout` for all paths, `ivf.spark.get_spark` for sessions.
- Every measured number must come from `ivf.timing.stage(...)` (writes `logs/metrics.jsonl` and prints an `IVF_METRIC` line). Do not report numbers that are not in a log line. Keep estimates and measurements clearly separated.
- Data never goes in the repo. The data directory must be outside the repo, on a path with no spaces and no non-ASCII characters (Spark/Hadoop break on them), e.g. `D:/ivf-data` or `~/ivf-data` in WSL.
- Add a test in `tests/` for each new stage, on a tiny fixture. Spark tests use the `spark` fixture in `tests/conftest.py`.
- Clusters must always be created through `scripts/gcp_create_cluster.sh` (it sets `--max-idle 30m`). Never leave a cluster running.
- Reports: IEEE conference template, unchanged formatting. Progress report max 2 pages, final report exactly 4 pages. Page limits are strictly enforced by the TAs.

## Commands

```bash
conda env create -f environment.yml && conda activate bda && pip install -e .
pytest
python -m ivf.audit --master "local[4]" --data-root <DATA_ROOT>
python -m ivf.embed --kind corpus --data-root <DATA_ROOT>
```
