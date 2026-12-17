# Reproducing the full-corpus experiment

The checked-in aggregate files under [results/full-cloud](results/full-cloud) are enough to rebuild the report with `cargo run --release --locked -- report`. A fresh experiment needs the original data and an isolated cluster. Running it incurs cloud charges. No cloud credentials belong in this package.

## Fixed inputs

Use the pinned BEIR MS MARCO mirror, corpus order and development labels described in [README](README.md). The original corpus IDs equal the zero-based row numbers. Keep all 270 files under `data/rowcache`, including the short final block. Each stores normalized, 384-dimensional float32 rows. Keep the matching verification record in `results/openrouter-backfill.json`. The retrieval reference uses the first 64 evaluation queries from `data/paired/queries.json` and the aligned MiniLM matrix in `data/paired/queries.npy`.

Run the following in the project root on a Linux x86-64 host. Existing sample and truth files are reusable for the same inputs. Both commands refuse to overwrite files.

```bash
cargo build --release --locked
target/release/distrag sample data data/fit.f32
RAYON_NUM_THREADS=4 target/release/distrag full-truth data data/full-truth.npz
bash scripts/fit.sh compile
```

The sample contains 131,072 uniformly sampled rows without replacement, using seed 411 and the locked Rust dependencies. Its SHA-256 appears in every fit record. The training sample and retrieval queries have different roles. K-means sees passage embeddings only. The exhaustive reference scores the full corpus in blocks using matrix multiplication, independent of the index and list assignments.

## Cluster

The Google Compute Engine experiment uses Debian 12 in us-central1-a, one e2-standard-8 coordinator and eight e2-highmem-2 workers. The coordinator has a 120 GB boot disk and workers have 35 GB each. Each worker provides two vCPUs and 16 GiB of RAM. One Spark worker daemon runs on each participating worker. The coordinator runs the driver and Spark Standalone master. Use Java 17, Spark 3.5.5 for Scala 2.12, single-threaded OpenBLAS and a current Rust release build. The code runs CPU-only.

Use an isolated subnet. The coordinator is 10.83.0.10 and the workers are 10.83.0.11 through 10.83.0.18. The experiment uses private IPs for Spark, NFS and unauthenticated retrieval TCP. Restrict administration to trusted SSH access. The VMs need no attached service account. Configure VM expiry, automatic disk deletion and explicit teardown.

The coordinator exports `/srv/ivf` read-only to the workers over NFS. Put the following paths there, preserving the tree.

- `target/release/distrag`, `scripts/fit.sh`, `artifacts/fit/fit.jar`, `artifacts/fit/classes/` and `logs/`
- `data/fit.f32`, `data/rowcache/`, `data/full-truth.npz`, `data/paired/queries.json` and `results/openrouter-backfill.json`
- The Spark distribution under `spark-dist/` with its own `bin/` and `jars/`. The compile command can also use the Spark installation bundled with the pinned PySpark wheel.

For each new node, mount the share on the same path and set `SPARK_HOME=/srv/ivf/spark-dist`. Set `SPARK_LOCAL_IP` to that node's private address. On the coordinator start the master and on each participating worker start the worker daemon. Run these as services or in separate terminals, with local writable working directories.

```bash
# Coordinator
"$SPARK_HOME/bin/spark-class" org.apache.spark.deploy.master.Master --host 10.83.0.10 --port 7077

# Each worker
mkdir -p /tmp/fit-worker
"$SPARK_HOME/bin/spark-class" org.apache.spark.deploy.worker.Worker \
  --host "$SPARK_LOCAL_IP" --cores 2 --memory 9g --work-dir /tmp/fit-worker spark://10.83.0.10:7077
```

## Fit and assign

Run from `/srv/ivf`. The single-machine comparison uses Spark local mode with two threads on one worker VM. The other fits use MLlib with exactly 2, 4 and 8 worker hosts. Each executor has two cores. The helper checks how many hosts actually processed training partitions. Each fit caches the same 32 partitions before timing the model. The solver uses Euclidean distance, random initialization with seed 411, a 4 MiB block limit, zero tolerance and 12 iterations. Collect the JSON next to each output file.

```bash
# Worker 1
mkdir -p /tmp/fit1
SPARK_LOCAL_IP=127.0.0.1 bash scripts/fit.sh 'local[2]' 1 /tmp/fit1/local2

# Coordinator. Start with two registered workers and add workers between runs.
bash scripts/fit.sh spark://10.83.0.10:7077 2 artifacts/fit/spark2
bash scripts/fit.sh spark://10.83.0.10:7077 4 artifacts/fit/spark4
bash scripts/fit.sh spark://10.83.0.10:7077 8 artifacts/fit/spark8
```

The operator machine runs the next scripts. Supply an executable SSH wrapper via `CONNECT`. Its first argument selects node 0 through 8, and its second argument is a shell command. It must preserve the remote exit code and standard output. Use a fresh results directory to keep the measured run intact. Copy `local2.json` to `fit-local.json` and each `sparkP.json` to `fit-P.json` there.

```bash
export OUT=logs/recheck-cloud
mkdir -p "$OUT"
bash scripts/cloud-build.sh
# Stop the Spark worker daemons and master to release memory before serving.
bash scripts/cloud-study.sh
```

Spark schedules 270 block tasks for each assignment job. Each invokes one single-threaded Rust process with the same kernel. It returns 16-bit list IDs to the driver. Assignment timing covers reads, computation and collection. Saving the labels is timed separately. The driver checks every block. The operator checks label hashes across the four runs. The coordinator then gathers one immutable list-ordered vector file and ID file for serving. This step uses the coordinator's RAM and should run there.

## Search and ablation

The direct path scans sequentially on worker 1. For TCP, the coordinator routes a precomputed query to the owners of the chosen lists. Each worker reads only its assigned ranges into memory before timing starts. The coordinator merges at most ten IDs and scores per worker. An exhaustive request uses zero probes. Requesting all 1,024 lists is a separate correctness control. At each setting four warm-up requests precede 64 serial measurements. The timer covers routing, communication, scoring and merging. It excludes index loading, query encoding, text lookup and generation.

The main sweep tests direct and 1, 2, 4, 8 workers. The eight-worker ablation changes only list ownership. The balanced method places the largest remaining list on the least loaded worker. Round-robin uses list ID modulo eight. Contiguous assignment gives each worker 128 adjacent list IDs. A second sweep in reverse order uses filenames ending in `8b`. Each CSV includes the ordered-ID digest, a digest of per-query scan totals, the mean and p95 of the largest per-worker scan count, and retrieval quality. The two runs help expose timing variation. They do not establish statistical significance.

To capture the end-to-end demo, set `TUNNEL` to a foreground SSH wrapper targeting the coordinator and accepting local port-forward arguments. The study calls `scripts/full-demo.sh` while eight workers are running. The laptop needs the encoder, generator, text data and local model adapter. Only retrieval uses the remote workers. Keep the demo's latency separate from the vector-only benchmark.

Stop the services, remove the temporary VMs and disks, and remove the experiment's firewall rules, subnet and network after collecting the results.
