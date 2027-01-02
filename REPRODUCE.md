# Reproducing the earlier studies

These are the instructions for the work that came before the Dimension Split engine: the Spark build and 64-query IVF study, the laptop pilots, the embedding backfill and the first worker protocol. The [README](README.md) covers Dimension Split itself, including how to get the data and run it. [CLOUD.md](CLOUD.md) covers the full-corpus Spark cluster.

## Course Distributed IVF-Flat Baseline (Spark + 64-Query Sweep)

In the original course study, Spark MLlib trained 1,024 centroids and assigned all 8,841,823 MS MARCO passages, evaluated on 64 held-out queries across the same 9-VM GCP cluster (621/640 exact top-ten neighbors, 23.78 ms p95, 55.47% labeled Recall@10 at 64 probes).

### Build measurements

Spark MLlib fitted 1,024 centroids on the same seeded sample of 131,072 rows. A separate Spark job applied the Rust assignment kernel to all 8,841,823 rows. All eight fits (a first pass and an isolated repeat for each mode) matched byte for byte after conversion to float32, and the four assignment hashes were identical.

| Spark deployment | Worker vCPUs | First fit | Isolated fit | Assign | Fit speedup | Assignment speedup |
|---|---:|---:|---:|---:|---:|---:|
| Local on one worker VM | 2 | 171.61 s | 206.84 s | 163.76 s | 1.00× | 1.00× |
| Two worker VMs | 4 | 129.44 s | 109.44 s | 90.22 s | 1.89× | 1.82× |
| Four worker VMs | 8 | 68.89 s | 69.22 s | 50.07 s | 2.99× | 3.27× |
| Eight worker VMs | 16 | 58.33 s | 65.81 s | 29.64 s | 3.14× | 5.53× |

The first fits overlapped the data upload. The isolated fits ran one at a time in reverse order (8, 4, 2, local) after the search study, and fit speedups use them. Assignment ran once per mode. The timers exclude JVM startup and final packing. The distributed modes also used a separate driver. More workers supplied more aggregate CPU capacity. See the [measurement files](results/full-cloud) and [reproduction instructions](CLOUD.md).

## Search and placement

The cloud search uses one immutable list-ordered vector file. Each worker loads only its assigned ranges into memory. The timed part starts with a 384-dimensional query and ends at the merged top ten. Direct search and the single TCP worker use the same class of worker VM. The other TCP paths use 2, 4 and 8 workers. All report tables use the full corpus.

The eight-worker ablation compares the largest-list-first greedy strategy with round-robin and contiguous list ownership. It reverses the order on a second pass. Balanced assignment reduced the range between the largest and smallest shard to 881 rows, compared with 110,596 for round-robin and 166,669 for contiguous assignment. At 64 probes, balancing cut the mean busiest-worker scan by 2.8% relative to round-robin (110,798 vs 113,937 rows) and the p95 busiest scan by 10.5%. Its p95 latency was lower than round-robin's in both passes (23.78 vs 25.74 ms, then 38.60 vs 45.10 ms). The second pass was 61–94% slower for every policy on the exhaustive scan, so compare policies only within a pass. Storage balance mostly fixes memory skew. Per-query load depends on which lists a query probes. Use the placement control in [the report](REPORT.html) to compare the busiest worker with end-to-end p95 at each probe count.

## Read the results or replay the full model

Run commands from the repository root. The checked-in report and slides work offline. The arrow keys navigate the presentation. The original vectors, weights and trained model stay on the laptop. The archive contains source code, benchmark outputs and the rendered documents.

```bash
cargo build --release --locked
cargo test --locked
cargo test --locked --manifest-path embedding/Cargo.toml
target/release/distrag report
# Optional PDF export with Playwright for Node installed
node scripts/print.cjs
```

On the original laptop, replay the cloud model using the verified cache. This streams 270 blocks through memory. It can take a minute per question. It uses CPU, with no cloud login or API calls.

```bash
bash scripts/replay.sh
bash scripts/replay.sh "Does adding salt raise or lower the boiling point of water?"
```

The Rust replay uses the cloud centroids and original list IDs. If the compact index is missing, the script builds it from the saved model files under `artifacts/fit/`. Run the [cloud workflow](CLOUD.md) to recreate them on another machine. Copy `spark8.f32` and `assign-8.u16` from the coordinator before teardown. The model files must match the hash record in `results/full-cloud/freeze.json`.

## Earlier development checks

The smaller in-memory studies and the full-corpus laptop batch remain available for validation. They used different builders and timing boundaries. The report and slides focus on the full Google Cloud experiment.

| Supplement | Evidence |
|---|---|
| Corpus audit and embedding checks | [Audit](results/audit.json), [cache](results/openrouter-backfill.json) |
| Full-corpus local batch, separate Rust K-means | [Build](results/rust-full/build.json), [serial](results/rust-full/direct.csv), [8 processes](results/rust-full/tcp8.csv) |
| 1,048,576-row Rust pilot | [Direct](results/rust-loopback/direct.csv), [8 processes](results/rust-loopback/tcp8.csv) |
| 100,000-row reference study | [Direct](results/100000-1024/direct-evaluation.csv), [8 VMs](results/100000-1024/remote8-evaluation.csv) |

### Run the earlier laptop pilot

Run commands from the repository root in WSL. Rust handles serving, routing, list placement and native benchmarks. No Google Cloud login or GPU is needed for these commands. The generated datasets and indexes stay on the original machine.

```bash
cargo build --release --locked
cargo test --locked
target/release/distrag query artifacts/paired-demo data/paired/queries.npy 0 64
bash scripts/demo.sh
bash scripts/demo.sh "What happens when salt is added to water?"
```

The demo uses two Rust worker processes bound to loopback. It starts and stops them automatically. The Python model adapter encodes a question, passes one vector to Rust, looks up the top three original passages and runs the generator on CPU. Output includes scores and IDs for checking the answer. Use the example question for the documented result. A small generator can still make mistakes.

```bash
# CPU-only checks and a fresh Spark-to-Rust integration test
CUDA_VISIBLE_DEVICES='' .venv/bin/python -m pytest -q
bash scripts/smoke.sh "artifacts/smoke-$(date +%s)"

# Run direct and 1, 2, 4, 8 processes without overwriting the recorded measurements
bash scripts/rust-study.sh artifacts/pilot data/pilot/truth.npz logs/recheck artifacts/rust
```

The benchmark starts workers on ephemeral loopback ports. It compares ordered-ID SHA-256 digests, mean scan counts and overlap across all layouts. The reference stores the actual query matrix and FAISS exact IDs. Loading, warm-up and process startup are outside the timed region. Each line measures one synchronous request at a time. The local pilot has only 32 queries. Timing is sensitive to other laptop activity.

### Rebuild the small reference from a fresh checkout

Use Linux, stable Rust 1.88 or newer, Python 3.11 or 3.12 and Java 17 for PySpark 3.5.5. Rust alone can build the report from the supplied aggregate files. The Ubuntu helper extracts the APT-indexed OpenJDK 17 runtime to this project's ignored `.runtime/` after checking its SHA-256. It leaves system Java unchanged. The Spark commands prefer that runtime unless you set JAVA_HOME explicitly.

```bash
cargo build --release --locked
cargo run --release --locked -- report
bash scripts/java17.sh                       # Ubuntu only, if Java 17 is needed
uv venv --python 3.12
uv pip install -r requirements-local.txt
source .venv/bin/activate
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
bash scripts/fetch.sh
bash scripts/fetch-generator.sh
python -m distrag.data prepare
python -m distrag.data encode --limit 100000
python -m distrag.build --rows 100000 --workers 2 --out artifacts/paired-demo
DATA=data bash scripts/demo.sh
DATA=data bash scripts/smoke.sh
```

The report opens with the illustrated walkthrough and ends with the detailed measurements. Download [PRESENTATION.html](PRESENTATION.html) or [SLIDES.html](SLIDES.html) and open it locally in a browser. Both contain the same final deck with embedded videos. Use the arrow keys to navigate. [SLIDES.pdf](SLIDES.pdf) contains the 26 static slides. The report generator and print script produce the earlier deck and can overwrite these files. The fetch scripts pin public model and dataset revisions. Source data and model weights are outside the submission archive. Follow the [MS MARCO dataset terms](https://huggingface.co/datasets/BeIR/msmarco) when redistributing data.

Sample files contain **incremental** cuts. The first 10,000 rows keep every labeled positive. The next file adds 90,000 distractors. Read all files through a cut to get its advertised size. Seed 411 fixes the distractors and query split. CPU is the default. The measured 100k cloud input was encoded on an RTX 3050 Ti with FP16 inference and float32 output. Explicit `--device cuda` selects CUDA on a compatible installation. CPU results can differ slightly. Use fresh directories when changing model, inference precision, corpus or seed.

### Rebuild the separate Rust pilot

```bash
python -m distrag.data cache --limit 1048576
python -m distrag.prefix
python -m distrag.build --data data/pilot --rows 1048576 --lists 1024 --workers 1 --out artifacts/pilot
python -m distrag.bench truth --data data/pilot --rows 1048576 --queries 32 --split validation --truth data/pilot/truth.npz --out data/pilot/reference
bash scripts/rust-study.sh
```

This pilot uses the first 32 blocks of 32,768 passages in corpus order. It keeps only questions with every labeled positive in the prefix. The original pilot used CUDA for passage encoding, CPU for queries and the batched NumPy builder. The order-biased pilot must not be treated as a representative full-corpus evaluation. Cache files use whole blocks. Each complete extra million-row layout needs roughly 1.6 GB of disk. Remove or change the layout directory when rebuilding the underlying index.

### Separate full-corpus batch on a laptop

The Rust builder uses four CPU threads to train 1,024 centroids on a seeded sample of 131,072 rows. It makes two passes over the verified row cache, sampling during the first and assigning during the second. Each of the 270 index files records list offsets and 16-bit row positions within one block. The 19.83 MB index reuses the original 13.58 GB of float32 vectors. Keep both together.

Use the complete original cache in `data/rowcache`, its matching hash in `results/openrouter-backfill.json` and the query matrix and labels in `data/paired`. The first two commands create new outputs only. Skip them when those outputs already exist on the original laptop.

```bash
cargo build --release --locked
mkdir -p logs
RAYON_NUM_THREADS=4 target/release/distrag full-truth data data/full-truth.npz
RAYON_NUM_THREADS=4 target/release/distrag full-build data artifacts/compact >logs/compact.json
bash scripts/full-study.sh data artifacts/compact logs/full-recheck
```

The reference scores every row for the first 64 evaluation queries using blocked matrix multiplication. The study first streams the blocks in a single process, then assigns block number `b` to loopback worker `b % 8`. Every worker receives the query vectors and complete ranked centroid IDs once. For each block and query, the worker visits lists in that order and saves its running top ten at 4, 16, 64, 256 and 1,024 lists. Local results merge across blocks, then across workers. The script checks ordered-ID and scan-count digests at every setting.

Each CSV repeats the **same complete sweep time** across its five rows. The sweep reads every block once and eventually scores every passage for every query. Counts at earlier checkpoints describe how much scoring each probe budget would require. Timings include disk reads, routing, scoring and merging. Serial ran first and each path ran once. Cache state and shared storage can affect the comparison. Use the smaller studies for single-query latency.

### Optional paid OpenRouter backfill

This Rust utility fills the last 2,976,351 rows of the original MS MARCO cache. It requires the first 179 local blocks in `data/rowcache/`, the pinned `data/raw/corpus.parquet` and `data/encoder/tokenizer.json`. The laptop GPU stays idle. Check progress offline from the repository root with `bash scripts/embedding-status.sh`.

Only `check` and `run` send passage text to OpenRouter and incur charges. They read `OPENROUTER_API_KEY` from the ignored root `.env` file. Keep that file private. The client uses `sentence-transformers/all-minilm-l6-v2`, clips text to 126 content tokens for the local 128-token setting and normalizes 384-dimensional float32 vectors. A compatibility check compares API results with a local block before the first run.

```bash
cargo build --locked --release --manifest-path embedding/Cargo.toml
bin=embedding/target/release/distrag-embed
"$bin" check 0 512    # Paid, once per cache
"$bin" run 16         # Paid, start or resume with 16 request threads
"$bin" verify         # Offline, also runs automatically at completion
```

Keep `data/openrouter/` between runs. It stores the checks, pending batches of up to 1,024 vectors and the spending ledger. The client budgets just under $2 across runs at $0.005 per million tokens. Reservations for failed or unconfirmed calls count toward this limit. Use `confirmed_usd` for reported charges. Set a provider-side key limit for independent protection.

After an interruption, repeat only the `run` command. Completed batches are reused. The offline verifier checks all 270 blocks for format, size, finite values and unit norms, then saves the vector SHA-256 and usage summary in `results/openrouter-backfill.json`. The compact index depends on this cache.

## Rust worker protocol

```bash
# Example on a trusted network. Use one terminal per process.
target/release/distrag serve artifacts/paired-demo 0 127.0.0.1:8041
target/release/distrag serve artifacts/paired-demo 1 127.0.0.1:8042
target/release/distrag query artifacts/paired-demo data/paired/queries.npy 0 64 127.0.0.1:8041 127.0.0.1:8042
```

The last command takes a zero-based query row and a probe count. Zero means exhaustive search. Omit endpoints for direct in-process search. For more owners, run `target/release/distrag pack SOURCE NEW_DIRECTORY P` first. Each worker needs the route manifest and its own numbered folder. The coordinator with remote endpoints needs only the manifest. The server binds the supplied address and uses plain TCP without authentication. Use loopback or a private, firewall-isolated subnet.

A persistent connection carries a 32-byte build digest, k and list count, then the float32 query and int32 list IDs. Workers return the number scanned plus at most ten compact uint32 IDs and float32 scores when all IDs fit; legacy int64 replies remain supported for larger IDs. The high bit of the request k and reply candidate count negotiates the compact format. Control fields use network byte order. Arrays use little-endian encoding. Missing or inconsistent replies fail the query. Rust retains a bounded local top ten, breaking equal scores by smaller original ID. No corpus vectors move during a query.

## Reproduce the cloud reference

These steps describe existing, isolated Debian 12 machines. They create no cloud infrastructure. Use an authorized environment and check billing before provisioning. All VM runs here were temporary. The scripts below configure NFS and packages, so run them only on a lab subnet dedicated to this job.

1. Use private addresses 10.83.0.10 for the coordinator and 10.83.0.11 through .18 for workers. Allow cluster traffic only within that subnet. Use the same Unix UID on each host. Run `bash scripts/cluster-setup.sh coordinator` on the coordinator and `bash scripts/cluster-setup.sh worker` on each worker. Copy the repo to the shared directory /srv/ivf. Keep the existing venv. Install requirements.txt there with its pip. Copy prepared vectors, queries.npy, queries.json and raw corpus into data. Keep the dataset identical on every host.
2. From /srv/ivf, run `bash scripts/cluster-daemon.sh master` on the coordinator and `bash scripts/cluster-daemon.sh worker` on exactly two workers. Each worker offers two cores. Set CORES to 2 or 4 before sourcing scripts/cluster-env.sh to limit executors. The build script does this for each run. The number of serving owners is independent.
3. Use a clean working copy for reproduction. Commands below write to results. On the coordinator run the following.

```bash
source scripts/cluster-env.sh
python -m distrag.spark audit --master spark://10.83.0.10:7077 --metrics results/audit.json
bash scripts/build-study.sh 100000 1024
python -m distrag.study prepare
```

4. On **each** serving worker, run `bash scripts/serve-layouts.sh 100000-1024 ID 8200 1 2 4 8` replacing ID with its zero-based worker number. This launches the original Python reference for each active layout. Run `python -m distrag.study baseline` in a second shell on worker zero after sourcing scripts/cluster-env.sh.
5. Run the multi-VM sweep on the coordinator, then save the results before removing the machines.

```bash
python -m distrag.study remote --hosts 10.83.0.{11..18} --port 8200
python -m distrag.check results/100000-1024
```

The independent builds train KMeans from a stable hashed sample of 32,768 rows for up to five iterations. Different executor counts can yield different centers. Serving always redistributes the same two-executor index. For each architecture, validation chooses the best exact-neighbor overlap that fits 20 ms p95 among positive probe counts. Lower p95 breaks ties. Exhaustive search is reported separately. The evaluation curve is descriptive. The committed evidence includes aggregate CSVs, selection records, environment and agreement summaries. Raw per-query cloud files were on temporary disks and are unavailable.

## Share the project

Run `bash scripts/package.sh` for a source and results ZIP. It includes the generated slides and report. Raw data, model weights, environments, cloud access material, prior course submissions and conversation history are excluded.
