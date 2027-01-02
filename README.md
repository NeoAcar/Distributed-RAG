<h1>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/readme/hero-dark.svg">
  <img src="assets/readme/hero-light.svg" width="100%" alt="Dimension Split. Distributed vector search where every worker holds a slice of every passage. 8.8 million passages, 8 workers, no replicas.">
</picture>
</h1>

Most distributed vector indexes give each passage to one worker. When that worker stops, its passages are gone until it comes back. When a query needs many passages from one worker, everyone waits for it.

**Dimension Split cuts the vectors instead of the collection.** Each of 8 workers stores 48 of the 384 dimensions of all 8,841,823 MS MARCO passages. Every worker scans the same rows for every query, and every selected passage can still be scored after workers go down. With half the cluster stopped and no replicas, Recall@10 goes from 54.0% to **52.4%**. The same outage takes Distributed IVF from 54.3% to 30.0%.

[Report (4 pages)](report/final_report.pdf) · [Slides](SLIDES.pdf) · [Scaling laws](SCALING_LAWS.md) · [Measurements](results) · [Run it](#run-it) · [Video](https://youtu.be/ZE_1vnnGMp4)

## The idea

Picture the collection as a matrix with one row per passage. Document Split and Distributed IVF cut it into rows. Dimension Split cuts it into columns.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/readme/ownership-dark.svg">
  <img src="assets/readme/ownership-light.svg" width="100%" alt="Three layouts losing workers 1 to 4. Document Split and Distributed IVF lose half the passages, and Recall@10 falls from 56.5% to 29.1% and from 54.3% to 30.0%. Dimension Split keeps half of every passage, and Recall@10 falls from 54.0% to 52.4%.">
</picture>

The two row layouts are our baselines:

- **Document Split** scans every passage, so it is exact and slow. It sets the quality ceiling.
- **Distributed IVF** groups passages into 1,024 clusters, gives whole clusters to workers, and scans the 64 nearest to the query. It is fast, but uneven.

Dimension Split uses the same clusters and the same 64 probes as Distributed IVF. The only difference is who stores what.

## How a query runs

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/readme/query-dark.svg">
  <img src="assets/readme/query-light.svg" width="100%" alt="A worked example with six passages and eight workers. Each worker gets one slice of the query, scores the same six passages and returns its best three. The coordinator estimates the missing partial scores, sums each row and ranks the passages. One passage was in no reply and is lost.">
</picture>

<sub>The scores are made up. The estimates come from the same merge the coordinator runs.</sub>

Worker $w$ compares its 48 dimensions of the query with its 48 dimensions of each passage. The partial scores add up to the full similarity:

$$s_w(x) = -\tfrac12\lVert q_w - x_w\rVert^2, \qquad \sum_{w=1}^{8} s_w(x) = q^\top x - 1$$

Sending every partial score would cost megabytes per query, so each worker returns only its best $L$. We write $L$ as a multiple of the ten results we want: 16.4× means $L = 164$, and 100× means $L = 1{,}000$. It all takes one round trip.

### Filling in the gaps

A passage can rank high overall and still miss one worker's list. That silence is informative: the missing score can't be better than the last score the worker did return. The coordinator fits a normal distribution to the passage's known scores, cuts it off at that point, and uses the mean of what remains.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/readme/merge-dark.svg">
  <img src="assets/readme/merge-light.svg" width="100%" alt="Left: a normal curve cut at a worker's last returned score, with the estimate at the mean of the remaining tail. Right: Overlap@10 with ten replies per worker rises from 43.2% with local dot products to 63.9% with squared distance, 65.0% with rotation and 70.9% with the conditional mean.">
</picture>

An orthogonal rotation, applied once to passages and to each query, spreads information across the slices without changing any full score. A stopped worker sends no cutoff, so its dimensions are left out and the passages are ranked on the rest.

## Results

All runs used Google Cloud: one `e2-standard-8` coordinator and eight `e2-highmem-2` workers. Quality is measured on 3,490 queries.

| Layout | Overlap | Recall | Recall, 4 down | MRR | Median ms | p95 ms | KB | Busiest worker |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| Document Split | 100.0% | 56.5% | 29.1% | 30.2% | 180.9 | 270.4 | 12.9 | 1.00× |
| Distributed IVF | 96.1% | 54.3% | 30.0% | 29.3% | 15.1–15.2 | 20.0–20.3 | 13.1 | 1.54× |
| **Dimension Split 1×** | 70.9% | 51.0% | **48.0%** | 28.6% | 15.1–15.4 | 17.1–17.3 | 3.2 | **1.00×** |
| **Dimension Split 16.4×** | 88.1% | 53.7% | **51.9%** | 29.1% | 15.8–15.9 | 17.6–23.0 | 13.1 | **1.00×** |
| **Dimension Split 100×** | 92.6% | 54.0% | **52.4%** | 29.2% | 17.6 | 21.0 | 66.6 | **1.00×** |

<sub>Overlap, recall and MRR are at rank ten. Overlap is the share of the exact top ten recovered. Recall is the share of labeled relevant passages found. KB is traffic per query. Busiest worker is the rows it scans relative to the average. Ranges span two runs. IVF and Dimension Split latency is from Round 3, one query at a time. Document Split latency is from a separate 512-query run. Latency excludes encoding the query and generating an answer.</sub>

### Every worker scans the same rows

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/readme/balance-dark.svg">
  <img src="assets/readme/balance-light.svg" width="100%" alt="Rows scanned by the busiest worker relative to the average. Dimension Split: 1.00 on all 3,490 queries. Distributed IVF: mean 1.54, 95th percentile 1.92, maximum 2.54.">
</picture>

Distributed IVF stores nearly equal amounts on each worker, but one query's clusters often land on the same few machines. Dimension Split has nothing to balance, because each worker reads its slice of every selected row.

Equal rows did not mean equal time. At 15×, the slowest worker averaged 14.0 ms per query while the mean worker took 10.4 ms, because some cloud machines were slower than others.

### Workers can disappear without replicas

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/readme/fault-dark.svg">
  <img src="assets/readme/fault-light.svg" width="100%" alt="Recall@10 as workers go down. With four of eight down: Dimension Split 52.4%, Distributed IVF 30.0%, Document Split 29.1%. With seven down: 40.6%, 8.3% and 9.1%.">
</picture>

With one worker left, its 48 dimensions still find 40.6% of the relevant passages, nearly five times as many as Distributed IVF. Precision against the exact ranking suffers more: with four workers down, Overlap@10 falls from 92.6% to 75.4%.

Workers were excluded in a fixed order, starting with W1. The test measures ranking quality after a known loss. It does not cover detecting failures, recovering from them, or losing the coordinator.

### The coordinator does not have to wait

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/readme/quorum-dark.svg">
  <img src="assets/readme/quorum-light.svg" width="100%" alt="Recall@10 when merging after the first replies, on the same 1,000 queries. Waiting for six of eight takes Dimension Split 100× from 54.4% to 53.4% and Distributed IVF from 54.7% to 37.6%.">
</picture>

A late worker is treated like a stopped one, so the coordinator can answer as soon as enough replies arrive (`--quorum 6`). Dimension Split loses one point of recall. Distributed IVF loses 17, because its slowest worker tends to be the one holding the most selected passages.

How much time this saves depends on the machines. At 100×, p99 was 21.4 ms with six replies over 1,000 queries. Waiting for all eight, over the full 3,490, gave 45.1 ms in the same round and 27.6 ms in the next. Two of the eight machines accounted for two thirds of the skipped replies.

### Scaling

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/readme/scaling-dark.svg">
  <img src="assets/readme/scaling-light.svg" width="100%" alt="Left: median latency from one to eight workers. Document Split speeds up 7.3 times, Distributed IVF 4.4 times and Dimension Split 5.3 times. Right: modeled traffic per query at 3,072 dimensions is 99.1 KB for Distributed IVF and 23.8 KB for Dimension Split.">
</picture>

From one worker to eight, Dimension Split's median fell from 89.0 to 16.7 ms, a 5.3× speedup. Distributed IVF reached 4.4× in the same sweep. In the later Round 3 runs the two were level at eight workers, so we don't claim a latency win.

Wider embeddings favor Dimension Split on traffic. It sends each query dimension once, while the row layouts send the whole query to each worker. At 1,536 dimensions and $L = 164$, the model gives 17.7 KB per query against 49.9 KB for IVF. Another embedding model may need a different $L$.

### What it costs

- **More replies for the same quality.** At IVF's traffic, Dimension Split recovers 88.1% of the exact top ten against IVF's 96.1%. Coming within 0.3 points of IVF's recall took 5.1 times the traffic.
- **Work at the coordinator.** It merges up to $8L$ partial scores, and that grows with the number of workers.
- **Batches favor IVF.** With 64 queries at a time, IVF's load evens out and it served 142.9 queries per second against 71.1 for Dimension Split at 15×.

## Run it

You need Linux on x86-64 and Rust 1.88 or newer. The tests need no data. They run all three layouts over local TCP, including a stopped worker.

```bash
git clone https://github.com/NeoAcar/Distributed-RAG.git
cd Distributed-RAG
cargo build --release --locked
cargo test --locked
```

### 1. Get the data

The corpus is the [BEIR release of MS MARCO](https://huggingface.co/datasets/BeIR/msmarco), encoded with [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2). The script downloads pinned versions and checks the corpus hash. Plan for about 30 GB of disk. Encoding 8.8 million passages is the slow part, so use a GPU if you can. It resumes where it stopped.

```bash
uv venv --python 3.12 && source .venv/bin/activate
uv pip install -r requirements-local.txt

bash scripts/fetch.sh                            # corpus, queries, labels, encoder
python -m distrag.data prepare                   # audit and query split
python -m distrag.data encode --limit 10000      # query vectors, plus a small sample
mkdir -p data/paired && cp data/queries.{json,npy} data/paired/
python -m distrag.data cache --device cuda       # all passages, in 270 blocks
```

<details>
<summary><b>Your vectors will not match our hashes. Update them before step 2.</b></summary>

<br>

The index tools refuse vectors that differ from the ones we measured, and a different GPU is enough to change the last bits. We don't host our 13.58 GB of vectors. To use your own, record their hashes in your working copy:

```bash
python - <<'PY'
import hashlib, json, pathlib
import numpy as np

digest = hashlib.sha256()
blocks = sorted(pathlib.Path("data/rowcache").glob("*.npy"))
assert len(blocks) == 270, len(blocks)
for block in blocks:
    digest.update(np.load(block))
for name in ("results/openrouter-backfill.json", "results/full-cloud/freeze.json"):
    path = pathlib.Path(name)
    record = json.loads(path.read_text())
    record["vector_sha256"] = digest.hexdigest()
    path.write_text(json.dumps(record, indent=2) + "\n")
PY
```

Then, after the `sample` command in step 2, put the output of `sha256sum data/fit.f32` into `sample_sha256` in `results/full-cloud/fit-8.json`. Your scores should be close to ours, but not identical.

</details>

### 2. Build the index

```bash
target/release/distrag sample data data/fit.f32                 # 131,072 training rows
target/release/distrag full-truth data data/full-truth.npz      # exact top 10, 64 queries
python scripts/dim-truth.py                                     # exact top 100, 3,490 queries
target/release/distrag dim-study global-spherical build         # 1,024 clusters
target/release/distrag dim-study cloud-pack artifacts/spherical-packed
```

One packed file serves all three layouts. Each worker reads only its own part.

### 3. Search

Eight workers on one machine need about 14 GB of memory.

```bash
pack=artifacts/spherical-packed
for w in {0..7}; do
  target/release/distrag dim-study cloud-worker $pack dim 8 $w 127.0.0.1:$((9001 + w)) &
done

# Once all eight workers have loaded
target/release/distrag dim-study cloud-bench $pack dim 8 \
  --probes 64 --limit 164 --queries 3490 127.0.0.1:{9001..9008}

kill $(jobs -p)
```

The benchmark prints one JSON line with latency, quality, traffic and load.

| To try | Change |
|:--|:--|
| More or fewer replies | `--limit 1000` for 100× |
| Four workers down | `--drop 0,1,2,3` |
| Answer after six replies | `--quorum 6` |
| Batches | `--batch 64` |
| A baseline | `ivf` or `doc` in place of `dim` in both commands, without `--limit` |

On a cluster, start one worker per machine and list their private addresses. Each machine needs the packed index, `data/fit.f32` and `results/full-cloud/fit-8.json`. The protocol has no authentication, so keep it on a private network. [CLOUD.md](CLOUD.md) describes the machines we used.

## Find your way around

| Path | What is there |
|:--|:--|
| [`src/dim_study/cloud_eval.rs`](src/dim_study/cloud_eval.rs) | The engine: workers, coordinator, partial-score merge, benchmark |
| [`results/gcp-round3`](results/gcp-round3) | Final latency runs, and four workers down at each $L$ |
| [`results/gcp-round2`](results/gcp-round2) | Worker loss, early replies, batches |
| [`results/gcp-scaling`](results/gcp-scaling) | One to eight workers |
| [`SCALING_LAWS.md`](SCALING_LAWS.md) | Cost models for compute, traffic, memory and failures |
| [`DIM_STUDY.md`](DIM_STUDY.md) | The experiments that led to this design |
| [`SLIDES.html`](SLIDES.html) | Slides with animations. Download and open in a browser |
| [`REPRODUCE.md`](REPRODUCE.md) | Spark index build, laptop pilots and other earlier work |
| [`assets/readme/build.py`](assets/readme/build.py) | Draws the figures on this page from the logs |

## Authors

Mehmet Emin Acar, Ömer Faruk San and Mustafa Kerem Bulut, Istanbul Technical University. Built for YZV 411E Big Data Analytics. The [report](report/final_report.pdf) lists who did what and how AI tools were used.

MS MARCO has its own [terms of use](https://huggingface.co/datasets/BeIR/msmarco). Check them before sharing the data.
