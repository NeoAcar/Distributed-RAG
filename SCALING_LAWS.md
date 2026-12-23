# Scaling Laws & 9-VM GCP Validation for One-Round Distributed Retrieval

This report formalizes the scaling laws for **one-round distributed vector retrieval** across our three architectures—**Document Sharding (Doc Split)**, **Distributed IVF (Whole-List LPT)**, and **Dimension Splitting (Dim Split)**—and validates them on a 9-VM Google Compute Engine cluster (`1 × e2-standard-8` coordinator + `8 × e2-highmem-2` workers, `us-central1-a`) over all **8,841,823 MS MARCO passages** (`D = 384`, spherical global IVF with `C = 1,024` lists and fixed `nprobe = 64`).

All raw measurements live in [results/gcp-scaling/](results/gcp-scaling) and were produced by the zero-header TCP engine in [src/dim_study/cloud_eval.rs](src/dim_study/cloud_eval.rs). There is **no replication, no erasure coding, no compression, and no second network round-trip**.

---

## 1. Notation & Frozen Workload

| Symbol | Meaning | Value in GCP study |
|---|---|---:|
| $N$ | Corpus size (documents) | 8,841,823 |
| $D$ | Embedding dimension | 384 |
| $W$ | Provisioned workers ($W \mid D$) | 1, 2, 4, 8 |
| $C$ | Global spherical IVF lists | 1,024 |
| $p$ | Lists probed per query (`nprobe`) | 64 |
| $S$ | Documents in the $p$ selected lists | 557,083 mean (3,490q) |
| $A$ | Active workers per query (whole-list IVF) | 7.9991 mean ($W=8$) |
| $k$ | Final top-$k$ returned | 10 |
| $o$ | Oversampling factor ($L = k \cdot o$) | 1×–100× (15× = 150) |
| $U$ | Distinct candidate IDs across Dim Split replies | 866.2 mean ($o = 15\times$) |

Under balanced lists, expected scan volume is $S \approx Np/C = 552{,}614$ (measured mean: **557,083**, `6.30%` of the corpus).

---

## 2. Parallel Compute & Per-Query Load Balance ($\rho$)

Let $s_w$ be the number of full documents scanned by worker $w$ on a single query (with $\sum_w s_w = S$ for IVF, and $s_w = N/W$ for Doc Split). Every worker in Dim Split scans all $S$ routed rows over $D/W$ coordinates.

| Method | Worker coordinate work (MACs) | Cluster total MACs | Bottleneck worker | Per-query imbalance $\rho = \frac{\max_w \text{work}_w}{\text{mean}_w \text{work}_w}$ |
|---|---:|---:|---:|---:|
| **Doc Split** | $D \cdot N / W$ | $ND$ | $D \lceil N/W \rceil$ | **1.00** (always) |
| **Dist. IVF (LPT)** | $D \cdot s_w$ | $DS$ | $D \max_w s_w$ | **1.54** mean at $W=8$ ($1.00 \le \rho \le W$) |
| **Dim Split** | $(D/W) \cdot S$ | $DS$ | $(D/W) \cdot S$ | **1.00** (always) |

- **Static vs. dynamic balance:** Whole-list LPT balances stored rows across workers nearly perfectly (`1.105M` rows/worker, static $\rho = 1.0005$), yet **per-query** probed clusters land unevenly on workers, yielding $\rho = 1.540$ mean (`p95 = 1.923`, `max = 2.543`) at $W = 8$. On GCP, the busiest IVF worker averages **19.28 ms** while the lightest takes **6.08 ms**.
- **Dim Split eliminates stragglers structurally:** Every worker scans the exact same $S$ rows over $D/W = 48$ coordinates, guaranteeing **$\rho = 1.000$ on every single query** (`14.48 ms` mean, `13.50 ms` min).

---

## 3. Network Traffic Scaling Laws

### Theoretical bit-level model (headerless)

With FP32 coordinates/scores (32 bits), minimum document ID width $\lceil\log_2 N\rceil$ bits (24 bits for $N = 8.84\text{M}$), and cluster ID width $\lceil\log_2 C\rceil$ bits (10 bits for $C = 1{,}024$):

- **Doc Split:**
  $$B_{\mathrm{req}} = 32WD,\qquad b_{\mathrm{reply},1} = k\bigl(\lceil\log_2 N\rceil + 32\bigr),\qquad B_{\mathrm{doc}} = B_{\mathrm{req}} + W\,b_{\mathrm{reply},1}$$
- **Dist. IVF (Whole-List LPT):** Let $A$ be the active worker count per query. Under uniform ownership,
  $$\mathbb{E}[A] = W\!\left(1 - \left(1 - \frac{1}{W}\right)^p\right) \quad \bigl(\text{best: } A=1,\; \text{worst: } A=\min(W,p)\bigr).$$
  For $W=8, p=64$, $\mathbb{E}[A] = 7.9984$ (measured on GCP: **7.9991**).
  $$B_{\mathrm{req}} = 32AD + p\lceil\log_2 C\rceil,\qquad b_{\mathrm{reply},1} = k\bigl(\lceil\log_2 N\rceil + 32\bigr),\qquad B_{\mathrm{ivf}} = B_{\mathrm{req}} + A\,b_{\mathrm{reply},1}$$
- **Dim Split ($L = k \cdot o$):**
  $$B_{\mathrm{req}} = 32D + Wp\lceil\log_2 C\rceil,\qquad b_{\mathrm{reply},1} = L\bigl(\lceil\log_2 N\rceil + 32\bigr),\qquad B_{\mathrm{dim}} = B_{\mathrm{req}} + W\,b_{\mathrm{reply},1}$$

### Measured zero-header wire protocol (`cloud_eval.rs`, bytes/query)

Session metadata (`method`, `workers`, `width`, `probes`, `limit`) is negotiated once in a 44 B handshake. Per query, **zero headers** are sent: coordinates and scores are FP32 (4 B), cluster IDs are `uint16` (2 B), and returned doc positions are `uint32` (4 B, implicit positional IDs).

| Method | Coordinator → Workers (B/query) | Workers → Coordinator (B/query) | Total at $W=8, D=384, p=64$ |
|---|---:|---:|---:|
| **Doc Split** | $4WD$ | $8Wk$ | `12,288 + 640 =` **12,928 B** |
| **Dist. IVF** | $4AD + 2A + 2p$ | $8Ak$ | `12,431 + 640 =` **13,071 B** |
| **Dim Split ($L=150$)** | $4D + 2Wp$ | $8WL$ | `2,560 + 9,600 =` **12,160 B** |
| **Dim Split ($L=164$)** | $4D + 2Wp$ | $8WL$ | `2,560 + 10,496 =` **13,056 B** *(IVF byte match)* |

Because worker replies arrive **in parallel** over 8 independent TCP streams, per-worker transfer time scales with $B_{\mathrm{req}}/W + b_{\mathrm{reply},1}$ rather than the summed coordinator ingress until the coordinator NIC saturates. On GCP (`e2-standard-8`, 16 Gbps), `o = 50×` (`34.6 KB` total, `4 KB/worker`) adds only **+0.11 ms** of network RTT (`0.59 ms` vs `0.48 ms` at `15×`).

---

## 4. Memory & Coordinator Merge Complexity

All three methods use **implicit positional IDs** (`0 B` docID storage on workers and `0 B` docID map in coordinator RAM):

| Resource | Doc Split | Dist. IVF (LPT) | Dim Split |
|---|---:|---:|---:|
| **Worker vectors** | $4ND/W$ (`1.70 GB`) | $4ND/W$ (`1.70 GB`) | $4ND/W$ (`1.70 GB`) |
| **Worker extra state** | `0 B` | `0 B` | $4N$ precomputed `half_norms` (`35.4 MB` → `1.74 GB` RSS) |
| **Coordinator routing** | `0 B` | $4CD$ (`1.57 MB`) | $4CD$ (`1.57 MB`) + $O(D)$ Givens rotation |
| **Coordinator merge** | Sorted $W$-way heap: $O(W + k \log W)$ (`0.013 ms`) | Sorted $A$-way heap: $O(A + k \log A)$ (`0.017 ms`) | Upper-bound prune + `distance_censored` (`0.31 ms` @15×, `0.79 ms` @50×, `1.40 ms` @100×) |

---

## 5. Candidate Survival Under Worker Failure (No Replication)

Let $m \in \{0, \dots, W\}$ be the number of distinct healthy workers returning a true top-$k$ document, and $h_m$ its empirical fraction. Under a uniformly random loss of $f$ workers with **zero replication**:

$$\mathbb{E}[\mathrm{Coverage@}k \mid f] = 1 - \sum_{m=0}^{W} h_m \frac{\binom{f}{m}}{\binom{W}{m}}.$$

- **Doc Split & Dist. IVF** partition documents (rows), so every document has $m \le 1$, causing linear survival $(1 - f/W)$—losing half the cluster ($f = 4$) destroys **50%** of the corpus.
- **Dim Split** stores a rotated $D/W$ slice of **every** document on every worker. Any document returned by $m > f$ workers survives **every** possible $f$-worker outage, and the coordinator ignores failed workers in `distance_censored` (conditioning only on live workers).

---

## 6. 9-VM Google Compute Engine Validation (`results/gcp-scaling/` & `results/gcp-round2/`)

Cluster: `1 × e2-standard-8` coordinator + `8 × e2-highmem-2` workers (`us-central1-a`), `N = 8,841,823`, `D = 384`, `C = 1,024`, `nprobe = 64`. Exact parity was verified across all batch sizes and transports (`IVF W=8` `ordered_id_sha256 = e4a56c3c...`, `Dim 15× = 63c5e582...`, `Dim 100× = 6f9092b0...` identical across `B = 1, 8, 32, 64`).

### 6.1 Apples-to-Apples Full 3,490-Query IR Effectiveness (`W = 8`, `@10` & `@1`)

| Method (`W = 8`, 3,490 queries) | Ovl@10 | Ovl@1 | **R@10** | **MRR@10** | **nDCG@10** | **MAP@10** | **R@1** | **MRR@1** | Bytes / q | RAM / W |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Doc Split** *(Exact BF ceiling)* | 100.0% | 100.0% | 56.51% | 30.23% | 36.26% | 29.75% | 18.41% | 18.91% | 12,928 B | 1.70 GB |
| **Dist. IVF** | 96.13% | 97.59% | 54.34% | 29.31% | 35.05% | 28.83% | 17.97% | 18.48% | 13,071 B | 1.70 GB |
| **Dim Split (`1×`)** | 70.90% | 84.56% | 51.04% | 28.58% | 33.73% | 28.12% | 18.10% | 18.60% | 3,200 B | 1.74 GB |
| **Dim Split (`5×`)** | 83.25% | 92.26% | 53.22% | 28.95% | 34.51% | 28.48% | 17.87% | 18.37% | 5,760 B | 1.74 GB |
| **Dim Split (`10×`)** | 86.46% | 93.58% | 53.42% | 29.02% | 34.62% | 28.56% | 17.86% | 18.34% | 8,960 B | 1.74 GB |
| **Dim Split (`15×`)** *(equal B)* | 87.86% | 94.47% | 53.64% | 29.07% | 34.70% | 28.60% | 17.88% | 18.37% | 12,160 B | 1.74 GB |
| **Dim Split (`16.4×`)** *(exact IVF B)* | 88.10% | 94.61% | 53.68% | 29.09% | 34.74% | 28.63% | 17.87% | 18.34% | 13,056 B | 1.74 GB |
| **Dim Split (`20×`)** | 88.70% | 94.93% | 53.89% | 29.20% | 34.86% | 28.74% | 18.00% | 18.48% | 15,360 B | 1.74 GB |
| **Dim Split (`30×`)** | 90.00% | 95.50% | 53.83% | 29.21% | 34.86% | 28.74% | 17.93% | 18.42% | 21,760 B | 1.74 GB |
| **Dim Split (`50×`)** | 91.24% | 95.96% | 54.00% | 29.20% | 34.89% | 28.73% | 17.90% | 18.40% | 34,560 B | 1.74 GB |
| **Dim Split (`100×`)** | 92.61% | 96.33% | **54.04%** | **29.24%** | **34.93%** | **28.77%** | **17.94%** | **18.45%** | 66,560 B | 1.74 GB |

### 6.2 Strong Scaling (`W = 1 Direct, 1 TCP, 2, 4, 8`, Round 1 `B = 1`)

Speedup is computed against the **coordinator-free `W = 1 Direct`** single-machine baseline (`Doc: 1324.9 ms`, `IVF: 88.26 ms`, `Dim: 89.00 ms`).

| Workers | **Doc Split** *(p50 / p95 ms · speedup)* | **Dist. IVF** *(p50 / p95 ms · speedup · $\rho$)* | **Dim Split `15×`** *(p50 / p95 ms · speedup · $\rho$)* |
|---|---|---|---|
| **1 (Direct, no coord)** | `1324.9` / `1925.4` · `1.00×` | `88.26` / `100.31` · `1.00×` · `1.00` | `89.00` / `98.67` · `1.00×` · `1.00` |
| **1 (TCP, w/ coord)** | `1407.2` / `1501.8` · `0.94×` | `98.44` / `186.47` · `0.90×` · `1.00` | `90.56` / `100.06` · `0.98×` · `1.00` |
| **2 (TCP)** | `667.7` / `1313.7` · `1.98×` | `49.55` / `73.53` · `1.78×` · `1.11` | `47.89` / `54.71` · `1.86×` · `1.00` |
| **4 (TCP)** | `360.8` / `645.2` · `3.67×` | `35.53` / `53.25` · `2.48×` · `1.27` | `26.69` / `30.06` · `3.33×` · `1.00` |
| **8 (TCP)** | `180.9` / `270.4` · **`7.32×`** | `20.15` / `29.31` · `4.38×` · `1.54` | **`16.69` / `21.13`** · **`5.33×`** · **`1.00`** |

- **ABBA drift check (`512q`, Pass B):** `Dim Split 16.4×` achieved **`16.27 ms` p50 / `20.40 ms` p95** vs `Dist. IVF` **`18.80 ms` p50 / `26.47 ms` p95** ([drift.jsonl](results/gcp-scaling/drift.jsonl)).

### 6.3 Dynamic Partial-Quorum / Straggler-Drop (`--quorum 7/8` & `6/8`, Round 2 `B = 1`, 1,000q)

Coordinator merges immediately upon the fastest `Q` replies on each query, dropping the slowest `W - Q` live stragglers ([ivf_quorum.jsonl](results/gcp-round2/ivf_quorum.jsonl), [dim_quorum.jsonl](results/gcp-round2/dim_quorum.jsonl), [doc_quorum.jsonl](results/gcp-round2/doc_quorum.jsonl)):

| Method | Quorum | p50 (ms) | p95 (ms) | **p99 (ms)** | Ovl@10 | **R@10** | **MRR@10** | **nDCG@10** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Dist. IVF** | 8/8 *(all)* | 18.61 | 25.84 | 30.41 | 96.1% | 54.3% | 29.3% | 35.1% |
| **Dist. IVF** | 7/8 *(drop 1)* | 16.00 | 20.16 | 22.84 | 80.1% | 46.8% | 26.0% | 30.8% |
| **Dist. IVF** | 6/8 *(drop 2)* | 14.00 | 16.75 | 18.06 | 63.5% | 37.6% | 20.7% | 24.5% |
| **Dim Split (`15×`)** | 8/8 *(all)* | 17.29 | 25.85 | 35.14 | 87.9% | 53.6% | 29.1% | 34.7% |
| **Dim Split (`15×`)** | 7/8 *(drop 1)* | 16.67 | 21.43 | **25.25** `(-28%)` | 83.7% | **54.2%** | **30.0%** | **35.6%** |
| **Dim Split (`15×`)** | 6/8 *(drop 2)* | **15.65** | **17.15** | **17.83** **`(-49%)`** | 80.0% | **53.4%** | **29.4%** | **34.9%** |
| **Dim Split (`100×`)** | 8/8 *(all)* | 22.52 | 32.27 | 45.13 | 92.6% | 54.0% | 29.2% | 34.9% |
| **Dim Split (`100×`)** | 7/8 *(drop 1)* | 19.05 | 22.06 | **23.61** **`(-48%)`** | 86.9% | **53.8%** | **30.0%** | **35.4%** |
| **Dim Split (`100×`)** | 6/8 *(drop 2)* | 17.87 | 20.00 | **21.39** **`(-53%)`** | 83.0% | **53.4%** | **29.7%** | **35.2%** |

**Straggler–relevance anti-correlation vs. independence:** In whole-list IVF, the slowest worker is positively correlated with holding the most probed clusters (hence the most relevant documents), so dropping the 1 slowest worker (`7/8`) hurts **worse than random failure** (`80.1%` vs `85.2%` Ovl@10; `6/8` drops to `63.5%` vs `73.3%`). In Dim Split, every worker scans identical rows, so stragglers are pure transient cloud jitter uncorrelated with relevance—cutting p99 by **48–53%** with negligible loss in `R@10` / `MRR@10`.

### 6.4 Full 3,490-Query Worker Failure Sweep (`W = 8`, Zero Replication)

Identical dropped worker indices `0..f-1` across all 3,490 queries ([doc_fault_full.jsonl](results/gcp-round2/doc_fault_full.jsonl), [ivf_fault_full.jsonl](results/gcp-round2/ivf_fault_full.jsonl), [dim_fault_full.jsonl](results/gcp-round2/dim_fault_full.jsonl)):

| Failed ($f$) | Alive | **Doc Split** *(Ovl10 / R@10 / MRR@10)* | **Dist. IVF** *(Ovl10 / R@10 / MRR@10)* | **Dim `15×`** *(Ovl10 / R@10 / MRR@10)* | **Dim `100×`** *(Ovl10 / R@10 / MRR@10)* |
|---:|---:|---:|---:|---:|---:|
| **0** | 8/8 | 100.0 / 56.5 / 30.2% | 96.1 / 54.3 / 29.3% | 87.9 / 53.6 / 29.1% | 92.6 / 54.0 / 29.2% |
| **1** | 7/8 | 87.2 / 50.6 / 27.5% | 85.2 / 48.3 / 26.3% | 83.7 / 53.1 / 28.8% | **86.9 / 53.7 / 29.0%** |
| **2** | 6/8 | 74.2 / 44.5 / 24.5% | 73.3 / 42.5 / 23.2% | 80.6 / 53.0 / 28.6% | **83.3 / 53.2 / 28.9%** |
| **4** *(50%)* | 4/8 | 48.7 / 29.1 / 16.6% | 49.4 / 30.0 / 16.9% | 72.9 / 51.7 / 27.7% | **75.4 / 52.4 / 27.9%** |
| **6** | 2/8 | 23.4 / 15.4 / 9.0% | 24.8 / 15.1 / 9.0% | 60.1 / 47.8 / 25.6% | **62.0 / 48.4 / 25.7%** |
| **7** *(1 left)* | 1/8 | 12.9 / 9.1 / 5.2% | 12.7 / 8.3 / 5.1% | **43.8 / 40.6 / 21.4%** | **43.8 / 40.6 / 21.4%** |

### 6.5 Batch Query Ablation (`B = 1, 8, 32, 64`, `W = 8`, 3,490q)

Cluster-grouped / cache-blocked batch kernels over a single TCP round-trip per batch ([doc_batch.jsonl](results/gcp-round2/doc_batch.jsonl), [ivf_batch.jsonl](results/gcp-round2/ivf_batch.jsonl), [dim_batch.jsonl](results/gcp-round2/dim_batch.jsonl)):

| Batch ($B$) | **Doc Split** *(QPS · ms/q)* | **Dist. IVF** *(QPS · ms/q · $\rho$)* | **Dim `15×`** *(QPS · ms/q · $\rho$)* | **Dim `100×`** *(QPS · ms/q · $\rho$)* |
|---:|---:|---:|---:|---:|
| **1** *(online)* | `4.2` · `236.5 ms` | `52.0` · `18.61 ms` · `1.54` | **`54.6`** · **`17.29 ms`** · `1.00` | `42.2` · `22.52 ms` · `1.00` |
| **8** | `10.4` · `95.0 ms` | `82.5` · `11.89 ms` · `1.19` | `52.8` · `18.08 ms` · `1.00` | `48.1` · `20.03 ms` · `1.00` |
| **32** | `11.0` · `90.1 ms` | `117.1` · `8.40 ms` · `1.10` | `64.8` · `15.36 ms` · `1.00` | `54.9` · `16.61 ms` · `1.00` |
| **64** *(offline)* | `11.3` · `88.1 ms` | **`142.9`** · **`6.88 ms`** · **`1.08`** | `71.1` · `13.69 ms` · `1.00` | `63.6` · `15.68 ms` · `1.00` |

Batching highlights a crisp regime boundary: for **interactive single-query serving (`B = 1`)**, Dim Split wins on latency, p99 tail, and fault resilience; for **high-latency offline batch processing (`B = 32–64`, `439 ms` batch wall time)**, batching averages out IVF's per-query imbalance (`ρ: 1.54 → 1.08`) and lets workers reuse hot clusters in cache, giving Dist. IVF **2.0×** higher batch throughput (`142.9` vs `71.1 QPS`), while still remaining vulnerable to node failure.

---

## 7. Reproducing the Zero-Header Cloud Engine

```bash
# 1. Pack the frozen spherical IVF index into one list-ordered binary corpus
cargo build --release --locked
target/release/distrag dim-study cloud-pack artifacts/spherical-packed

# 2. Launch workers (example: Dim Split W=8 on worker rank 0..7)
target/release/distrag dim-study cloud-worker \
  artifacts/spherical-packed dim 8 0 0.0.0.0:9001

# 3. Run benchmark from coordinator (supports --batch B, --quorum Q, --drop 0,1,2,3, --profile, --net-probe)
target/release/distrag dim-study cloud-bench \
  artifacts/spherical-packed dim 8 --probes 64 --limit 150 --batch 1 --quorum 7 --queries 3490 \
  10.83.0.11:9001 10.83.0.12:9001 ... 10.83.0.18:9001
```
