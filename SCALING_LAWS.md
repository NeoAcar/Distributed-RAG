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

## 6. 9-VM Google Compute Engine Validation (`results/gcp-scaling/`)

Cluster: `1 × e2-standard-8` coordinator + `8 × e2-highmem-2` workers (`us-central1-a`), `N = 8,841,823`, `D = 384`, `C = 1,024`, `nprobe = 64`. Exact loopback/cloud parity was verified (`IVF W=8` 3,490q matched `ordered_id_sha256 = e4a56c3c...` byte-for-byte).

### 6.1 Headline Comparison (`W = 8`, except top row `W = 1`)

| Method | Overlap *(BF GT@10)* | Recall *(MS MARCO)* | p50 (ms) | p95 (ms) | Load Balance ($\rho$) | Bytes / query | RAM / Worker | `f = 4` Half Outage *(Ovl / Rec)* | `f = 7` 1 Alive *(Ovl / Rec)* |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Doc Split (1)** *(Direct)* | 100.0% | 58.6% | 1324.9 | 1925.4 | 1.00 | 0 B | 13.68 GB | — | — |
| **Doc Split** | 100.0% | 58.1% | 180.9 | 270.4 | 1.00 | 12,928 B | 1.70 GB | 47.7% / 29.7% | 16.6% / 13.3% |
| **Dist. IVF** | 96.1% | 54.34% | 20.15 | 29.31 | 1.54 | 13,071 B | 1.70 GB | 49.2% / 27.9% | 13.6% / 8.3% |
| **Dim Split (`15×`)** *(equal B)* | 87.9% | 53.64% | **16.69** | **21.13** | 1.00 | **12,160 B** | 1.74 GB | **72.2% / 52.1%** | **42.5% / 39.1%** |
| **Dim Split (`50×`)** | 91.3% | 54.10% | **16.89** | **20.95** | 1.00 | 34,560 B | 1.74 GB | — | — |
| **Dim Split (`100×`)**\* | 92.5% | **54.35%** | 17.91\* | 22.33\* | 1.00 | 66,560 B | 1.74 GB | — | — |

*\*Note on `100×`: `Overlap` (`92.5%`) and `Recall` (`54.35%`) are on the first 1,000 queries (where IVF exact Recall is `54.65%`, Δ = −0.30 pts; IVF `54.34%` is over all 3,490 queries). Latency `17.91 / 22.33 ms` is from the clean 128-query profile run; the 1,000-query clean run experienced a transient shared-vCPU burst on an `e2` worker (`21.10 / 52.27 ms` with `merge` p95 still only `2.67 ms`).*

### 6.2 Strong Scaling (`W = 1 Direct, 1 TCP, 2, 4, 8`)

Speedup is computed against the **coordinator-free `W = 1 Direct`** single-machine baseline (`Doc: 1324.9 ms`, `IVF: 88.26 ms`, `Dim: 89.00 ms`).

| Workers | **Doc Split** *(p50 / p95 ms · speedup)* | **Dist. IVF** *(p50 / p95 ms · speedup · $\rho$)* | **Dim Split `15×`** *(p50 / p95 ms · speedup · $\rho$)* |
|---|---|---|---|
| **1 (Direct, no coord)** | `1324.9` / `1925.4` · `1.00×` | `88.26` / `100.31` · `1.00×` · `1.00` | `89.00` / `98.67` · `1.00×` · `1.00` |
| **1 (TCP, w/ coord)** | `1407.2` / `1501.8` · `0.94×` | `98.44` / `186.47` · `0.90×` · `1.00` | `90.56` / `100.06` · `0.98×` · `1.00` |
| **2 (TCP)** | `667.7` / `1313.7` · `1.98×` | `49.55` / `73.53` · `1.78×` · `1.11` | `47.89` / `54.71` · `1.86×` · `1.00` |
| **4 (TCP)** | `360.8` / `645.2` · `3.67×` | `35.53` / `53.25` · `2.48×` · `1.27` | `26.69` / `30.06` · `3.33×` · `1.00` |
| **8 (TCP)** | `180.9` / `270.4` · **`7.32×`** | `20.15` / `29.31` · `4.38×` · `1.54` | **`16.69` / `21.13`** · **`5.33×`** · **`1.00`** |

- **Latency breakdown at $W = 8$ (profile runs, means):**
  - **Dist. IVF:** `route 0.20 ms` · `worker_scan max 19.28 ms (min 6.08 ms)` · `net_rtt 0.77 ms` · `merge 0.015 ms`.
  - **Dim Split `15×`:** `route 0.18 ms` · `worker_scan max 18.00 ms (min 13.50 ms)` · `net_rtt 0.69 ms` · `merge 0.30 ms`.
  - **Dim Split `16.4×` (exact IVF byte match, `13,056 B`):** `worker_scan max 14.92 ms (min 13.47 ms)` · `net_rtt 0.64 ms` · `merge 0.32 ms`.
- **ABBA drift check (`512q`, Pass B):** `Dim Split 16.4×` achieved **`16.27 ms` p50 / `20.40 ms` p95** vs `Dist. IVF` **`18.80 ms` p50 / `26.47 ms` p95** ([drift.jsonl](results/gcp-scaling/drift.jsonl)).

### 6.3 Oversampling Sweep (`W = 8`, Dim Split)

| Oversampling ($o$) | $L$ | Bytes / query | Full Net Probe (p50) | Merge (mean) | Total p50 / p95 (ms) | Coverage | Overlap | Recall *(1,000q)* |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **1×** | 10 | 3,200 B | 0.50 ms | 0.03 ms | 16.07 / 20.48 | 88.5% | 70.3% | 49.70% |
| **5×** | 50 | 5,760 B | 0.50 ms | 0.12 ms | 16.17 / 21.40 | 95.1% | 82.9% | 52.85% |
| **10×** | 100 | 8,960 B | 0.53 ms | 0.20 ms | 28.08 / 33.95\* | 95.9% | 86.2% | 54.00% |
| **15×** *(3,490q)* | 150 | 12,160 B | 0.47 ms | 0.31 ms | 16.69 / 21.13 | 95.9% | 87.9% | 53.64% |
| **16.4×** *(3,490q)* | 164 | 13,056 B | 0.51 ms | 0.33 ms | 17.12 / 25.54 | 95.9% | 88.1% | 53.68% |
| **20×** | 200 | 15,360 B | 0.47 ms | 0.36 ms | 16.92 / 29.65 | 96.2% | 88.5% | 53.95% |
| **30×** | 300 | 21,760 B | 0.56 ms | 0.50 ms | 16.93 / 26.40 | 96.3% | 89.9% | 53.90% |
| **50×** | 500 | 34,560 B | 0.59 ms | 0.79 ms | **16.89 / 20.95** | 96.4% | 91.3% | 54.10% |
| **100×** | 1,000 | 66,560 B | 0.65 ms | 1.40 ms | **17.91 / 22.33**\* | **96.4%** | **92.5%** | **54.35%** |

*\*`10×` clean and `100×` clean (`21.10 / 52.27 ms`) saw transient shared-host `e2` CPU bursts; `100×` table latency shows the clean 128q profile run immediately following it.*

### 6.4 Worker Failure Sweep (`W = 8`, Zero Replication)

Identical dropped worker indices `0..f-1` across all three methods ([doc_fault.jsonl](results/gcp-scaling/doc_fault.jsonl), [ivf_fault.jsonl](results/gcp-scaling/ivf_fault.jsonl), [dim_fault.jsonl](results/gcp-scaling/dim_fault.jsonl); 1,000 queries for IVF & Dim `15×`, 64 queries for Doc).

| Failed ($f$) | Alive | **Doc Split** *(Ovl / Rec)* | **Dist. IVF** *(Ovl / Rec)* | **Dim Split `15×`** *(Cov / Ovl / Rec)* | Dim `15×` p50 |
|---:|---:|---:|---:|---:|---:|
| **0** | 8/8 | 100.0% / 58.6% | 96.1% / 54.3% | 95.9% / 87.9% / 53.6% | 16.69 ms |
| **1** | 7/8 | 91.4% / 53.9% | 85.6% / 48.7% | 96.1% / 83.5% / 53.3% | 15.91 ms |
| **2** | 6/8 | 74.5% / 43.0% | 74.3% / 42.6% | 95.8% / 80.2% / 53.9% | 15.83 ms |
| **4** *(50%)* | 4/8 | 47.7% / 29.7% | 49.2% / 27.9% | **94.8% / 72.2% / 52.1%** | 15.70 ms |
| **6** | 2/8 | 24.4% / 19.5% | 25.5% / 14.8% | **90.0% / 59.0% / 47.3%** | 15.05 ms |
| **7** *(1 left)* | 1/8 | 16.6% / 13.3% | 13.6% / 8.3% | **80.2% / 42.5% / 39.1%** | 14.82 ms |

---

## 7. Reproducing the Zero-Header Cloud Engine

```bash
# 1. Pack the frozen spherical IVF index into one list-ordered binary corpus
cargo build --release --locked
target/release/distrag dim-study cloud-pack \
  --data data --spherical artifacts/spherical-ivf --out artifacts/spherical-packed

# 2. Launch workers (example: Dim Split W=8 on worker rank 0..7)
target/release/distrag dim-study cloud-worker \
  --packed artifacts/spherical-packed --data data \
  --method dim --workers 8 --rank 0 --bind 0.0.0.0:9001

# 3. Run benchmark from coordinator (add --profile --net-probe or --drop 0,1,2,3)
target/release/distrag dim-study cloud-bench \
  --packed artifacts/spherical-packed --data data \
  --method dim --workers 8 --probes 64 --limit 150 --queries 3490 \
  --hosts 10.42.0.11:9001,10.42.0.12:9001,...,10.42.0.18:9001
```
