# Scaling laws for one-round distributed retrieval

**Equal coordinate work and candidate survival are two distinct properties of dimension splitting.** Every worker scores the same routed documents on an equal number of coordinates. Several workers can independently return the same document ID. The first property follows from the layout. The second depends on the observed distribution of returned IDs and the local candidate limit.

The [numerical checks](results/dim-study/spherical-global/scaling.md) use the existing spherical IVF index, FP32 queries and scores, uint32 IDs, and one request and response per active worker. Dimension splitting uses the fixed rotation, squared Euclidean block scores and the distance-censored estimator. There is no replication, parity, compression or second round. The analysis concerns query serving with the index already built.

## 1. Workload

| Symbol | Meaning | Current value |
|---|---|---:|
| $N$ | Documents | 8,841,823 |
| $D$ | Coordinates per embedding | 384 |
| $W$ | Provisioned workers, dividing $D$ | 8 |
| $C$ | Global IVF lists | 1,024 |
| $p$ | Lists probed per query | 64 |
| $S$ | Number of documents in the selected lists | 557,083 mean |
| $A$ | Active worker count for a given placement | 7.99914 mean for whole-list IVF |
| $k$ | Final results | 10 |
| $L$ | Candidates returned by each dimension worker | 150 |
| $U$ | Distinct IDs in the dimension replies | 866.18 mean at $L=150$ |

For list sizes $n_j$ and a query's selected list set $J$, the exact scan size is

$$
S=\sum_{j\in J} n_j,\qquad
\mathbb E[S]=\sum_{j=1}^{C} n_j\Pr(j\in J).
$$

Equal list sizes give $S=Np/C$. The same expression holds in expectation under uniform list inclusion. Here it predicts 552,614 rows. The measured mean is 557,083. Hot and disproportionately large lists can change both the mean and the tail.

At fixed $C,p$, balanced scan size grows linearly with $N$. With $C$ proportional to $\sqrt{N}$ and fixed $p$, it grows as $\sqrt{N}$. If $p/C$ stays fixed, the balanced scan fraction stays fixed. Raising $C$ and $p$ eightfold together leaves the balanced scan size unchanged and multiplies the route-ID payload and flat centroid comparisons by eight. Retrieval quality can still change.

## 2. Parallel work and load balance

Let $s_w$ count full documents assigned to worker $w$ for this query. The table counts embedding coordinates processed in the scan. Local top-list selection, query routing and merging are separate costs.

| Layout | Worker coordinate work | Cluster total | Largest worker |
|---|---:|---:|---:|
| Exhaustive document shards | $\approx ND/W$ | $ND$ | $D\lceil N/W\rceil$ |
| Whole-list IVF, including LPT | $Ds_w$ | $DS$ | $D\max_w s_w$ |
| Striped IVF | $Ds_w$ | $DS$ | $\le D(S/W+p)$ |
| Dimension split | $SD/W$ | $DS$ | $SD/W$ |

Whole-list LPT balances stored list sizes. The selected subset can concentrate on a few workers. Striped IVF distributes each selected list in chunks differing by at most one row across workers, giving the additive $p$ bound. Dimension splitting visits all $S$ rows at each worker with $D/W$ coordinates per row. A hot list raises their work together.

Define the single-query load ratio as $\rho=W\max_w s_w/S$ for full-vector IVF. For dimension splitting use the same ratio on coordinate counts, giving $\rho=1$. Over the 3,490 queries the ratio of mean peak to mean per-worker work is **1.542 for LPT, 1.0004 for striped IVF and 1 for dimension splitting**. Striped IVF is already close to perfectly balanced on this workload. Exhaustive document sharding also balances full scans even if one document is repeatedly retrieved.

The dimension worker still selects among $S$ scores, versus roughly $S/W$ per striped worker. A linear selection pass followed by sorting the retained prefix costs $O(S+L\log L)$ per dimension worker. The coordinate term falls as $1/W$ at fixed $S,D$. Selection, ID access and per-row overhead can limit speedup. Under weak scaling with $N/W$ and $p/C$ fixed, coordinate work per worker stays roughly constant while the dimension worker's row count grows with $W$. These statements assume equal nonempty blocks and $W\le D$.

## 3. Network traffic and the oversampling budget

Every active worker incurs 40 request header bytes and 12 reply header bytes. A coordinate or list ID costs 4 bytes. A candidate costs 8 bytes. The tables assume each active worker can fill its reply. For shorter replies replace the candidate count by the actual number sent. Local document top $k$ is taken once over all lists on that worker. Each selected list in whole-list IVF travels only to its owner.

| Layout | Coordinator sends, bytes/query | Coordinator receives, bytes/query |
|---|---:|---:|
| Exhaustive document shards | $W(40+4D)$ | $W(12+8k)$ |
| Whole-list IVF | $A(40+4D)+4p$ | $A(12+8k)$ |
| Striped IVF, all workers active | $W(40+4D+4p)$ | $W(12+8k)$ |
| Dimension split | $4D+W(40+4p)$ | $W(12+8L)$ |

The dimension-split total is

$$
B_{\mathrm{dim}}=4D+W(52+4p+8L).
$$

At $W=8,L=150$, the coordinator sends **3,904 B** and receives **9,696 B**. With all eight whole-list owners active it sends **12,864 B** and receives **736 B**. Both sum to **13,600 B**, although the inbound loads differ by a factor of 13.17. Actual mean whole-list traffic is **13,598.6 B** because three of the 27,920 worker-query pairs are inactive. These are summed application payloads. Parallel transfers can overlap in time. Their bytes still count toward the coordinator's directional bandwidth limits.

For a total byte cap $B$, a common prefix length must obey

$$
L\le\left\lfloor\frac{B-4D-W(52+4p)}{8W}\right\rfloor.
$$

If this is negative the fixed request and header cost alone exceeds the cap. For a cap on replies alone use $\lfloor(B_{\rm in}-12W)/(8W)\rfloor$. With a per-query total equal to whole-list IVF and all owners active, the real-valued break-even length simplifies to

$$
L_* = k + \frac{W-1}{2W}(D-p).
$$

At 2, 4 and 8 workers this yields 90, 130 and 150 candidates respectively. **15× is specific to this workload.** Matching the observed mean IVF cost strictly would allow 149 whole candidates per worker. At the rounded 13,600 B cap, 150 fit. With fewer active owners, substitute $B=A(52+4D+8k)+4p$ into the general formula. Matching all-active IVF replies alone permits $L=k$.

Each additional candidate per dimension worker costs $8W$ bytes per query. Each additional probe costs $4W$ route bytes for striped or dimension layouts and 4 for whole-list placement, plus any change in active workers. Raising $L$ preserves scan size. Raising $p$ generally grows it. For a batch of $b$ independent queries with the same per-query framing, add the $b$ payloads. A protocol that shares headers across a batch requires a separate accounting.

## 4. Memory and coordinator work

All three distributed layouts store $4ND$ embedding bytes in aggregate, about 13.58 GB here, or 1.70 GB per worker under equal partitioning. Whole-list placement can vary around the mean. These figures exclude index structures, allocator overhead and cached norms.

- With explicit uint32 IDs per local row, document sharding stores $4N$ ID bytes in aggregate. Dimension splitting stores $4NW$ because every worker owns a slice of every document. Shared row order can make IDs implicit. A cached FP32 block norm adds another $4NW$ bytes if materialized.
- IVF routing stores $4CD$ centroid bytes plus list sizes and placement data. A flat routing pass evaluates $CD$ coordinate products per query before list selection. The fixed permutation and bounded passes of Givens rotations use $O(D)$ transform work. The current distance-censored estimator requires no coordinator table indexed by document.
- Full-vector merging processes up to $Ak$ returned hits. A heap of size $k$ takes $O(Ak\log k)$ time. For dimension splitting, $L\le U\le\min(S,WL)$ and there are $WU-WL$ missing scores before pruning. At 15× the 1,200 replies contain 866.18 distinct IDs and 5,729.45 missing scores on average.
- The replay groups replies by ID with a balanced tree in $O(WL\log U)$ time and stores up to $O(WU)$ score slots. With $I$ bounded iterations of the shared-shift estimator, scoring all candidates takes $O(IWU)$ and a top-$k$ heap would cost $O(U\log k)$. The current small sorted result list uses $O(Uk)$. With nearly disjoint prefixes, dense estimation can grow as $O(IW^2L)$. The optional complete-score cutoff can reduce the number of candidates requiring estimation.

The scan and coordinator have different scaling limits. More workers can reduce the largest coordinate scan while increasing traffic and coordinator work. Neither application bytes nor operation counts alone determine latency.

## 5. Candidate survival under worker failure

For each exhaustive top-$k$ document, let $m$ be the number of distinct workers returning it before failure. Let $h_m$ be its frequency over all $Qk$ query-document pairs, including $m=0$. Freeze routing and responses, then lose a uniformly random set of exactly $f$ workers. A document disappears when all $m$ of its senders are lost. Therefore

$$
\Pr(\text{lost}\mid m,f)=\frac{\binom{f}{m}}{\binom{W}{m}},\qquad
\mathbb E[\mathrm{Coverage@}k\mid f]
=1-\sum_{m=0}^W h_m\frac{\binom{f}{m}}{\binom{W}{m}}.
$$

Here $\binom{f}{m}=0$ for $m>f$. A document with $m>f$ survives **any** such failure set. For independent failures with probability $r$ per worker the expected coverage is $1-\sum_m h_m r^m$. Neither expression assumes independent candidate selection. Single-owner documents have $m\in\{0,1\}$, giving healthy coverage times $1-f/W$ under uniform failures.

For one lost worker only single-sender IDs can disappear from the healthy union. At $L=150$ there are 383 such IDs out of 34,900 reference positions. The expected drop is $383/(8\times34{,}900)$, or **0.137 percentage points**. We replayed all 256 failure subsets and checked the formula for each failure count and four prefix lengths. Mean coverage at $L=150$ moves from **95.88%** healthy to **95.74%** after one failure and **94.49%** after four.

Each missing worker also removes $1/W$ of the coordinates of every document. A failed worker provides no cutoff. The survival calculation gives an upper limit on achievable overlap for a ranker restricted to the received union. It gives no guarantee about final overlap, labeled recall or exact score recovery. Correlated or targeted failures require their own subset weights.

## 6. Retrieval quality and reproducibility

For a fixed query and route, larger prefixes can only enlarge the candidate union. Consequently coverage is nondecreasing in $L$ and bounds overlap from above. The order of estimated totals can change as new parts arrive, so overlap and labeled recall need not be monotone. At $L=150$, coverage is 95.88%, overlap is 87.86% and human-labeled recall is 53.64%. The [fixed-prefix rows](results/dim-study/spherical-global/geometry-score.jsonl) establish these values at eight workers. They do not establish a power law for quality as $W$ changes.

Run from the repository root after preparing the rotation replay, exhaustive reference and study results described in [DIM_STUDY.md](DIM_STUDY.md).

```bash
.venv/bin/python scripts/dim-scaling.py > results/dim-study/spherical-global/scaling.md
```

The script checks [baseline loads](results/dim-study/spherical-global/baselines.jsonl), [uint32 traffic](results/dim-study/spherical-global/fair-replies.jsonl), [candidate counts](results/dim-study/spherical-global/geometry-score.jsonl) and the [missing-score audit](results/dim-study/spherical-global/projection-study.jsonl). It reads the saved worker prefixes and reference IDs to enumerate failure masks without issuing new searches.
