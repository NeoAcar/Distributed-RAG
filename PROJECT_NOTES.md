# Distributed IVF for RAG

## Current state · 17 December 2026

The course deadline is December 22. See [README](README.md), [interactive results](REPORT.html), [presentation](SLIDES.html) and [guide](PROJECT_GUIDE.html).

- Two Spark workers audited 8,841,823 MS MARCO passages. The 100,000-passage cloud sample retains every positive label. One and two executors built separate indexes, then we froze the second index for serving.
- The Google Compute Engine study used the Python reference on one, two, four and eight workers. All 10,240 comparisons with direct search matched the ordered IDs and rows scanned. At 64 probes direct search beat the remote paths. In exhaustive search eight workers were fastest.
- Rust is now the primary serving implementation. Direct and loopback TCP results matched across one, two, four and eight workers using a 1,048,576-row prefix. This pilot is independent of the preliminary report from the RTX 4070.
- The local implementation includes a CPU-only two-worker Rust RAG demo. The original proposal and the guide discuss HNSW. The current study focuses on IVF-Flat and exact baselines.
- **Full-corpus cloud run complete (17 Dec, run ivfrun17).** 1 e2-standard-8 coordinator + 8 e2-highmem-2 workers. Results are in results/full-cloud: Spark fit (first + isolated repeat) and assignment for local/2/4/8, search sweeps for direct and lpt1/2/4/8, and the placement ablation (lpt8, roundrobin8, contiguous8, each with a reverse-order `8b` pass). Isolated fit speedup at 8 workers was 3.14×, and assignment speedup 5.53×. Pass B was 61–94% slower on every exhaustive layout, which is run-order drift. Compare ablation policies only within a pass. REPORT/SLIDES (HTML+PDF) and dist/distributed-ivf-rag.zip were regenerated from these files.
- All ivfrun17 VMs, disks, firewalls, the subnet and the network were deleted, and the `check` helper confirmed nothing remains. There are no live workers. Earlier labs also expired.
- The laptop GPU pass stopped at 179 complete blocks, 5,865,472 rows. The cache remains on disk. CPU is the default. The separate data/paired folder contains a complete 100,000-row sample and some larger-cut shards. Never treat the larger cuts as complete without checking their row counts.
- Rust completed the remaining 2,976,351 rows through OpenRouter. Across 2,560 overlapping passages, the minimum cosine similarity to the local MiniLM vectors was 0.99999936. The [verification record](results/openrouter-backfill.json) covers all 270 blocks. API responses recorded approximately $1.12 in charges.
- The full-corpus builder streams blocks, trains centroids on a sample and stores block-local row positions. The [index](results/rust-full/build.json) adds 19.83 MB alongside the existing vectors. After a WSL interruption the cache matched the original SHA-256. The streaming build peaked at 251,728 KiB of resident memory on this machine.
- The compact index implements strategy A. Each worker owns a disjoint subset of blocks, so one centroid can have rows on every worker. The full-corpus study measures batch retrieval. The cloud experiment uses whole-list placement and measures individual requests.

## Optional next experiment

Run identical Rust binaries on separate hosts and compare at the same worker counts and probe settings. Repeat the 100,000-row cloud test with more queries and randomized trial order before attributing differences to a particular implementation. The one-executor build had a short overlap with CPU encoding. Re-run construction without competing jobs for a cleaner speedup estimate.

## Ideas to revisit after the course baseline

- Compare strategy A with whole-list placement on identical data and hardware. C mixes whole, split and replicated lists.
- Explore placement using existing data locality, list sizes and which lists queries probe together. Compare build traffic with serving costs.
- Investigate adaptive probing, routing, load imbalance and slow workers. Check prior work before claiming novelty.
- R9. Explore exact pruning using the distance to the current kth result and the part of the query ball that intersects unsearched Voronoi cells. For ordinary Euclidean distance and a list centered at c with covering radius R, skip it if d(q,c) - R exceeds the current kth distance. Exact results require scanning or safely ruling out every remaining list.
- R10. Store each vector's distance to its centroid at build time. Test whether isolating outliers in separately searchable lists or giving them new centroids tightens bounds enough to justify the extra work. Compare vectors skipped, routing cost and latency. Keep all outliers searchable.
