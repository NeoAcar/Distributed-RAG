# Distributed IVF for RAG

## Where to resume

We've covered the search algorithms, whole-list ownership, Databricks' architecture and the fixed-latency experiment. The roadmap is in PROJECT_GUIDE.md and PROJECT_GUIDE.html. Start with shared inputs and a local exact reference. Reproduce the existing pilot when the implementation arrives. The laptop has an RTX 3050 Ti. The RTX 4070 belongs to the reported pilot.

The submission deadline is confirmed for December 22, 2026. Work at the user's pace without a daily schedule. Prioritize a working course project. Novelty is optional and the proposal is flexible.

## Current design

- Use Spark MLlib for distributed KMeans, then assign passages and build the inverted lists across workers. Skip KMeans internals unless needed for debugging.
- Start with Architecture B. Each list has one serving owner. A tentative baseline assigns the largest lists first to the least loaded worker by vector count. Spark partitioning alone does not ensure physical serving placement.
- The coordinator selects nprobe lists globally and groups their IDs by owner. Each contacted worker scans the requested lists and returns its local top k IDs and scores. Merge using consistent tie-breaking. Distributed exact search scans every shard as a control.
- Benchmark local exact, distributed exact, local IVF-Flat and distributed IVF-Flat. Keep FAISS Flat and IVF-Flat references. Defer HNSW. Test 1, 2, 4 and 8 workers plus a coordinator on separate Google Cloud VMs as quota allows. Prefer at least four workers, with two as the fallback. Reassign all rows or lists for each worker count.
- Sweep nprobe and corpus size to find when distributed search overtakes local search. Compare quality at equal latency budgets and latency at equal quality. Track how many candidates each worker scans.
- Read bdproposal.tex and progress_report_revised.pdf. The report describes a single-machine pilot with about 1M passages. The user has code elsewhere. No implementation or results have been verified here.

## Ideas to revisit after the course baseline

- A keeps fragments of each list on different workers to avoid a global vector shuffle. C mixes whole, split and replicated lists.
- Explore placement using existing data locality, list sizes and which lists queries probe together. Compare build traffic with serving costs.
- Investigate adaptive probing, routing, load imbalance and slow workers. Check prior work before claiming novelty.
- R9. Explore exact pruning using the distance to the current kth result and the part of the query ball that intersects unsearched Voronoi cells. For ordinary Euclidean distance and a list centered at c with covering radius R, skip it if d(q,c) - R exceeds the current kth distance. Exact results require scanning or safely ruling out every remaining list.
- R10. Store each vector's distance to its centroid at build time. Test whether isolating outliers in separately searchable lists or giving them new centroids tightens bounds enough to justify the extra work. Compare vectors skipped, routing cost and latency. Keep all outliers searchable.
