"""Check fixed candidate sets and summarize independently fitted worker clusters."""
import json
from pathlib import Path
from statistics import mean

root = Path("results/dim-study")
previous = {(r["layout"], r["limit"]): r for line in (root / "retrieval-all.jsonl").read_text().splitlines() if (r := json.loads(line))}
rows = []
for k in (1024, 256):
    run = [json.loads(line) for line in (root / f"local-kmeans-{k}.jsonl").read_text().splitlines()]
    assert len(run) == 80
    assert len({(r["layout"],r["limit"],r["method"]) for r in run}) == 80
    for r in run:
        assert r["local_k"] == k and r["queries"] == 3490 and r["workers"] == 8 and r["probes"] == 64
        old = previous[r["layout"], r["limit"]]
        assert r["coverage"] == old["coverage"]
        if r["method"] == "cutoff":
            for metric in ("overlap", "recall"):
                assert r[metric] == old[metric]
    rows.extend(run)

print("# Independent worker K-means\n")
print("Eight worker-local models per layout, trained independently on the existing 131,072-document sample and assigned across all 8,841,823 documents. The same 3,490 queries, 64 global IVF probes, and candidate lists as the previous run. No query training.\n")
print("| Layout | Local K | Mean NMI | Mean ARI | Nonempty global/local intersections |")
print("|---|---:|---:|---:|---:|")
for r in rows:
    if r["method"] == "cutoff" and r["limit"] == 10:
        print(f"| {r['layout']} | {r['local_k']} | {mean(r['nmi']):.4f} | {mean(r['ari']):.4f} | {r['nonempty_intersections']:,} |")

for k in (1024,256):
    for layout in ("contiguous","rotation"):
        print(f"\n## K={k}, {layout}\n")
        print("| L | Method | Coverage % | Overlap % | Recall % | Δ overlap (pp) | Δ recall (pp) |")
        print("|---:|---|---:|---:|---:|---:|---:|")
        for r in rows:
            if r["local_k"] != k or r["layout"] != layout:
                continue
            d = [f"{100*v['delta']:+.2f} ± {196*v['paired_se']:.2f}" for v in (r["vs_cutoff"]["overlap"],r["vs_cutoff"]["recall"])]
            print(f"| {r['limit']} | {r['method']} | {100*r['coverage']:.2f} | {100*r['overlap']:.2f} | {100*r['recall']:.2f} | " + " | ".join(d) + " |")
