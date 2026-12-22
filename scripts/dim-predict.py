"""Compare document-only predictions against fixed cutoff, centroid and oracle."""
import json
from pathlib import Path
root=Path("results/dim-study")
rows=[json.loads(l) for l in (root/"predict-256.jsonl").read_text().splitlines()]
local={(r["layout"],r["limit"],r["method"]):r for l in (root/"local-kmeans-256.jsonl").read_text().splitlines() if (r:=json.loads(l))}
oracle={(r["layout"],r["limit"]):r for l in (root/"oracle-all.jsonl").read_text().splitlines() if (r:=json.loads(l))}
assert len(rows)==128
assert len({(r["layout"],r["limit"],r["method"]) for r in rows})==128
for r in rows:
    assert r["queries"]==3490 and r["workers"]==8 and r["probes"]==64 and r["local_k"]==256
    o=oracle[r["layout"],r["limit"]]
    assert r["coverage"]==o["coverage"]
    if r["method"] in ("cutoff","local_centroid"):
        b=local[r["layout"],r["limit"],r["method"]]
        assert all(r[m]==b[m] for m in ("coverage","overlap","recall"))
print("# Document-only conditional missing-score prediction\n")
print("All 3,490 queries, 8 workers, 64 global IVF probes, independent local K=256. The previous candidate coverage, cutoff and local-centroid results reproduce exactly. Oracle uses original full-vector scores within the fixed candidate union.\n")
for layout in ("contiguous","rotation"):
    print(f"## {layout}\n")
    print("| L | Method | Overlap % | Recall % | Oracle overlap % | Oracle recall % | Δ recall vs local centroid (pp) |")
    print("|---:|---|---:|---:|---:|---:|---:|")
    for r in rows:
        if r["layout"]!=layout:continue
        o=oracle[layout,r["limit"]]
        d=r["vs_local_centroid"]["recall"]
        print(f"| {r['limit']} | {r['method']} | {100*r['overlap']:.2f} | {100*r['recall']:.2f} | {100*o['oracle_overlap']:.2f} | {100*o['oracle_recall']:.2f} | {100*d['delta']:+.2f} ± {196*d['paired_se']:.2f} |")
    print()
