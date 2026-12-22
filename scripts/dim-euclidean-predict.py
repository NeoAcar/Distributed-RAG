"""Compare previous estimation ideas under Euclidean candidate selection."""
import json
from pathlib import Path

root=Path("results/dim-study")
baseline={(r["layout"],r["limit"],r["method"]):r for l in (root/"euclidean-256.jsonl").read_text().splitlines() if (r:=json.loads(l))}
rows=[]
for name,clustering in (("euclidean-predict","euclidean"),("euclidean-spherical-predict","spherical")):
    run=[json.loads(l) for l in (root/f"{name}.jsonl").read_text().splitlines()]
    assert len(run)==144
    assert len({(r["layout"],r["limit"],r["method"]) for r in run})==144
    for r in run:
        assert r["workers"]==8 and r["probes"]==64 and r["queries"]==3490 and r["local_k"]==256 and r["clustering"]==clustering
        b=baseline[r["layout"],r["limit"],"cutoff"]
        assert r["coverage"]==b["coverage"]
        if r["method"]=="cutoff":
            assert all(r[m]==b[m] for m in ("overlap","recall"))
        if clustering=="euclidean" and r["method"] in ("expected_distance","midpoint"):
            b=baseline[r["layout"],r["limit"],r["method"]]
            assert all(abs(r[m]-b[m])<1e-12 for m in ("overlap","recall"))
    rows.extend(run)
print("# Euclidean candidate selection and conditional prediction\n")
print("All 3,490 evaluation queries, eight workers, 64 probes, independent K=256 local clusters. Negative half squared Euclidean score is used for worker candidate selection. Both clustering variants reproduce the same candidate union and cutoff results. The Euclidean-clustering expected score and midpoint reproduce the earlier experiment. Oracle is the exact Euclidean reranking of that fixed union.\n")
for layout in ("contiguous","rotation"):
    for clustering in ("euclidean","spherical"):
        print(f"## {layout}, {clustering} clusters\n")
        print("| L | Method | Coverage % | Overlap % | Recall % | Oracle recall % | Δ recall vs cutoff (pp) |")
        print("|---:|---|---:|---:|---:|---:|---:|")
        for r in rows:
            if r["layout"]!=layout or r["clustering"]!=clustering:continue
            o=baseline[layout,r["limit"],"oracle"]
            d=r["vs_cutoff"]["recall"]
            print(f"| {r['limit']} | {r['method']} | {100*r['coverage']:.2f} | {100*r['overlap']:.2f} | {100*r['recall']:.2f} | {100*o['recall']:.2f} | {100*d['delta']:+.2f} ± {196*d['paired_se']:.2f} |")
        print()
