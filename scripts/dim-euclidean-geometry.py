"""Compare intersection and aligned centroid ideas under Euclidean scoring."""
import json
from pathlib import Path
from statistics import mean
root=Path("results/dim-study")
rows=[json.loads(l) for l in (root/"euclidean-geometry.jsonl").read_text().splitlines()]
prior={(r["layout"],r["limit"],r["method"]):r for l in (root/"euclidean-256.jsonl").read_text().splitlines() if (r:=json.loads(l))}
assert len(rows)==160
assert len({(r["layout"],r["limit"],r["method"]) for r in rows})==160
for r in rows:
    assert r["scoring"]=="euclidean" and r["workers"]==8 and r["probes"]==64 and r["queries"]==3490
    assert r["coverage"]==prior[r["layout"],r["limit"],"cutoff"]["coverage"]
    m={"cutoff":"cutoff","local_centroid":"expected_distance","local_midpoint":"midpoint"}.get(r["method"])
    if m:
        b=prior[r["layout"],r["limit"],m]
        assert all(abs(r[x]-b[x])<1e-12 for x in ("overlap","recall"))
print("# Euclidean scoring with intersection and cluster-specific alignment\n")
print("All 3,490 queries, eight workers, 64 probes, K=256. The candidate union is the same negative squared distance union as before, with exactly the same cutoff baseline. Missing scores are estimated by centroid dot product minus half the sum of query squared norm and the cluster population's mean squared document norm. Midpoint averages each corresponding estimate, capped at the cutoff, with the cutoff.\n")
for layout in ("contiguous","rotation"):
    print(f"## {layout}\n")
    print("| L | Method | Coverage % | Overlap % | Recall % | Δ recall vs local centroid (pp) |")
    print("|---:|---|---:|---:|---:|---:|")
    for r in rows:
        if r["layout"]!=layout:continue
        d=r["vs_local_centroid"]["recall"]
        print(f"| {r['limit']} | {r['method']} | {100*r['coverage']:.2f} | {100*r['overlap']:.2f} | {100*r['recall']:.2f} | {100*d['delta']:+.2f} ± {196*d['paired_se']:.2f} |")
    print()
