"""Compare cosine-oriented local clusters with Euclidean local clusters."""
import json
from pathlib import Path
from statistics import mean
root=Path("results/dim-study")
rows=[json.loads(l) for l in (root/"spherical-256.jsonl").read_text().splitlines()]
euclidean={(r["layout"],r["limit"],r["method"]):r for l in (root/"local-kmeans-256.jsonl").read_text().splitlines() if (r:=json.loads(l))}
midpoint={(r["layout"],r["limit"]):r for l in (root/"predict-256.jsonl").read_text().splitlines() if (r:=json.loads(l))["method"]=="midpoint"}
assert len(rows)==64
assert len({(r["layout"],r["limit"],r["method"]) for r in rows})==64
for r in rows:
    assert r["workers"]==8 and r["queries"]==3490 and r["probes"]==64 and r["local_k"]==256
    b=euclidean[r["layout"],r["limit"],"cutoff"]
    assert r["coverage"]==b["coverage"]
    if r["method"]=="cutoff": assert all(r[m]==b[m] for m in ("overlap","recall"))
print("# Spherical local K-means versus Euclidean K-means\n")
print("K=256 per worker, all 3,490 queries and the same 64 global IVF probes and candidate union. Scores are exact original partial dot products for returned IDs. For missing scores, compare raw mean, directional mean scaled by document part norm, and midpoint for spherical clusters.\n")
print("| Layout | Euclidean NMI | Spherical NMI | Euclidean ARI | Spherical ARI |")
print("|---|---:|---:|---:|---:|")
for r in rows:
    if r["method"]=="cutoff" and r["limit"]==10:
        b=euclidean[r["layout"],10,"cutoff"]
        print(f"| {r['layout']} | {mean(b['nmi']):.4f} | {mean(r['nmi']):.4f} | {mean(b['ari']):.4f} | {mean(r['ari']):.4f} |")
for layout in ("contiguous","rotation"):
    print(f"\n## {layout}\n")
    print("| L | Method | Overlap % | Recall % |")
    print("|---:|---|---:|---:|")
    for r in rows:
        if r["layout"]!=layout:continue
        if r["method"]=="cutoff":
            for name,b in (("euclidean_centroid",euclidean[layout,r["limit"],"local_centroid"]),("euclidean_midpoint",midpoint[layout,r["limit"]])):
                print(f"| {r['limit']} | {name} | {100*b['overlap']:.2f} | {100*b['recall']:.2f} |")
        print(f"| {r['limit']} | {r['method']} | {100*r['overlap']:.2f} | {100*r['recall']:.2f} |")
