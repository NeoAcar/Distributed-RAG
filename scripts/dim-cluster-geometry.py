"""Verify fixed candidate lists and summarize cluster geometry experiments."""
import json
from pathlib import Path
from statistics import mean

root=Path("results/dim-study")
rows=[json.loads(l) for l in (root/"cluster-geometry.jsonl").read_text().splitlines()]
old={(r["layout"],r["limit"],r["method"]):r for line in (root/"local-kmeans-256.jsonl").read_text().splitlines() if (r:=json.loads(line))}
assert len(rows)==96
assert len({(r["layout"],r["limit"],r["method"]) for r in rows})==96
for r in rows:
    assert r["local_k"]==256 and r["queries"]==3490 and r["workers"]==8 and r["probes"]==64
    assert r["coverage"]==old[r["layout"],r["limit"],"cutoff"]["coverage"]
    if r["method"] in ("cutoff","local_centroid"):
        b=old[r["layout"],r["limit"],r["method"]]
        assert all(r[m]==b[m] for m in ("overlap","recall","coverage"))
        assert r["old_nmi"]==b["nmi"] and r["old_ari"]==b["ari"]
print("# Cluster intersection and local centroid geometry\n")
print("Independent K=256 per worker, all 3,490 evaluation queries, 64 global probes. The same returned candidates and FP32 scores, with the previous cutoff and local-centroid results reproduced exactly.\n")
print("| Layout | Original NMI | Aligned NMI | Original ARI | Aligned ARI | Nonempty intersections |")
print("|---|---:|---:|---:|---:|---:|")
for r in rows:
    if r["method"]=="cutoff" and r["limit"]==10:
        print(f"| {r['layout']} | {mean(r['old_nmi']):.4f} | {mean(r['new_nmi']):.4f} | {mean(r['old_ari']):.4f} | {mean(r['new_ari']):.4f} | {r['nonempty_intersections']:,} |")
for layout in ("contiguous","rotation"):
    print(f"\n## {layout}\n")
    print("| L | Method | Coverage % | Overlap % | Recall % | Δ overlap vs local centroid (pp) | Δ recall vs local centroid (pp) |")
    print("|---:|---|---:|---:|---:|---:|---:|")
    for r in rows:
        if r["layout"]!=layout:
            continue
        d=[f"{100*v['delta']:+.2f} ± {196*v['paired_se']:.2f}" for v in (r["vs_local_centroid"]["overlap"],r["vs_local_centroid"]["recall"])]
        print(f"| {r['limit']} | {r['method']} | {100*r['coverage']:.2f} | {100*r['overlap']:.2f} | {100*r['recall']:.2f} | "+" | ".join(d)+" |")
