"""Check the cluster-friend evidence ablation under spherical IVF."""
import json
from pathlib import Path
p=Path("results/dim-study/spherical-global")
rows=[json.loads(l) for l in (p/"cluster-evidence.jsonl").read_text().splitlines()]
old={(r["layout"],r["limit"],r["method"]):r for l in (p/"cosine.jsonl").read_text().splitlines() if (r:=json.loads(l))}
assert len(rows)==160
assert len({(r["layout"],r["limit"],r["method"]) for r in rows})==160
for r in rows:
    assert r["queries"]==3490 and r["workers"]==8 and r["probes"]==64
    k=r["layout"],r["limit"],r["method"]
    if k in old:
        assert all(r[m]==old[k][m] for m in ("coverage","overlap","recall","unique"))
print("# Local-cluster evidence in cosine-selected dot-product retrieval\n")
print("All 3,490 queries, eight workers, 64 spherical global IVF probes, Euclidean K=256 local models. Candidate sets and prior estimators reproduce exactly. Each added method uses the cluster population in the selected global lists as a reference prevalence. Its interpolation weight is observed evidence divided by observed evidence plus the expected evidence under that prevalence. Counts, rank weights, and cosine surplus over the cutoff are separate evidence measures.\n")
for layout in ("contiguous","rotation"):
    print(f"## {layout}\n")
    print("| L | Method | Coverage % | Overlap % | Recall % |")
    print("|---:|---|---:|---:|---:|")
    for r in rows:
        if r["layout"]==layout:
            print(f"| {r['limit']} | {r['method']} | {100*r['coverage']:.2f} | {100*r['overlap']:.2f} | {100*r['recall']:.2f} |")
    print()
