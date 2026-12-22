"""Summarize query-mean parity retrieval and all single-worker dropouts."""
import json
from pathlib import Path
from statistics import mean
p=Path("results/dim-study/spherical-global")
rows=[json.loads(l) for l in (p/"parity.jsonl").read_text().splitlines()]
assert len(rows)==2*6*(9+10)
assert len({(r["layout"],r["scheme"],r["limit"],r["failed"]) for r in rows})==len(rows)
for r in rows:
    assert r["queries"]==3490 and r["probes"]==64
    assert abs(r["coverage"]-r["oracle_overlap"])<1e-12
idx={(r["layout"],r["scheme"],r["limit"],r["failed"]):r for r in rows}
old=[json.loads(l) for l in (p/"suite.jsonl").read_text().splitlines()]
for r in old:
    if r["scoring"]=="euclidean" and r["stage"]=="distance" and r["method"]=="cutoff" and r["limit"] in (10,25,50,100):
        b=idx[r["layout"],"euclidean",r["limit"],"none"]
        assert all(abs(r[m]-b[m])<1e-12 for m in ("coverage","overlap","recall"))
for r in (json.loads(l) for l in (p/"15x.jsonl").read_text().splitlines()):
    if r["scoring"]=="euclidean" and r["method"]=="cutoff":
        b=idx[r["layout"],"euclidean",150,"none"]
        assert all(abs(r[m]-b[m])<1e-12 for m in ("coverage","overlap","recall"))
print("# Healthy query-mean parity and one-worker dropouts\n")
print("All 3,490 evaluation queries, 64 spherical global probes. Eight normal workers use negative half squared Euclidean scores with shifted query q_i - q_mean. The ninth worker stores the sum of document slices and returns dot(q_mean, parity). Their full score sum preserves Euclidean ranking up to a query-only constant. On dropout, the already issued queries are retained and the lost contribution is ignored. No failure-aware query rewrite or extra refinement round is used. Payload is modeled with uint32 IDs.\n")
for layout in ("contiguous","rotation"):
    print(f"## {layout}\n")
    print("| Scheme | L | Healthy coverage % | Healthy overlap % | Healthy recall % | Healthy oracle recall % | Mean recall after regular-worker loss % | Worst regular-worker loss recall % | Parity-worker loss recall % | Healthy bytes |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for scheme in ("euclidean","parity_mean"):
        for l in (10,25,50,100,126,150):
            r=idx[layout,scheme,l,"none"]
            regular=[idx[layout,scheme,l,f"worker_{w}"]["recall"] for w in range(8)]
            dead=idx.get((layout,scheme,l,"parity"))
            parity_recall=f"{100*dead['recall']:.2f}" if dead else "—"
            print(f"| {scheme} | {l} | {100*r['coverage']:.2f} | {100*r['overlap']:.2f} | {100*r['recall']:.2f} | {100*r['oracle_recall']:.2f} | {100*mean(regular):.2f} | {100*min(regular):.2f} | {parity_recall} | {r['modeled_bytes']:,} |")
    print()
