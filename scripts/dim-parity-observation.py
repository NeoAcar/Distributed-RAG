"""Summarize parity as auxiliary observation without changing normal queries."""
import json
from pathlib import Path
from statistics import mean
p=Path("results/dim-study/spherical-global")
rows=[json.loads(l) for l in (p/"parity-predict.jsonl").read_text().splitlines()]
assert len(rows)==108
idx={(r["layout"],r["method"],r["failed"]):r for r in rows}
assert len(idx)==108
prior=[json.loads(l) for l in (p/"15x.jsonl").read_text().splitlines()]
for r in prior:
    if r["scoring"]=="euclidean" and r["method"] in ("cutoff","common_midpoint"):
        m={"cutoff":"cutoff_ignore","common_midpoint":"common_ignore"}[r["method"]]
        b=idx[r["layout"],m,"none"]
        for k in ("coverage","overlap","recall"):
            assert abs(r[k]-b[k])<1e-9,(r["layout"],m,k,r[k],b[k])
print("# Parity score as an auxiliary conditional observation (15×)\n")
print("Same spherical global index, eight Euclidean regular workers, local K=256, 64 probes, 3,490 queries. Regular queries and candidate selection are unchanged. The parity worker uses the mean query slice and returns its top-150 dot scores. Document-only covariance projects the parity residual onto the mean standardized primary residual. The common shift model conditions on the returned parity score or its cutoff. A dead regular worker has no censor cutoff; its score may be estimated without that constraint. The parity-only candidate union is evaluated separately. A parity failure falls back to the original healthy eight-worker system because the primary queries are unchanged.\n")
for layout in ("contiguous","rotation"):
    print(f"## {layout}\n")
    print("| Method | Healthy coverage % | Healthy overlap % | Healthy recall % | Average recall after normal-worker loss % | Worst recall after normal-worker loss % | Healthy bytes |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for m in ("cutoff_ignore","common_ignore","common_estimate_failed","parity_observed","parity_censored","parity_union"):
        r=idx[layout,m,"none"]
        fail=[idx[layout,m,f"worker_{j}"]["recall"] for j in range(8)]
        print(f"| {m} | {100*r['coverage']:.2f} | {100*r['overlap']:.2f} | {100*r['recall']:.2f} | {100*mean(fail):.2f} | {100*min(fail):.2f} | {r['modeled_bytes']:,} |")
    print()
