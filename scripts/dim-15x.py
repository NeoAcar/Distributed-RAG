"""Validate the equal-network-budget 150-candidate experiment."""
import json
from pathlib import Path
p=Path("results/dim-study/spherical-global")
rows=[json.loads(l) for l in (p/"15x.jsonl").read_text().splitlines()]
assert len(rows)==34
assert len({(r["layout"],r["scoring"],r["method"]) for r in rows})==34
for r in rows:
    assert r["limit"]==150 and r["queries"]==3490 and r["probes"]==64 and r["workers"]==8
    if r["method"]=="oracle":
        assert abs(r["coverage"]-r["overlap"])<1e-12
    oracle=next(o for o in rows if o["layout"]==r["layout"] and o["scoring"]==r["scoring"] and o["method"]=="oracle")
    assert r["coverage"]==oracle["coverage"]
print("# 15× oversampling at the compact-ID network budget\n")
print("Spherical global K=1024, 64 probes, eight workers, 3,490 queries, Euclidean local K=256. Both local scoring methods select 150 candidates per worker from the same routed lists. True returned scores are retained. A shared offline pass computes exact oracle scores on each candidate union. Payload is 13,600 bytes/query with uint32 IDs. Distributed IVF LPT at 64 probes has 96.13% overlap, 54.34% recall, and approximately 13,599 bytes/query.\n")
for layout in ("contiguous","rotation"):
    print(f"## {layout}\n")
    print("| Selection | Method | Coverage % | Overlap % | Recall % |")
    print("|---|---|---:|---:|---:|")
    for r in rows:
        if r["layout"]==layout:
            print(f"| {r['scoring']} | {r['method']} | {100*r['coverage']:.2f} | {100*r['overlap']:.2f} | {100*r['recall']:.2f} |")
    print()
