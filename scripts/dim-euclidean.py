"""Compare squared Euclidean worker selection to partial dot products."""
import json
from pathlib import Path
root=Path("results/dim-study")
rows=[json.loads(l) for l in (root/"euclidean-256.jsonl").read_text().splitlines()]
old={(r["layout"],r["limit"]):r for l in (root/"oracle-all.jsonl").read_text().splitlines() if (r:=json.loads(l))}
pred={(r["layout"],r["limit"],r["method"]):r for l in (root/"predict-256.jsonl").read_text().splitlines() if (r:=json.loads(l))}
assert len(rows)==144
assert len({(r["layout"],r["limit"],r["method"]) for r in rows})==144
for r in rows:
    assert r["workers"]==8 and r["probes"]==64 and r["queries"]==3490 and r["local_k"]==256
print("# Additive squared Euclidean retrieval\n")
print("8 workers, 3,490 queries, 64 global IVF probes, K=256 local clusters. Worker candidates now use negative half squared Euclidean distance. The oracle uses exact full-vector negative half squared distance on the candidate union. Overlap is measured against the same exhaustive cosine reference.\n")
for layout in ("contiguous","rotation"):
    print(f"## {layout}\n")
    print("| L | Method | Coverage % | Overlap % | Recall % |")
    print("|---:|---|---:|---:|---:|")
    for r in rows:
        if r["layout"]!=layout: continue
        if r["method"]=="cutoff":
            b=old[layout,r["limit"]]
            for m,o,rec in (("dot_cutoff",b["cutoff_overlap"],b["cutoff_recall"]),("dot_common_censored",pred[layout,r["limit"],"common_censored"]["overlap"],pred[layout,r["limit"],"common_censored"]["recall"]),("dot_oracle",b["oracle_overlap"],b["oracle_recall"])):
                print(f"| {r['limit']} | {m} | {100*b['coverage']:.2f} | {100*o:.2f} | {100*rec:.2f} |")
        print(f"| {r['limit']} | {r['method']} | {100*r['coverage']:.2f} | {100*r['overlap']:.2f} | {100*r['recall']:.2f} |")
    print()
