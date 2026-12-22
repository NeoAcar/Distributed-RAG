"""Compare cosine candidate selection and dot merge with previous alternatives."""
import json
from pathlib import Path
root=Path("results/dim-study")
rows=[json.loads(l) for l in (root/"cosine-selection.jsonl").read_text().splitlines()]
dot={(r["layout"],r["limit"]):r for l in (root/"oracle-all.jsonl").read_text().splitlines() if (r:=json.loads(l))}
eucl={(r["layout"],r["limit"],r["method"]):r for l in (root/"euclidean-256.jsonl").read_text().splitlines() if (r:=json.loads(l))}
assert len(rows)==48
assert len({(r["layout"],r["limit"],r["method"]) for r in rows})==48
for r in rows:
    assert r["workers"]==8 and r["probes"]==64 and r["queries"]==3490
    if r["method"]=="oracle":
        assert abs(r["coverage"]-r["overlap"])<1e-12
print("# True local cosine candidate selection with partial dot-product scores\n")
print("3,490 evaluation queries, eight workers, 64 global IVF probes. Workers rank by actual local cosine but return the true partial dot product. The last-dot heuristic uses the final returned dot score for missing partial scores, while the norm-aware bound multiplies the last cosine by query and document slice norms. The oracle reranks the same candidate union with the exact original full-vector dot product.\n")
for layout in ("contiguous","rotation"):
    print(f"## {layout}\n")
    print("| L | Method | Coverage % | Overlap % | Recall % |")
    print("|---:|---|---:|---:|---:|")
    for r in rows:
        if r["layout"]!=layout:continue
        if r["method"]=="last_dot_heuristic":
            b=dot[layout,r["limit"]]
            for name,o,rec in (("dot_cutoff",b["cutoff_overlap"],b["cutoff_recall"]),("dot_oracle",b["oracle_overlap"],b["oracle_recall"])):
                print(f"| {r['limit']} | {name} | {100*b['coverage']:.2f} | {100*o:.2f} | {100*rec:.2f} |")
            for method in ("cutoff","oracle"):
                b=eucl[layout,r["limit"],method]
                print(f"| {r['limit']} | euclidean_{method} | {100*b['coverage']:.2f} | {100*b['overlap']:.2f} | {100*b['recall']:.2f} |")
        print(f"| {r['limit']} | {r['method']} | {100*r['coverage']:.2f} | {100*r['overlap']:.2f} | {100*r['recall']:.2f} |")
    print()
