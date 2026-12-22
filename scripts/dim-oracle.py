"""Compare fixed-candidate exact-score oracle with cutoff and distributed IVF."""
import json
from pathlib import Path
root=Path("results/dim-study")
rows=[json.loads(l) for l in (root/"oracle-all.jsonl").read_text().splitlines()]
old={(r["layout"],r["limit"]):r for line in (root/"retrieval-all.jsonl").read_text().splitlines() if (r:=json.loads(line))}
ivf=json.loads((root/"ivf-reference.jsonl").read_text())
assert len(rows)==16
assert len({(r["layout"],r["limit"]) for r in rows})==16
for r in rows:
    assert r["workers"]==8 and r["probes"]==64 and r["queries"]==3490
    b=old[r["layout"],r["limit"]]
    assert r["coverage"]==b["coverage"] and r["cutoff_overlap"]==b["overlap"] and r["cutoff_recall"]==b["recall"] and r["unique"]==b["unique"]
    assert r["ivf_recall"]==ivf["recall"]
print("# Exact-score oracle on fixed dimension-split candidates\n")
print(f"All 3,490 queries, 8 workers, 64 global probes. Distributed IVF overlap {100*ivf['overlap']:.2f}%, labeled recall {100*ivf['recall']:.2f}%. The oracle reranks only the union of returned IDs with the original full-vector FP32 dot product. The previous candidate counts and cutoff results reproduce exactly. The oracle is a diagnostic and would require additional information in a real deployment.\n")
for layout in ("contiguous","rotation"):
    print(f"## {layout}\n")
    print("| L | Coverage % | Cutoff overlap % | Oracle overlap % | Cutoff recall % | Oracle recall % | Oracle top1 % | IVF agreement % |")
    print("|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in rows:
        if r["layout"]!=layout:continue
        print(f"| {r['limit']} | "+" | ".join(f"{100*r[m]:.2f}" for m in ("coverage","cutoff_overlap","oracle_overlap","cutoff_recall","oracle_recall","oracle_top1","oracle_agreement_with_ivf"))+" |")
    print()
