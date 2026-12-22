"""Recalculate measured spherical-index strategies using compact candidate IDs."""
import json
from pathlib import Path
p=Path("results/dim-study/spherical-global")
baseline=[json.loads(l) for l in (p/"baselines.jsonl").read_text().splitlines()]
suite=[json.loads(l) for l in (p/"suite.jsonl").read_text().splitlines()]
budget_file=p/"15x.jsonl"
if budget_file.exists():
    suite.extend(json.loads(l) for l in budget_file.read_text().splitlines() if l.strip())
print("# Compact uint32 document ID traffic\n")
print("The query, routing, and reply headers are unchanged. Each candidate has a four-byte ID and four-byte FP32 score. The previously measured retrieval metrics are unchanged by lossless serialization. The traffic is modeled.\n")
print("| Method | Probes | uint64 bytes/query | uint32 bytes/query | Reduction |")
print("|---|---:|---:|---:|---:|")
for r in baseline:
    if r["workers"]!=8 or not (r["probes"]==64 or r["method"]=="exhaustive_doc_split"):continue
    id_bytes=r.get("id_bytes",8)
    fixed=r["modeled_bytes"]-id_bytes*10*r["mean_fanout"]
    old=fixed+8*10*r["mean_fanout"]
    new=fixed+4*10*r["mean_fanout"]
    print(f"| {r['method']} | {r['probes']} | {old:,.1f} | {new:,.1f} | {100*(1-new/old):.2f}% |")
print("\n| Dimension split L | uint64 bytes/query | uint32 bytes/query | Coverage % | Overlap % | Recall % |")
print("|---:|---:|---:|---:|---:|---:|")
for l in (10,25,50,100,150,200,500,1000):
    r=next((r for r in suite if r["layout"]=="rotation" and r["scoring"]=="euclidean" and r.get("stage")=="prediction" and r["method"]=="common_midpoint" and r["limit"]==l),None)
    old=4000+8*l*12
    new=4000+8*l*8
    metrics=" | ".join(f"{100*r[m]:.2f}" for m in ("coverage","overlap","recall")) if r else "— | — | —"
    print(f"| {l} | {old:,} | {new:,} | {metrics} |")
print("\nThe 71.74 MB centroid/prediction metadata estimate uses one byte per local cluster ID for K=256. Larger K=1024 uses two bytes. No corpus vector, score, routing list ID or exact-reference digest format was changed.")
