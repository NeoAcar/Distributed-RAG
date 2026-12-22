"""Compare known-failure parity rewrite against automatic dropout."""
import json
from pathlib import Path
p=Path("results/dim-study/spherical-global")
rows=[json.loads(l) for l in (p/"fault-rewrite.jsonl").read_text().splitlines()]
ob=[json.loads(l) for l in (p/"parity-predict.jsonl").read_text().splitlines()]
assert len(rows)==4
for r in rows:
    assert r["queries"]==3490 and r["probes"]==64 and r["limit"]==150 and r["failed"]==0
    assert abs(r["coverage"]-r["oracle_overlap"])<1e-12
print("# Known worker-0 failure and exact query rewrite\n")
print("All 3,490 queries, 64 spherical global probes; 150 candidates per active worker. The q-f methods know worker 0 is unavailable before distributing queries. Seven survivors receive q_i - q_f and the parity worker receives q_f. Dot contributions sum to the original full dot product. Corrected Euclidean contributions also include survivor squared norms and the missing slice squared norm at the parity shard, so their sum preserves the full Euclidean ranking up to a query-only constant. The oracle scores only the received union.\n")
for layout in ("contiguous","rotation"):
    print(f"## {layout}\n")
    print("| Method | Coverage % | Overlap % | Recall % | Oracle recall % |")
    print("|---|---:|---:|---:|---:|")
    for r in ob:
        if r["layout"]==layout and r["failed"]=="worker_0" and r["method"] in ("cutoff_ignore","common_ignore","parity_union"):
            print(f"| {r['method']} | {100*r['coverage']:.2f} | {100*r['overlap']:.2f} | {100*r['recall']:.2f} | — |")
    for r in rows:
        if r["layout"]==layout:
            print(f"| {r['method']} | {100*r['coverage']:.2f} | {100*r['overlap']:.2f} | {100*r['recall']:.2f} | {100*r['oracle_recall']:.2f} |")
