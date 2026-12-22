"""Validate the all-query replay and render the IVF breadth experiment."""
import json
from pathlib import Path

root = Path("results/dim-study")
layouts = ("contiguous", "rotation")
limits = (10, 25, 50, 100, 122, 200, 500, 1000)
scopes = ((4, 4), (16, 16), (64, 64), (128, 128), (16, 64), (64, 128))
rows = {}
for line in (root / "probes-all.jsonl").read_text().splitlines():
    r = json.loads(line)
    key = r["layout"], r["budget_probes"], r["probes"], r["limit"]
    assert key not in rows and r["queries"] == 3490 and r["workers"] == 8
    rows[key] = r

assert len(rows) == 120
id_bytes = next(iter(rows.values())).get("id_bytes", 8)
hit_bytes = id_bytes + 4
network = 4000 + 8 * 100 * hit_bytes
assert all(r.get("id_bytes", 8) == id_bytes for r in rows.values())
replayed = set()
for line in (root / "retrieval-all.jsonl").read_text().splitlines():
    old = json.loads(line)
    if old["layout"] in layouts:
        cur = rows[old["layout"], 64, 64, old["limit"]]
        for field in ("coverage", "overlap", "recall", "unique"):
            assert cur[field] == old[field], (field, cur[field], old[field])
        replayed.add((old["layout"], old["limit"]))
assert len(replayed) == 16

print(f"""# IVF breadth and worker return depth

Local simulation on all 3,490 evaluation queries with eight workers and one upper-bound merge.
Each worker sends its best L hits across all selected lists. The final result has ten documents.
Coverage counts exhaustive top-ten IDs in the candidate union. Overlap counts them in the final ten.
Recall measures the fraction of labeled relevant documents in the final ten, averaged across queries.
The 16 shared settings reproduce the previous 64-probe run exactly for all three metrics, unique candidates. The payload is calculated using the recorded ID width.

## Same modeled message size

Routing IDs take four bytes each and returned hits take {hit_bytes}. Each row costs {network:,} bytes per query across eight workers, including query and header bytes. Scoring work varies.

| Layout | Lists | L | Mean rows | Coverage % | Overlap % | Recall % |
|---|---:|---:|---:|---:|---:|---:|""")
for layout in layouts:
    for p in (4, 16, 64):
        k = 100 + 4 * (64 - p) // hit_bytes
        r = rows[layout, p, p, k]
        assert r["modeled_bytes"] == network
        print(f"| {layout} | {p} | {k} | {r['rows_per_query']:,.0f} | {100*r['coverage']:.2f} | {100*r['overlap']:.2f} | {100*r['recall']:.2f} |")

for a, b in scopes:
    r = rows["rotation", a, b, 100]
    print(f"\n## {b} lists with the row budget of {a} lists\n")
    print(f"Mean rows per query per worker {r['rows_per_query']:,.0f}. "
          "Changes are in percentage points relative to scanning "
          f"{a if a != b else 64} full lists at the same L and layout. "
          "Intervals use ±1.96 paired standard errors across queries.\n")
    print("| Layout | L | Bytes | Coverage % | Overlap % | Recall % | Δ overlap | Δ recall |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|")
    for layout in layouts:
        for k in limits:
            r = rows[layout, a, b, k]
            control = rows[layout, a, a, k]
            for field in ("rows_per_query", "fixed_route_bytes"):
                assert r[field] == control[field]
            pair = r["vs_full_budget" if a != b else "vs_full64"]
            changes = [f"{100*v['delta']:+.2f} ± {196*v['paired_se']:.2f}"
                       for v in (pair["overlap"], pair["recall"])]
            print(f"| {layout} | {k} | {r['modeled_bytes']:,} | {100*r['coverage']:.2f} | {100*r['overlap']:.2f} | {100*r['recall']:.2f} | " + " | ".join(changes) + " |")
