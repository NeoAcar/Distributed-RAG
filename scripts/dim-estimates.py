"""Summarize the single-round centroid estimation experiment."""
import json
from pathlib import Path

root = Path("results/dim-study")
rows = [json.loads(line) for line in (root / "estimates-all.jsonl").read_text().splitlines()]
previous = {(r["layout"], r["limit"]): r for line in (root / "retrieval-all.jsonl").read_text().splitlines() if (r := json.loads(line))}
assert len(rows) == 128
assert len({(r["layout"], r["method"], r["limit"]) for r in rows}) == len(rows)
for r in rows:
    assert r["queries"] == 3490 and r["probes"] == 64 and r["workers"] == 8
    old = previous[r["layout"], r["limit"]]
    assert r["coverage"] == old["coverage"]
    if r["method"] == "cutoff":
        for field in ("overlap", "recall"):
            assert r[field] == old[field], (field, r, old)

print("# Single-round centroid estimates\n")
print("All 3,490 evaluation queries, eight workers, 64 probes, FP32. The candidate union and returned scores are held fixed for each layout/limit. The unmodified cutoff results and coverage reproduce the previous run exactly.\n")
for layout in ("contiguous", "rotation"):
    print(f"## {layout}\n")
    print("| L | Method | Coverage % | Overlap % | Recall % | Δ overlap (pp) | Δ recall (pp) |")
    print("|---:|---|---:|---:|---:|---:|---:|")
    for r in sorted((r for r in rows if r["layout"] == layout), key=lambda r: r["limit"]):
        changes = [f"{100*v['delta']:+.2f} ± {196*v['paired_se']:.2f}" for v in (r["vs_cutoff"]["overlap"], r["vs_cutoff"]["recall"])]
        print(f"| {r['limit']} | {r['method']} | {100*r['coverage']:.2f} | {100*r['overlap']:.2f} | {100*r['recall']:.2f} | " + " | ".join(changes) + " |")
    print()
