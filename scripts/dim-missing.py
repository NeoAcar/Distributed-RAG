"""Count missing partial scores per exact neighbor and validate coverage."""
import json
from pathlib import Path

root = Path("results/dim-study")
previous = {(r["layout"], r["limit"]): r for line in (root / "retrieval-all.jsonl").read_text().splitlines() if (r := json.loads(line))}
rows = [json.loads(line) for line in (root / "missing-all.jsonl").read_text().splitlines()]
assert len(rows) == 32
assert len({(r["layout"], r["depth"], r["limit"]) for r in rows}) == 32

print("# Missing partial scores in exact top neighbors\n")
print("All 3,490 evaluation queries, 8 workers, 64 global IVF probes. The exact reference comes from exhaustive full-vector retrieval. Missing counts include neighbors outside the probed IVF lists. Each top-ten denominator is 34,900 query-document pairs.\n")
for r in rows:
    assert r["queries"] == 3490 and r["workers"] == 8 and r["probes"] == 64
    h = r["missing_counts"]
    rh = r["routed_missing_counts"]
    n = 3490 * r["depth"]
    assert len(h) == len(rh) == 9 and sum(h) == n and h[:-1] == rh[:-1]
    if r["depth"] == 10:
        assert abs(1 - h[-1]/n - previous[r["layout"], r["limit"]]["coverage"]) < 1e-12

for layout in ("contiguous", "rotation"):
    for depth in (1, 10):
        print(f"## {layout}, exact top-{depth}\n")
        print("| L | " + " | ".join(str(i) for i in range(9)) + " | Mean missing | Outside IVF % | All neighbors complete (queries %) | All neighbors in union (queries %) |")
        print("|---:" * 14 + "|")
        for r in rows:
            if r["layout"] != layout or r["depth"] != depth:
                continue
            h = r["missing_counts"]
            n = sum(h)
            avg = sum(i*x for i,x in enumerate(h))/n
            outside = n-sum(r["routed_missing_counts"])
            values = [str(r["limit"])] + [f"{100*x/n:.2f}" for x in h] + [f"{avg:.3f}", f"{100*outside/n:.2f}", f"{100*r['all_parts_all_neighbors_queries']/r['queries']:.2f}", f"{100*r['all_neighbors_in_union_queries']/r['queries']:.2f}"]
            print("| " + " | ".join(values) + " |")
        print()
