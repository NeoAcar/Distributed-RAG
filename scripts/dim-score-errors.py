"""Validate and summarize oracle score errors for the fixed candidate union."""
import json
from pathlib import Path

root = Path("results/dim-study")
rows = [json.loads(line) for line in (root / "score-errors-256.jsonl").read_text().splitlines()]
missing = {(r["layout"], r["limit"]): r["missing_counts"] for line in (root / "missing-all.jsonl").read_text().splitlines() if (r := json.loads(line))["depth"] == 10}
assert len(rows) == 320
assert len({(r["layout"],r["limit"],r["method"],r["cohort"]) for r in rows}) == len(rows)
for r in rows:
    assert r["queries"] == 3490 and r["workers"] == 8 and r["probes"] == 64
    assert r["document"]["n"] == sum(v["n"] for v in r["by_missing"])
    assert r["partial"]["n"] == sum((i+1)*v["n"] for i,v in enumerate(r["by_missing"]))
    if r["cohort"] == "exact_top10":
        hist = missing[r["layout"],r["limit"]]
        assert r["complete_documents"] == hist[0]
        assert [v["n"] for v in r["by_missing"]] == hist[1:8]+[0]
    if r["method"] in ("cutoff","local_radius","local_residual"):
        assert r["partial"]["under_fraction"] == 0
        assert r["document"]["under_fraction"] == 0

print("# Oracle errors of missing partial scores\n")
print("Eight workers, 64 probes, 3,490 evaluation queries, 256 independent local clusters. Errors equal estimate minus exact partial inner product. Document error sums the missing-part errors for a returned candidate. Complete candidates and absent candidates are excluded from the error averages. Positive and negative fractions use 1e-6 tolerance. Exact top-ten membership and labeled relevance are separate cohorts.\n")
for layout in ("contiguous","rotation"):
    for cohort in ("exact_top10","other","labeled_relevant","unlabeled"):
        print(f"## {layout}, {cohort}\n")
        print("| L | Method | Missing partial count | Partial bias | Partial MAE | Partial RMSE | Over % | Under % | Doc bias | Doc MAE | Doc RMSE |")
        print("|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for r in rows:
            if r["layout"] != layout or r["cohort"] != cohort:
                continue
            p,d=r["partial"],r["document"]
            print(f"| {r['limit']} | {r['method']} | {p['n']:,} | {p['bias']:+.5f} | {p['mae']:.5f} | {p['rmse']:.5f} | {100*p['over_fraction']:.2f} | {100*p['under_fraction']:.2f} | {d['bias']:+.5f} | {d['mae']:.5f} | {d['rmse']:.5f} |")
        print()
