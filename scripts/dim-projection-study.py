"""Validate score-only replay and summarize missing-part error and retrieval."""
import json
from pathlib import Path

root = Path("results/dim-study/spherical-global")


def rows(name):
    return list(map(json.loads, (root / f"{name}.jsonl").read_text().splitlines()))


results = rows("projection-study")
by_name = {r["method"]: r for r in results}
assert len(results) == len(by_name) == 13
base = by_name["distance_censored"]
control = next(r for r in rows("geometry-score") if r["parts"] == 8 and
               r["limit"] == 150 and r["method"] == base["method"])
for k in ("coverage", "overlap", "recall"):
    assert base[k] == control[k]
observed = control["top10_by_observed_parts"]
missing = sum((8-i)*count for i, count in enumerate(observed) if i)
for r in results:
    assert (r["workers"], r["parts"], r["queries"], r["limit"], r["prefix"]) == (8, 8, 3490, 150, 100)
    assert (r["bytes"], r["probes"], r["global_k"]) == (13600, 64, 1024)
    assert r["top_missing"]["count"] == missing
    assert r["coverage"] == base["coverage"] and r["overlap"] <= r["coverage"]
    uses_projection = r["method"].startswith("projection") or r["method"] == "distance_clipped"
    assert r["extra_projection_bytes"] == 8841823*64*uses_projection
    for group in ("all_missing", "top_missing"):
        a = r[group]
        assert a["count"] == base[group]["count"] and a["tighter"] == base[group]["tighter"]
        assert abs(a["bias"]) <= a["mae"] + 1e-10
    for k in ("overlap", "recall"):
        assert abs(r["vs_distance"][k]["delta"] - r[k] + base[k]) < 1e-10

print("# Eight-way projection and query-local calibration\n")
print("8,841,823 documents and 3,490 queries. Global spherical IVF with 1,024 lists, 64 probes, "
      "rotation and eight 48D Euclidean workers. Every worker returns 150 uint32 IDs and FP32 scores. "
      "Each query costs 13,600 modeled bytes, including headers, routing and query coordinates. "
      f"Coverage stays at {100*base['coverage']:.2f}%. The replay uses no extra round.\n")
print("Top-ten MAE measures the mean absolute error of missing scores on exhaustive top-ten "
      "documents seen by at least one worker. All MAE includes every missing score in the candidate "
      "union. Positive bias means an overly optimistic score. Overlap and labeled recall are at ten. "
      "The last column gives approximate 95% paired intervals in percentage points for the overlap "
      "change relative to the unchanged distance estimator. Comparisons are exploratory.\n")
print("| Method | Extra MB | Overlap | Recall | Top-ten MAE | Top-ten bias | All MAE | Overlap change (pp) |")
print("|---|---:|---:|---:|---:|---:|---:|---:|")
for r in results:
    d = r["vs_distance"]["overlap"]
    top = r["top_missing"]
    print(f"| {r['method']} | {r['extra_projection_bytes']/1e6:.1f} | {100*r['overlap']:.3f}% | "
          f"{100*r['recall']:.3f}% | {top['mae']:.6f} | {top['bias']:+.6f} | "
          f"{r['all_missing']['mae']:.6f} | {100*d['delta']:+.3f} ± {196*d['paired_se']:.3f} |")
print("\n## Bound check\n")
for label, k in (("All candidates", "all_missing"), ("Covered top ten", "top_missing")):
    a = base[k]
    print(f"- {label} had a geometric upper bound more than 1e-7 below cutoff on "
          f"{a['tighter']:,} / {a['count']:,} missing parts ({100*a['tighter']/a['count']:.4f}%).")
print("""
The axis is the corresponding slice of the document's rotated global centroid. Store the signed
projection and the orthogonal residual length as FP32 per slice. This assumes an existing document
to list mapping. A separate uint16 mapping would add 17.68 MB. With parallel coordinates a and x
and residual lengths b and y, the local score is A + Bz, with A = −((a−x)²+b²+y²)/2, B = by and
z the residual cosine. The interval is [A−B, min(A+B, cutoff)]. The clipped control applies only
this interval to the existing distance estimate. The projection model conditions an isotropic 47D
cosine on the cutoff. The shift variant uses a normal approximation with standard deviation B/√47
and estimates a shared shift from the candidate's observed scores and cutoff constraints.

## Calibration check
""")
print(f"Replaying the first 100 entries exposed {base['calibration_pairs']:,} scores at ranks 101–150 "
      "of documents already present in another worker's first 100. "
      f"{base['uncalibrated_workers']:,} of 27,920 worker-query pairs had no such examples and kept "
      "their unadjusted estimates. The final ranking restores all 150 entries per worker.\n")
print("""- **Bias** adds the mean revealed prediction error for this worker and query.
- **Exposure** assumes exponential gaps and estimates a scale using the revealed gaps and the minimum possible gaps for unrevealed scores.
- **Band** compares the revealed gaps with the predicted exponential mean conditional on the 101–150 score interval, then applies the residual correction.

True scores from the offline audit are excluded from prediction and calibration. Every returned
score and every held-out bound was checked within 1e-6 against recomputed local scores. No
additional document metadata is required by the distance calibration variants. The audit files
are experiment-only. The study measures neither live latency nor failure behavior.""")
