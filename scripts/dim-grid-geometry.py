"""Validate and report the fixed-width Euclidean grid experiment."""
import json
from pathlib import Path

root = Path("results/dim-study/spherical-global")


def read(name):
    return list(map(json.loads, (root / (name + ".jsonl")).read_text().splitlines()))


rows = read("geometry-score")
index = {(r["parts"], r["limit"], r["method"]): r for r in rows}
assert len(rows) == len(index) == 64
reference = next(r for r in read("fair-replies") if r["method"] == "ivf_lpt")
controls = {r["case"]: r for r in read("fair-replies") if r["method"] == "distance_censored"}
metrics = ("coverage", "overlap", "recall")
for (parts, limit, method), r in index.items():
    assert (r["queries"], r["global_k"], r["probes"], r["workers"]) == (3490, 1024, 64, 8)
    assert r["width"] * parts == 384 and r["groups"] * parts == 8
    assert r["bytes"] == 8 * (52 + 4 * (64 + r["width"]) + limit * 8)
    counts = r["top10_by_observed_parts"]
    assert len(counts) == parts + 1 and sum(counts) == 34900
    assert abs(r["coverage"] - (1 - counts[0]/34900)) < 1e-10
    assert r["overlap"] <= r["coverage"] + 1e-10
    assert 0 <= r["estimated"] <= r["incomplete"]
    assert r["certified_ivf_disagreements"] == 0
    assert 0 <= r["certified"] <= r["ivf_same_set"] <= 3490
    assert 10 * r["ivf_same_set"] <= r["ivf_shared"] <= 34900
    base = index[parts, limit, "distance_censored"]
    for metric in ("overlap", "recall"):
        assert abs(r["vs_distance"][metric]["delta"] - (r[metric] - base[metric])) < 1e-10
    if parts == 8 and method == "distance_censored":
        assert all(r[k] == controls[f"fixed_{limit}"][k] for k in metrics)

print("""# Grid partitioning and censored Euclidean scores

8,841,823 documents, 3,490 evaluation queries, eight workers, spherical IVF with 1,024 lists and 64 probes. Each document goes to group ID modulo G, where G is 1, 2 or 4. Within a group the existing rotated 384 coordinates are split into contiguous blocks. Each worker stores about one eighth of the embedding values. All eight workers participate. A worker receives the relevant query slice and all 64 list IDs. Each response contains L uint32 document IDs and L FP32 scores. Total modeled bytes per query are 8 × (52 + 4 × block width + 4 × 64 + 8 × L). No live network or failure test was performed.

## Equal budgets and smaller replies

The baseline uses whole-list placement and the same uint32 ID model. Overlap@10 compares to exhaustive retrieval. Recall@10 uses the relevance labels. Coverage is the fraction of the exhaustive top ten appearing in any worker reply. All grid rows use the original distance-censored estimator scaled to the block width.

| Groups × parts | Width | L | B/query | Coverage | Overlap | Recall | Certified queries | Same top-ten set as IVF |
|---|---:|---:|---:|---:|---:|---:|---:|---:|""")
print(f"| IVF (LPT) | 384 | 10 | {reference['raw_bytes']:,.1f} | — | "
      f"{100*reference['overlap']:.2f}% | {100*reference['recall']:.2f}% | — | — |")
for parts, limit in [(8, 150), (4, 126), (2, 78), (2, 50), (2, 30), (2, 20), (2, 10)]:
    r = index[parts, limit, "distance_censored"]
    cells = " | ".join(f"{100*r[k]:.2f}%" for k in metrics)
    print(f"| {r['groups']} × {parts} | {r['width']} | {limit} | {r['bytes']:,} | "
          f"{cells} | {r['certified']:,} | {r['ivf_same_set']:,} |")

print("""
## When an estimate is unnecessary

Each returned score is minus one half of the local squared distance. The last returned score bounds every missing score from above. Let T be the tenth highest fully observed total. If fewer than ten complete documents exist, retain all candidates. Otherwise discard any incomplete document whose observed sum plus its missing workers' cutoffs is strictly below T. For an unseen document the bound is the sum of cutoffs in its group. If all incomplete and unseen bounds are strictly below T, the top ten are exact under the local scoring kernel within the probed lists. Equality is deliberately inconclusive. The full-vector IVF replies are used only for evaluation. Every certified set agreed with the IVF reference on this dataset.

| Groups × parts | L | Complete exhaustive top-ten hits / 34,900 | Incomplete candidates | Requiring estimation | Certified % |
|---|---:|---:|---:|---:|---:|""")
for r in rows:
    if r["method"] == "distance_censored":
        print(f"| {r['groups']} × {r['parts']} | {r['limit']} | {r['top10_by_observed_parts'][-1]:,} | "
              f"{r['incomplete']:,} | {r['estimated']:,} | {100*r['certified']/3490:.2f}% |")
print("""
## Scoring ablation

For isotropic Gaussian coordinate differences, half the squared distance in a block has a Gamma distribution with shape equal to half the block width. The censored likelihood uses each observed distance and the probability of exceeding each missing worker's distance threshold. Estimate one common rate per candidate and impute conditional tail means. The relative variant first divides each distance by its worker's cutoff and restores the original scale after estimation. Both variants are approximations for real embeddings. The models have no fitted query parameters. The columns below give overlap / recall at ten in percent.

| Groups × parts | L | Cutoff | Distance censored | Gamma | Relative Gamma |
|---|---:|---:|---:|---:|---:|""")
for parts, limit in sorted({(p, l) for p, l, _ in index}, key=lambda x: (-x[0], x[1])):
    cells = []
    for m in ("cutoff", "distance_censored", "gamma", "gamma_relative"):
        r = index[parts, limit, m]
        cells.append(f"{100*r['overlap']:.3f} / {100*r['recall']:.3f}")
    print(f"| {8//parts} × {parts} | {limit} | " + " | ".join(cells) + " |")
print("""
The substantial gain comes from increasing the coordinates seen together before worker selection. Changing the score model alone barely changes the original eight-part results. Grid partitioning changes failure behavior. With four groups, losing one worker removes half the coordinates of about one quarter of the documents. The eight-part layout loses one eighth of the coordinates of all documents. The offline study assumes a healthy system and counts payloads with fixed headers. The settings are exploratory comparisons on the same evaluation queries.""")
