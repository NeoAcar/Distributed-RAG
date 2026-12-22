"""Reproduce the scaling tables from the fixed-width, one-round experiments."""
import json
from math import comb, isclose
from pathlib import Path

import numpy as np

root = Path("results/dim-study/spherical-global")
D, W, P, K, L, Q = 384, 8, 64, 10, 150, 3490


def read(name):
    return [json.loads(line) for line in (root / f"{name}.jsonl").read_text().splitlines()]


def dim(w, limit):
    return 4 * D + w * (52 + 4 * P + 8 * limit)


def full(active, lists):
    return active * (52 + 4 * D + 8 * K) + 4 * lists


baseline = {(r["method"], r["workers"]): r for r in read("baselines")
            if r["probes"] == P and r["workers"] > 1}
fixed = {r["method"]: r for r in read("fair-replies") if r["case"] == "baseline"}
runs = {r["limit"]: r for r in read("geometry-score")
        if r["parts"] == W and r["method"] == "distance_censored"}
assert set(runs) == {10, 50, 100, 150}
assert full(W, 0) == fixed["doc_split"]["raw_bytes"]
print("""# Scaling checks for the one-round protocol

The corpus has 8,841,823 documents. We use 3,490 queries, 384 dimensions, 1,024 spherical IVF lists, 64 probes and top 10. Each candidate is a uint32 row ID and an FP32 score. Byte counts model application messages in both directions. The [scaling laws](../../../SCALING_LAWS.md) define the notation and assumptions.

## Fixed workload and variable worker count

The busiest-worker ratio divides the mean maximum number of scanned rows by the mean number per provisioned worker. LPT and striped loads come from the frozen routes. Equal dimension blocks give a ratio of one for coordinate work. The last column is a budget calculation assuming all owners are active. No dimension ranking at two or four workers is inferred.

| Workers | LPT peak / mean | Striped peak / mean | Doc split B | LPT B | Striped B | Dim B at L=150 | L matching full-fanout LPT |
|---:|---:|---:|---:|---:|---:|---:|---:|""")
for w in (2, 4, 8):
    a, b = baseline["lpt", w], baseline["striped", w]
    assert a["rows_per_query"] == b["rows_per_query"]
    mean = a["rows_per_query"]/w
    lpt = full(a["mean_fanout"], P)
    striped = full(b["mean_fanout"], P*b["mean_fanout"])
    for row, size in [(a, lpt), (b, striped)]:
        old_width = row.get("id_bytes", 8)
        assert isclose(size, row["modeled_bytes"] - (old_width-4)*K*row["mean_fanout"])
    if w == W:
        assert isclose(lpt, fixed["ivf_lpt"]["raw_bytes"])
        assert isclose(striped, fixed["ivf_striped"]["raw_bytes"])
    match = K + (D-P)*(w-1)/(2*w)
    assert dim(w, match) == full(w, P)
    print(f"| {w} | {a['mean_busiest']/mean:.4f} | {b['mean_busiest']/mean:.4f} | "
          f"{full(w,0):,} | {lpt:,.1f} | {striped:,.1f} | {dim(w,L):,} | {match:g} |")

print("""
## Fixed worker count and variable prefix length

These are measurements for eight workers with the same rotation and distance-censored estimator. U counts distinct returned document IDs. The missing column counts absent block scores across that union before bound-based pruning. Every row scans the same lists.

| L | Oversampling | B/query | Mean U | Mean missing | Coverage | Overlap | Labeled recall |
|---:|---:|---:|---:|---:|---:|---:|---:|""")
reply = np.memmap("artifacts/replies-rotation.bin", mode="r",
                  dtype=[("id", "<u4"), ("score", "<f4")], shape=(Q,W,512))
with np.load("data/dim-truth-100.npz") as truth:
    assert truth["n"].item() == 8841823
    gt = truth["ids"][:, :K]
assert gt.shape == (Q,K)
patterns = {}
for limit, r in sorted(runs.items()):
    assert (r["workers"], r["queries"], r["probes"], r["global_k"]) == (W,Q,P,1024)
    assert r["bytes"] == dim(W, limit)
    ids = reply["id"][:, :, :limit]
    unique = sum(np.unique(row).size for row in ids)
    missing = W*unique - Q*W*limit
    if limit == L:
        assert missing == read("projection-study")[0]["all_missing"]["count"]
    mask = np.zeros_like(gt, dtype=np.uint16)
    for w in range(W):
        present = (ids[:, w, None, :] == gt[:, :, None]).any(axis=-1)
        mask |= present.astype(np.uint16) << w
    hist = np.bincount(mask.ravel(), minlength=1 << W).tolist()
    counts = [sum(v for bits,v in enumerate(hist) if bits.bit_count() == j) for j in range(W+1)]
    assert counts == r["top10_by_observed_parts"]
    assert isclose(1-counts[0]/gt.size, r["coverage"])
    patterns[limit] = (hist, counts)
    print(f"| {limit} | {limit/K:g}× | {r['bytes']:,} | {unique/Q:.2f} | {missing/Q:,.2f} | "
          f"{100*r['coverage']:.2f}% | {100*r['overlap']:.2f}% | {100*r['recall']:.2f}% |")

print("""
## Coverage after losing replies

We remove the same workers for every query, with fixed routing, no replicas and no retries. Each dimension column averages all worker subsets of the given size. The worst column takes the minimum dataset-wide mean among those subsets. The document and LPT columns are expected coverage under uniform failures, using single-owner placement. These are fractions of exhaustive top-ten IDs still represented in received replies. A partial score is sufficient for representation. A represented ID may still rank poorly.

| Failed | Subsets | Doc split | LPT | Dim L=10 | Dim L=50 | Dim L=100 | Dim L=150 | Worst L=150 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|""")
for f in range(W+1):
    failures = [s for s in range(1<<W) if s.bit_count() == f]
    assert len(failures) == comb(W,f)
    cells = []
    for limit, (hist,counts) in patterns.items():
        represented = [sum(v for bits,v in enumerate(hist) if bits & ~s) for s in failures]
        mean = sum(represented)/(len(failures)*gt.size)
        expected = sum(v*(1-comb(f,j)/comb(W,j)) for j,v in enumerate(counts))/gt.size
        assert isclose(mean, expected)
        cells.append(f"{100*mean:.2f}%")
        if limit == L:
            cells.append(f"{100*min(represented)/gt.size:.2f}%")
    survival = (W-f)/W
    print(f"| {f} | {len(failures)} | {100*survival:.2f}% | "
          f"{100*fixed['ivf_lpt']['overlap']*survival:.2f}% | " + " | ".join(cells) + " |")
print("\n### Number of workers returning each exhaustive top-ten ID\n")
print("| L | " + " | ".join(map(str,range(W+1))) + " |")
print("|---:|" + "---:|"*(W+1))
for limit, (_,counts) in patterns.items():
    print(f"| {limit} | " + " | ".join(f"{x:,}" for x in counts) + " |")
