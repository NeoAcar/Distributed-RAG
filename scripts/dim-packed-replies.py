"""Check lossless reply replay and compare against the original fixed prefixes."""
import json
from pathlib import Path

root = Path("results/dim-study")
study = root / "spherical-global"


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


rows = read(study / "packed-replies.jsonl")
results = {(r["case"], r["method"]): r for r in rows}
assert len(results) == len(rows) == 40
controls = {
    r["limit"]: r for r in read(root / "spherical-global-local-k/k0.jsonl")
    if r["layout"] == "rotation" and r["method"] == "cutoff_base_common_midpoint"
}
lpt = next(r for r in read(study / "baselines.jsonl")
           if r["method"] == "lpt" and r["probes"] == 64 and r["workers"] == 8)
for r in rows:
    assert (r["global_k"], r["probes"], r["workers"], r["queries"]) == (1024, 64, 8, 3490)
    assert 10 <= r["min_hits"] <= r["mean_hits"] <= r["max_hits"] < 512
    assert r["mean_bytes"] <= r["max_bytes"] <= r["budget"]
    assert r["verified_hits"] == round(r["mean_hits"] * 8 * 3490)
    assert r["coverage"] == results[r["case"], "common_midpoint"]["coverage"]
    assert r["overlap"] <= r["coverage"] + 1e-10
for limit, old in controls.items():
    new = results[f"fixed_{limit}", "common_midpoint"]
    assert new["min_hits"] == new["max_hits"] == limit
    for metric in ("coverage", "overlap", "recall"):
        assert abs(new[metric] - old[metric]) < 1e-10
assert len(controls) == 4
assert results["route_lean", "common_midpoint"]["max_bytes"] < lpt["mean_fanout"] * (384*4 + 52)


def quality(r):
    return " / ".join(f"{100*r[k]:.2f}" for k in ("coverage", "overlap", "recall"))


print("# Lossless dimension-split replies at fixed query budgets\n")
print("8,841,823 documents, 3,490 queries, eight workers, fixed rotation, global spherical IVF "
      "K=1024 with 64 probes, Euclidean local scores. All ranks use one response per worker. "
      "The offline scan retained 512 hits per worker for independent prefix replays. Each replay "
      "decoded and checked every transmitted ID and FP32 bit pattern before ranking. "
      "Payload includes the encoded lists, actual packed reply lengths, 48 FP32 query coordinates "
      "and 52 modeled header bytes per worker. Transport overhead and latency were unmeasured.\n")
print("## Same prefixes and the original common midpoint\n")
print("| L | Original bytes | Packed mean bytes | Saved | Coverage / overlap / recall (%) |")
print("|---:|---:|---:|---:|---:|")
for limit in sorted(controls):
    r = results[f"fixed_{limit}", "common_midpoint"]
    print(f"| {limit} | {r['budget']:,} | {r['mean_bytes']:,.1f} | "
          f"{100*(1-r['mean_bytes']/r['budget']):.1f}% | {quality(r)} |")
print("\n## Spend the savings on longer ranked prefixes\n")
print("Each worker stops before its next complete hit would exceed its share of the cap. "
      "Both columns give coverage / overlap / labeled recall at 10 in percent.\n")
print("| IDs | Cap | Mean bytes | Max bytes | Hits/worker, mean (min–max) | Common midpoint | Distance scale, censored |")
print("|---|---:|---:|---:|---:|---:|---:|")
for case in ("route_10", "route_50", "route_100", "route_lean", "absolute_budget", "route_budget"):
    r = results[case, "common_midpoint"]
    ids = "24-bit absolute" if case == "absolute_budget" else "Route position"
    print(f"| {ids} | {r['budget']:,} | {r['mean_bytes']:,.1f} | {r['max_bytes']:,} | "
          f"{r['mean_hits']:.1f} ({r['min_hits']}–{r['max_hits']}) | {quality(r)} | "
          f"{quality(results[case, 'distance_censored'])} |")
print("\n## Paired changes versus the original fixed prefixes\n")
print("Each cap uses its original common-midpoint prefix as the reference. "
      "Changes and approximate 95% intervals use query-level paired standard errors in percentage points. "
      "These are exploratory comparisons on the existing evaluation set.\n")
print("| Cap | Method | Overlap change | Recall change |")
print("|---:|---|---:|---:|")
for limit, case in ((10, "route_10"), (50, "route_50"), (100, "route_100"), (150, "route_budget")):
    for method in ("common_midpoint", "distance_midpoint", "distance_censored", "list_prior"):
        r = results[case, method]
        diffs = []
        for metric in ("overlap", "recall"):
            d = r["vs_control"][metric]
            assert abs(d['delta'] - (r[metric]-controls[limit][metric])) < 1e-10
            diffs.append(f"{100*d['delta']:+.2f} ± {196*d['paired_se']:.2f}")
        print(f"| {r['budget']:,} | {method} | " + " | ".join(diffs) + " |")
print(f"\nThe previous LPT IVF run measured {100*lpt['overlap']:.2f}% overlap and "
      f"{100*lpt['recall']:.2f}% recall. With the same FP32 query and header model its requests "
      f"and headers alone average {lpt['mean_fanout']*(384*4+52):,.1f} bytes. "
      "The 12,672-byte case stays below this average even if list and reply data cost zero. "
      "No speed comparison was made.\n")
print("## Encoding and scoring\n")
print("Each route contains 64 ten-bit list numbers. The worker flattens those lists in shared order "
      "and uses the bit width of the largest possible offset. A uint32 mapping back to original IDs "
      "takes 35.37 MB at the coordinator. Absolute IDs dispense with that mapping. "
      "A two-byte count precedes the hits. Write the first ordered float key in full, then encode "
      "successive nonnegative key gaps with order-12 Exp-Golomb codes. Count byte padding per reply.\n")
print("The distance-scale estimator uses |cutoff| × √(2/48) as a local scale. This approximation "
      "comes from the relative standard deviation of squared distance under independent centered "
      "Gaussian coordinate differences of equal variance. The actual cutoff is an order statistic. "
      "The model uses the observed scores and the upper bounds on missing scores to infer a shared shift. "
      "The censored variant uses the resulting conditional estimate directly. The midpoint variant "
      "averages it with the cutoff. The list prior subtracts the gap from the best centroid similarity "
      "divided by eight for each missing contribution. All observed contributions stay exact.")
