"""Check identical lossless coding across placements and report byte budgets."""
import json
from pathlib import Path

root = Path("results/dim-study/spherical-global")


def read(name):
    return list(map(json.loads, (root / f"{name}.jsonl").read_text().splitlines()))


rows = read("fair-replies")
results = {(r["case"], r["method"]): r for r in rows}
assert len(results) == len(rows) == 39
old = {(r["case"], r["method"]): r for r in read("packed-replies")}
refs = {r["method"]: r for r in read("baselines")
        if r["workers"] == 8 and r["probes"] in (0, 64)}
names = {"doc_split": "Doc split", "ivf_lpt": "IVF whole lists (LPT)",
         "ivf_striped": "IVF striped"}
baselines = {m: results["baseline", m] for m in names}
for name, ref in zip(names, ("exhaustive_doc_split", "lpt", "striped")):
    r, prev = baselines[name], refs[ref]
    for k in ("overlap", "recall", "mean_fanout", "probes"):
        assert abs(r[k] - prev[k]) < 1e-10
    if r["probes"]:
        assert r["ordered_id_sha256"] == prev["ordered_id_sha256"]
    # The original spherical run used eight-byte IDs.
    assert abs(r["raw_bytes"] - (prev["modeled_bytes"] - 40 * r["mean_fanout"])) < 1e-8

for key, r in results.items():
    assert (r["queries"], r["workers"], r["global_k"]) == (3490, 8, 1024)
    active = r.get("mean_fanout", 8)
    query = 1536 if r["case"] == "baseline" else 192
    assert r["verified_hits"] == round(r["queries"] * active * r["mean_hits"])
    expected = active * (query + 52 + r["payload_per_worker"]) + r["route_bytes"]
    assert abs(r["mean_bytes"] - expected) < 1e-8
    padding = (r["payload_per_worker"] * 8 - 16
               - r["mean_hits"] * (r["id_bits_per_hit"] + r["score_bits_per_hit"]))
    assert -1e-8 <= padding <= 7 + 1e-8
    if key in old:
        for field in ("mean_bytes", "mean_hits", "coverage", "overlap", "recall"):
            assert r[field] == old[key][field]
    if r["case"] != "baseline":
        assert r["mean_bytes"] <= r["max_bytes"] <= r["budget"]
        assert 0 < r["min_hits"] <= r["max_hits"] < 512
        assert r["overlap"] <= r["coverage"] + 1e-10


def dim(case, method="distance_censored"):
    return results[case, method]


print("# Lossless worker responses across retrieval methods\n")
print("8,841,823 documents, 3,490 queries, 8 workers. All IVF runs use spherical K=1024 "
      "and 64 probes. Dimension workers score rotated 48-dimensional slices by squared "
      "Euclidean distance. Full-vector workers score 384-dimensional vectors by dot product. "
      "Each active baseline worker returns its best ten across all selected lists combined. "
      "Both IVF placements reproduce the earlier ordered top-ten digest. Exhaustive search "
      "reproduces the reference overlap and recall. Every decoded ID and FP32 score was "
      "checked bit for bit. This experiment models one round locally and excludes transport "
      "overhead, latency and codec runtime.\n")
print("## Mean payload by method\n")
print("Raw candidates use uint32 IDs and FP32 scores. Packed IDs index the worker's own "
      "scanned documents. Scores use a full first key and order-12 Exp-Golomb gaps. "
      "Reply bytes per active worker include a two-byte count and byte padding. "
      "Per-query totals include 52 header bytes per active worker, uncompressed FP32 query "
      "coordinates, route IDs (32 bits raw, 10 bits packed, padded per worker) and replies.\n")
print("| Method | Hits/worker | Bits/ID | Bits/score | Raw reply B | Packed reply B | Reply saving | Packed routes B/query | Raw total B/query | Packed total B/query |")
print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
for label, r in [(names[m], b) for m, b in baselines.items()] + [
        ("Dim split", dim(f"fixed_{k}")) for k in (10, 50, 100, 150)]:
    raw = 8 * r["mean_hits"]
    reply = r["payload_per_worker"]
    total = r.get("raw_bytes", r.get("budget"))
    print(f"| {label} | {r['mean_hits']:.0f} | {r['id_bits_per_hit']:.2f} | "
          f"{r['score_bits_per_hit']:.2f} | {raw:,.0f} | {reply:,.2f} | "
          f"{100*(1-reply/raw):.2f}% | {r['route_bytes']:.2f} | {total:,.1f} | {r['mean_bytes']:,.1f} |")
print("\nDoc split uses shard offsets. IVF uses offsets in the probed lists assigned to each "
      "worker. Striped IVF keeps every eighth entry within each list. Dimension workers "
      "scan all probed IDs. IVF and dimension decoding assume a shared list order and a "
      "coordinator mapping from list positions to document IDs.\n")
print("## Retrieval at comparable budgets\n")
print("Dimension workers each receive one eighth of a baseline's mean total byte budget, "
      "rounded down to a whole byte. Each stops before the first hit that would exceed "
      "its share. The response-only row caps the candidate packet at the mean LPT "
      "response bytes per provisioned worker, rounded down. Fixed caps leave unused space. "
      "The previous 13,600-byte cap is included for context.\n")
print("| Method or dimension budget | Hits/worker | Reply B/worker | Total B/query | Overlap@10 | Labeled recall@10 |")
print("|---|---:|---:|---:|---:|---:|")


def show(label, r):
    print(f"| {label} | {r['mean_hits']:.2f} | {r['payload_per_worker']:,.2f} | "
          f"{r['mean_bytes']:,.1f} | {100*r['overlap']:.2f}% | {100*r['recall']:.2f}% |")


for m, case in zip(names, ("match_doc", "match_ivf", "match_striped")):
    b = baselines[m]
    assert 0 <= b["mean_bytes"] - dim(case)["budget"] < 8
    show(names[m], b)
    show("Dim split at " + names[m] + " total budget", dim(case))
lpt = baselines["ivf_lpt"]
limit = int(lpt["payload_per_worker"] * lpt["mean_fanout"] / 8)
assert dim("match_ivf_reply")["budget"] == 8 * (52 + 192 + 80 + limit)
show(f"Dim split at LPT reply cap ({limit} B)", dim("match_ivf_reply"))
show("Dim split at 13,600 B", dim("route_budget"))
print("\nDimension rows use the same distance-scale censored estimator throughout. "
      "Overlap measures agreement with the exhaustive top ten. Recall uses the labeled "
      "relevant documents. The JSONL also includes the three other ranking variants. "
      "Longer prefixes can have smaller average score gaps. Compare top-ten packets "
      "when isolating the effect of placement on compression.")
