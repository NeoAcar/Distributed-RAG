"""Print every number used in the progress report from the metric logs (traceability check).

  python collect_numbers.py [logs-dir]
Every value in the report text/tables must appear here; compare against progress_report.tex.
"""
from __future__ import annotations

import json
import pathlib
import statistics as st
import sys

HERE = pathlib.Path(__file__).resolve().parent
LOGS = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "results"  # copies of ../ivf-project/logs


def load(name):
    path = LOGS / name
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()] if path.exists() else []


M = load("metrics.jsonl")


def recs(stage, **match):
    return [r for r in M if r["stage"] == stage and r.get("status") == "ok" and all(r.get(k) == v for k, v in match.items())]


def last(stage, **match):
    found = recs(stage, **match)
    return found[-1] if found else None


def show(title, d):
    print(f"\n== {title}")
    for k, v in d.items():
        print(f"   {k}: {v}")


def ms(v):
    return f"{st.mean(v):.2f} ± {st.stdev(v):.2f} (n={len(v)})" if len(v) > 1 else f"{v[0]:.2f}"


def main() -> None:
    a = last("audit")
    show("audit (full corpus, local[8])", {k: a[k] for k in ("rows_in", "missing_id", "empty_text", "duplicate_id_groups", "duplicate_text_groups",
                                                             "duplicate_text_extra_rows", "words_mean", "words_p50", "words_p95", "words_p99", "words_max", "total_chars")})
    show("audit clean write", {"seconds": last("audit_write_clean")["seconds"]})
    scale = {}
    for r in load("audit_scaling.jsonl"):
        scale.setdefault(r["default_parallelism"], []).append(r["seconds"])
    base = st.mean(scale[1])
    show("audit thread scaling", {f"{t} threads": f"{ms(v)} s, speed-up {base / st.mean(v):.2f}x" for t, v in sorted(scale.items())})
    show("load RAM (full corpus / 1M vectors)", {f"{r['what']}": f"data {r['data_mb']} MB, process peak {r['tree_peak_mb']} MB, rss after {r['rss_after_mb']} MB" for r in recs("load_ram")})
    subs = {r["output"].split("/")[-1]: r for r in recs("subset")}
    show("subsets", {n: f"rows {r['rows']}, relevant {r['relevant_in_subset']}/{r['relevant_total']}" for n, r in subs.items()})
    show("embedding", {f"{r['model'].split('/')[-1]} {r['output'].split('/')[-1]}": f"{r['rows']} rows in {r['seconds']} s = {r['rows_per_s']} rows/s" for r in recs("embed_corpus")})
    pilot = {}
    for r in M:
        if r["stage"] == "baseline_search" and r.get("tag") == "pilot" and r.get("label") == "exact":
            pilot[r["model"].split("/")[-1]] = {k: r[k] for k in ("recall_at_10", "mrr_at_10")}
    show("pilot encoder comparison (100k, exact)", pilot)
    ec = last("encoder_compare")
    show("encoder comparison (1M, exact)", {"results": ec["results"], "paired": ec["paired_difference"]})
    for r in recs("kmeans_fit"):
        show(f"KMeans fit k={r['k']} engine={r.get('engine', 'mllib')} rows_train={r['rows_train']}",
             {k: r[k] for k in ("iterations", "seconds", "seconds_per_iteration", "training_cost", "clusters_empty", "cluster_min", "cluster_max") if k in r})
    for k in (1024, 4096):
        for v in ("mllib", "arrow"):
            xs = [r["seconds"] for r in M if r["stage"] == "assign" and r.get("status") == "ok" and r["sink"] == "noop" and r["variant"] == v and r["k"] == k]
            if xs:
                show(f"assign noop k={k} {v}", {"runs": [round(x, 2) for x in xs], "warm mean (runs 2..)": ms(xs[1:]) if len(xs) > 1 else "-"})
    ac = last("assign_compare", k=1024)
    show("variant agreement", {"agreement": ac["agreement"], "different": ac["different"], "rows": ac["rows"]})
    for r in recs("lists_write"):
        print("   lists_write", r["output"], r["rows"], r["seconds"])
    for r in recs("lists_manifest"):
        print("   manifest", "k", r["k"], "variant", r["variant"], {k: r[k] for k in ("imbalance", "list_min", "list_max", "list_p50", "lists_nonempty", "disk_mb")})
    for r in recs("single_kmeans"):
        show("single-machine NumPy KMeans", {k: r[k] for k in ("iterations", "seconds", "seconds_per_iteration", "training_cost")})
    for st_name in ("single_load", "single_assign", "single_lists"):
        r = last(st_name)
        print("  ", st_name, r["seconds"], "s")
    for label in ("exact", "faiss", "spark", "single", "spark_arrow", "hnsw"):
        for r in [x for x in M if x["stage"] == "baseline_build" and x.get("label") == label and x.get("tag") == "1m"]:
            print("   build", label, {k: r[k] for k in ("k", "seconds", "index_mb", "rows_train") if r.get(k) is not None})
    for w in (1, 2):
        sw = {}
        for r in load(f"standalone_w{w}.jsonl"):
            sw.setdefault(r["stage"], []).append(r["seconds"])
        show(f"standalone {w} worker(s)", {k: [round(x, 1) for x in v] for k, v in sw.items()})


if __name__ == "__main__":
    main()
