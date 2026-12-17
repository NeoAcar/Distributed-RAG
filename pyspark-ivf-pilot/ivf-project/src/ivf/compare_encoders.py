"""Compare two encoders on the same corpus subset with exact search, with a paired confidence interval.

Reads the already computed embeddings of each model (tag) and the dev queries, searches exactly with
IndexFlatIP, and reports Recall@10 / MRR@10 per model plus the difference with a 95% bootstrap
interval over queries.

  python -m ivf.compare_encoders --data-root ~/ivf-data --tag 1m --models A B
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

from . import evaluate
from .paths import Layout, load_config
from .timing import stage
from .vectors import load_matrix, load_queries


def per_query(found: np.ndarray, relevant: list[set[int]], k: int = 10) -> tuple[np.ndarray, np.ndarray]:
    """(recall@k, reciprocal rank) per query; only queries that have a relevant passage."""
    rec, rr = [], []
    for i, rel in enumerate(relevant):
        if not rel:
            continue
        top = found[i, :k].tolist()
        rec.append(len(rel.intersection(top)) / len(rel))
        rr.append(next((1.0 / r for r, d in enumerate(top, start=1) if d in rel), 0.0))
    return np.asarray(rec), np.asarray(rr)


def paired_interval(a: np.ndarray, b: np.ndarray, resamples: int = 10000, seed: int = 0) -> tuple[float, float, float]:
    """Mean of b - a with a 95% percentile bootstrap interval over queries."""
    d = b - a
    rng = np.random.default_rng(seed)
    means = np.concatenate([d[rng.integers(0, len(d), size=(n, len(d)))].mean(axis=1)
                            for n in [len(c) for c in np.array_split(np.arange(resamples), max(1, resamples // 200))]])
    return float(d.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", default=os.environ.get("IVF_DATA_ROOT"))
    ap.add_argument("--config", default=None)
    ap.add_argument("--log", default=None)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--models", nargs=2, required=True)
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args(argv)
    import faiss

    cfg = load_config(args.config)
    lay = Layout(args.data_root)
    faiss.omp_set_num_threads(args.threads)
    qrels = evaluate.read_qrels(lay.qrels(cfg.get("eval", {}).get("qrels_split", "dev")))
    results, perq = {}, {}
    for model in args.models:
        ids, x = load_matrix(lay.emb(model, args.tag))
        qids, q = load_queries(lay.query_emb(model))
        relevant = evaluate.relevant_lists(qids, qrels, {str(i) for i in ids})
        index = faiss.IndexFlatIP(x.shape[1])
        index.add(x)
        _, pos = index.search(q, 10)
        found = np.where(pos >= 0, ids[pos], -1)
        perq[model] = per_query(found, relevant)
        results[model] = {"recall_at_10": round(float(perq[model][0].mean()), 4), "mrr_at_10": round(float(perq[model][1].mean()), 4),
                          "queries": len(perq[model][0]), "corpus": len(ids)}
        del index, x
    a, b = args.models
    diff = {}
    for name, j in (("recall_at_10", 0), ("mrr_at_10", 1)):
        mean, lo, hi = paired_interval(perq[a][j], perq[b][j])
        diff[name] = {"mean_diff_second_minus_first": round(mean, 4), "ci95": [round(lo, 4), round(hi, 4)]}
    with stage("encoder_compare", args.log, tag=args.tag, models=args.models) as rec:
        rec["rows"] = results[a]["corpus"]
        rec["results"] = results
        rec["paired_difference"] = diff
    print(json.dumps({"results": results, "paired_difference": diff}, indent=2))


if __name__ == "__main__":
    main()
