"""Stage 08: FAISS baselines on the same vectors and queries, one index per process.

  flat   IndexFlatIP: exact search; also writes the exact top-100 ground truth used by the other runs
  ivf    IndexIVFFlat trained by FAISS with the same nlist, metric and training sample as the Spark build
  hnsw   IndexHNSWFlat, the graph baseline
  lists  our Spark-built (or single-machine) lists, loaded into IndexIVFFlat: same scanner as `ivf`,
         so differences come only from the clustering

One run records: build time, index size on disk, process memory, and for each nprobe / efSearch value
Recall@10, MRR@10, top-10 overlap with exact search, single-query latency (1 thread) and QPS.
Vectors are unit length, so inner product and squared L2 give the same ranking; L2 is used for the
IVF and HNSW indexes, inner product for the exact reference.

  python -m ivf.faiss_baselines --data-root ~/ivf-data --tag 1m --index flat
  python -m ivf.faiss_baselines --data-root ~/ivf-data --tag 1m --index ivf --k 1024
  python -m ivf.faiss_baselines --data-root ~/ivf-data --tag 1m --index lists --k 1024 --label spark
"""
from __future__ import annotations

import argparse
import json
import os
import tempfile
import time

import numpy as np

from . import evaluate
from .paths import Layout, join, load_config
from .sampling import hash01
from .timing import dir_size_mb, stage
from .train_kmeans import TRAIN_SALT, training_rows
from .vectors import load_matrix, load_queries

TOP_GT = 100


def training_mask(ids: np.ndarray, rows: int) -> np.ndarray:
    """The same training sample as stage 03 (rows below the hash threshold)."""
    if rows >= len(ids):
        return np.ones(len(ids), dtype=bool)
    frac = rows / len(ids)
    return np.fromiter((hash01(str(i), TRAIN_SALT) < frac for i in ids), dtype=bool, count=len(ids))


def index_file_mb(index) -> float:
    import faiss

    with tempfile.TemporaryDirectory(dir=os.environ.get("IVF_TMP")) as d:
        path = os.path.join(d, "index.faiss")
        faiss.write_index(index, path)
        return round(os.path.getsize(path) / 1e6, 1)


def to_ids(found: np.ndarray, ids: np.ndarray | None) -> np.ndarray:
    """Map FAISS positions to passage ids; -1 (nothing found) stays -1."""
    if ids is None:
        return found
    out = np.full_like(found, -1)
    ok = found >= 0
    out[ok] = ids[found[ok]]
    return out


def measure_search(index, queries: np.ndarray, ids: np.ndarray | None, k: int, threads: int, latency_queries: int,
                   repeats: int) -> dict:
    import faiss

    faiss.omp_set_num_threads(1)
    q1 = queries[:latency_queries]
    lat = []
    for i in range(len(q1)):
        t = time.perf_counter()
        index.search(q1[i:i + 1], k)
        lat.append((time.perf_counter() - t) * 1000)
    faiss.omp_set_num_threads(threads)
    secs, found = [], None
    for _ in range(repeats):
        t = time.perf_counter()
        _, found = index.search(queries, k)
        secs.append(time.perf_counter() - t)
    return {"found": to_ids(found, ids), "latency_p50_ms": round(float(np.percentile(lat, 50)), 3),
            "latency_p95_ms": round(float(np.percentile(lat, 95)), 3), "latency_mean_ms": round(float(np.mean(lat)), 3),
            "qps_mean": round(len(queries) / float(np.mean(secs)), 1),
            "qps_std": round(float(np.std([len(queries) / s for s in secs])), 1)}


def evaluate_found(found: np.ndarray, relevant: list[set[int]], exact: np.ndarray, k: int = 10) -> dict:
    return {"recall_at_10": round(evaluate.recall_at_k(found, relevant, k), 4),
            "mrr_at_10": round(evaluate.mrr_at_k(found, relevant, k), 4),
            "overlap_at_10": round(evaluate.overlap_at_k(found, exact, k), 4)}


def build_flat(x: np.ndarray):
    import faiss

    index = faiss.IndexFlatIP(x.shape[1])
    index.add(x)
    return index


def build_ivf(x: np.ndarray, ids: np.ndarray, k: int, train_mask: np.ndarray, niter: int, seed: int):
    import faiss

    quantizer = faiss.IndexFlatL2(x.shape[1])
    index = faiss.IndexIVFFlat(quantizer, x.shape[1], k, faiss.METRIC_L2)
    index.cp.niter = niter
    index.cp.seed = seed
    index.cp.max_points_per_centroid = 10**9  # the sample is already chosen; do not subsample again
    index.cp.min_points_per_centroid = 1
    index.train(x[train_mask])
    index.add_with_ids(x, ids)
    return index


def build_hnsw(x: np.ndarray, m: int, efc: int):
    import faiss

    index = faiss.IndexHNSWFlat(x.shape[1], m, faiss.METRIC_L2)
    index.hnsw.efConstruction = efc
    index.add(x)
    return index


def load_lists(index_dir: str, x_dim: int):
    """Our list shards as an IndexIVFFlat. Returns (index, total vectors)."""
    import faiss
    import pyarrow.parquet as pq

    with open(join(index_dir, "manifest.json"), encoding="utf-8") as f:
        man = json.load(f)
    cent = pq.read_table(join(index_dir, "centroids"))
    order = np.argsort(np.asarray(cent.column("cluster").to_pylist()))
    centers = np.asarray(cent.column("center").to_pylist(), dtype=np.float32)[order]
    if centers.shape != (man["k"], x_dim):
        raise RuntimeError(f"centroids have shape {centers.shape}, expected {(man['k'], x_dim)}")
    quantizer = faiss.IndexFlatL2(x_dim)
    quantizer.add(centers)
    index = faiss.IndexIVFFlat(quantizer, x_dim, man["k"], faiss.METRIC_L2)
    index.is_trained = True
    by_file: dict[str, list[dict]] = {}
    for l in man["lists"]:
        by_file.setdefault(l["file"], []).append(l)
    for file, lists in by_file.items():
        t = pq.read_table(join(index_dir, "lists", file), columns=["id", "cluster", "emb"])
        ids = np.asarray(t.column("id").to_pylist(), dtype=np.int64)
        vecs = t.column("emb").combine_chunks().flatten().to_numpy(zero_copy_only=False).astype(np.float32).reshape(len(t), -1)
        for l in lists:
            s = slice(l["start"], l["start"] + l["count"])
            v = np.ascontiguousarray(vecs[s])
            i = np.ascontiguousarray(ids[s])
            index.invlists.add_entries(l["cluster"], len(i), faiss.swig_ptr(i), faiss.swig_ptr(v.view(np.uint8)))
    total = sum(l["count"] for l in man["lists"])
    index.ntotal = total
    return index, total, man


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", default=os.environ.get("IVF_DATA_ROOT"))
    ap.add_argument("--config", default=None)
    ap.add_argument("--log", default=None)
    ap.add_argument("--model", default=None)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--index", required=True, choices=["flat", "ivf", "hnsw", "lists"])
    ap.add_argument("--label", default=None, help="name in the metrics, e.g. spark or single_machine (for --index lists)")
    ap.add_argument("--k", type=int, default=None, help="nlist")
    ap.add_argument("--index-tag", default=None, help="index directory tag (default: --tag)")
    ap.add_argument("--train-rows", type=int, default=None)
    ap.add_argument("--niter", type=int, default=None)
    ap.add_argument("--hnsw-m", type=int, default=32)
    ap.add_argument("--ef-construction", type=int, default=200)
    ap.add_argument("--nprobe", type=int, nargs="*", default=None)
    ap.add_argument("--ef-search", type=int, nargs="*", default=[16, 32, 64, 128, 256])
    ap.add_argument("--threads", type=int, default=8, help="threads for building and for the QPS measurement")
    ap.add_argument("--latency-queries", type=int, default=1000)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--qrels-split", default=None)
    ap.add_argument("--no-disk-size", action="store_true")
    args = ap.parse_args(argv)
    if not args.data_root:
        ap.error("--data-root or $IVF_DATA_ROOT is required")

    import faiss

    cfg = load_config(args.config)
    ev, km = cfg.get("eval", {}), cfg.get("kmeans", {})
    model = args.model or cfg.get("embedding", {}).get("model")
    k = args.k or km.get("k", 4096)
    lay = Layout(args.data_root)
    top_k = ev.get("top_k", 10)
    split = args.qrels_split or ev.get("qrels_split", "dev")
    gt_dir = lay.gt(model) + (f"-{args.tag}" if args.tag else "")
    common = dict(index=args.index, label=args.label or args.index, model=model, tag=args.tag, threads=args.threads)
    faiss.omp_set_num_threads(args.threads)

    with stage("baseline_load", args.log, **common) as rec:
        ids, x = load_matrix(lay.emb(model, args.tag))
        rec["rows"] = len(ids)
        rec["vector_mb"] = round(x.nbytes / 1e6, 1)
    qids, queries = load_queries(lay.query_emb(model))
    qrels = evaluate.read_qrels(lay.qrels(split))
    relevant = evaluate.relevant_lists(qids, qrels, {str(i) for i in ids})
    exact_path = join(gt_dir, "exact_top100.npz")

    with stage("baseline_build", args.log, k=k if args.index in ("ivf", "lists") else None, **common) as rec:
        idmap = None
        if args.index == "flat":
            index, idmap = build_flat(x), ids
        elif args.index == "ivf":
            mask = training_mask(ids, training_rows(len(ids), k, args.train_rows or km.get("train_sample", 10**6)))
            rec["rows_train"] = int(mask.sum())
            rec["niter"] = args.niter or km.get("max_iter", 20)
            index = build_ivf(x, ids, k, mask, rec["niter"], km.get("seed", 42))
        elif args.index == "hnsw":
            rec.update(m=args.hnsw_m, ef_construction=args.ef_construction)
            index, idmap = build_hnsw(x, args.hnsw_m, args.ef_construction), ids
        else:
            index, total, man = load_lists(lay.index(model, k, args.index_tag or args.tag), x.shape[1])
            rec["rows"] = total
            rec["list_stats"] = man["stats"]
            if total != len(ids):
                raise RuntimeError(f"lists hold {total} vectors, embeddings hold {len(ids)}")
        rec["rows"] = len(ids)
        rec["index_mb"] = None if args.no_disk_size else index_file_mb(index)

    if args.index == "flat":
        with stage("exact_gt", args.log, **common) as rec:
            faiss.omp_set_num_threads(args.threads)
            _, pos = index.search(queries, TOP_GT)
            exact = to_ids(pos, ids)
            os.makedirs(gt_dir, exist_ok=True)
            np.savez(exact_path, ids=exact, qids=np.asarray(qids))
            rec["rows"] = len(queries)
    else:
        exact = np.load(exact_path)["ids"]

    sweep = [None]
    if args.index in ("ivf", "lists"):
        sweep = [("nprobe", v) for v in (args.nprobe or ev.get("nprobe", [1, 2, 4, 8, 16, 32, 64, 128])) if v <= k]
    elif args.index == "hnsw":
        sweep = [("ef_search", v) for v in args.ef_search]
    results = []
    for param in sweep:
        meta = {} if param is None else {param[0]: param[1]}
        if param and param[0] == "nprobe":
            index.nprobe = param[1]
        elif param and param[0] == "ef_search":
            index.hnsw.efSearch = param[1]
        with stage("baseline_search", args.log, k=k if args.index in ("ivf", "lists") else None, queries=len(queries),
                   latency_queries=min(args.latency_queries, len(queries)), repeats=args.repeats, **common, **meta) as rec:
            m = measure_search(index, queries, idmap, top_k, args.threads, args.latency_queries, args.repeats)
            found = m.pop("found")
            rec.update(m)
            rec.update(evaluate_found(found, relevant, exact, top_k))
            rec["answerable_queries"] = sum(1 for r in relevant if r)
        results.append({**meta, **{key: rec[key] for key in ("recall_at_10", "mrr_at_10", "overlap_at_10", "latency_p50_ms", "qps_mean")}})
    print(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
