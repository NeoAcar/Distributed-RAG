"""Single-machine reference: build the same IVF-Flat lists in batched NumPy, without Spark.

Same input vectors, training sample rule, k, iteration limit, list format (shards + manifest) as the
Spark path, so build time, memory and retrieval quality can be compared. Matrix products use the
BLAS of NumPy with as many threads as OPENBLAS_NUM_THREADS allows.

  OPENBLAS_NUM_THREADS=8 python -m ivf.single_machine --data-root ~/ivf-data --tag 1m --k 1024
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .assign import nearest
from .build_lists import list_stats, make_manifest
from .paths import Layout, join, load_config
from .timing import dir_size_mb, stage
from .train_kmeans import TRAIN_SALT, training_rows
from .vectors import load_matrix


def center_sq(c: np.ndarray) -> np.ndarray:
    return np.einsum("ij,ij->i", c, c)


def lloyd(x: np.ndarray, k: int, max_iter: int, seed: int, tol: float, batch: int = 50_000) -> tuple[np.ndarray, int, float, list[float]]:
    """Full-batch Lloyd iterations with random initial centers; the data is processed in blocks.

    Stops like MLlib: when no center moved further than `tol` (distance), or after max_iter.
    Returns (centers, iterations, cost, seconds per iteration).
    """
    n, d = x.shape
    rng = np.random.default_rng(seed)
    c = x[np.sort(rng.choice(n, k, replace=False))].astype(np.float32, copy=True)
    cost = float("inf")
    secs: list[float] = []
    for it in range(1, max_iter + 1):
        t0 = time.perf_counter()
        sums = np.zeros((k, d), dtype=np.float64)
        counts = np.zeros(k, dtype=np.int64)
        csq = center_sq(c)
        cost = 0.0
        for s in range(0, n, batch):
            xb = x[s:s + batch]
            lab, best = nearest_with_score(xb, c, csq)
            cost += float(np.sum(1.0 - best))  # |x|^2 = 1, so squared distance = 1 - (2 x.c - |c|^2)
            order = np.argsort(lab, kind="stable")
            ls = lab[order]
            starts = np.flatnonzero(np.r_[True, ls[1:] != ls[:-1]])
            sums[ls[starts]] += np.add.reduceat(xb[order], starts, axis=0, dtype=np.float64)
            counts += np.bincount(lab, minlength=k)
        new = c.copy()
        ok = counts > 0
        new[ok] = (sums[ok] / counts[ok, None]).astype(np.float32)
        moved = float(np.max(np.linalg.norm(new - c, axis=1)))
        c = new
        secs.append(time.perf_counter() - t0)
        if moved <= tol:
            break
    return c, it, cost, secs


def nearest_with_score(x: np.ndarray, c: np.ndarray, csq: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Nearest center and its score 2 x.c - |c|^2 (larger is closer)."""
    s = x @ c.T
    s *= 2.0
    s -= csq
    lab = s.argmax(axis=1).astype(np.int32)
    return lab, s[np.arange(len(x)), lab]


def assign_all(x: np.ndarray, c: np.ndarray, batch: int = 50_000) -> np.ndarray:
    csq = center_sq(c)
    out = np.empty(len(x), dtype=np.int32)
    for s in range(0, len(x), batch):
        out[s:s + batch] = nearest(x[s:s + batch], c, csq)
    return out


def write_lists(out_dir: str, ids: np.ndarray, x: np.ndarray, lab: np.ndarray, k: int, shards: int) -> list[dict]:
    """Same layout as stage 05: shards split by contiguous cluster ranges, sorted by (cluster, id)."""
    os.makedirs(join(out_dir, "lists"), exist_ok=True)
    order = np.lexsort((ids, lab))
    lab, ids, x = lab[order], ids[order], x[order]
    bounds = np.linspace(0, k, shards + 1).astype(int)
    counts: list[dict] = []
    for j in range(shards):
        lo, hi = np.searchsorted(lab, [bounds[j], bounds[j + 1]])
        if hi <= lo:
            continue
        name = f"part-{j:05d}.parquet"
        part_lab, part_x = lab[lo:hi], x[lo:hi]
        offsets = pa.array(np.arange(0, (hi - lo + 1) * x.shape[1], x.shape[1], dtype=np.int32))
        table = pa.table({
            "id": pa.array([str(i) for i in ids[lo:hi]], type=pa.string()),
            "cluster": pa.array(part_lab, type=pa.int32()),
            "emb": pa.ListArray.from_arrays(offsets, pa.array(part_x.reshape(-1), type=pa.float32())),
        })
        pq.write_table(table, join(out_dir, "lists", name), compression="zstd")
        u, n = np.unique(part_lab, return_counts=True)
        counts += [{"file": name, "cluster": int(a), "count": int(b)} for a, b in zip(u, n)]
    return make_manifest(counts)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", default=os.environ.get("IVF_DATA_ROOT"))
    ap.add_argument("--config", default=None)
    ap.add_argument("--log", default=None)
    ap.add_argument("--model", default=None)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--k", type=int, default=None)
    ap.add_argument("--train-rows", type=int, default=None)
    ap.add_argument("--max-iter", type=int, default=None)
    ap.add_argument("--tol", type=float, default=1e-4)
    ap.add_argument("--shards", type=int, default=None)
    ap.add_argument("--out-tag", default=None, help="index directory tag (default: <tag>-single)")
    args = ap.parse_args(argv)
    if not args.data_root:
        ap.error("--data-root or $IVF_DATA_ROOT is required")

    cfg = load_config(args.config)
    km = cfg.get("kmeans", {})
    model = args.model or cfg.get("embedding", {}).get("model")
    k = args.k or km.get("k", 4096)
    lay = Layout(args.data_root)
    out = lay.index(model, k, args.out_tag or ((args.tag + "-single") if args.tag else "single"))
    threads = os.environ.get("OPENBLAS_NUM_THREADS")
    meta = dict(k=k, model=model, tag=args.tag, blas_threads=threads)
    max_iter = args.max_iter or km.get("max_iter", 20)
    seed, shards = km.get("seed", 42), args.shards or cfg.get("index", {}).get("list_shards", 64)

    with stage("single_load", args.log, **meta) as rec:
        ids, x = load_matrix(lay.emb(model, args.tag))
        rec["rows"] = len(ids)
        rec["vector_mb"] = round(x.nbytes / 1e6, 1)
    from .sampling import hash01

    rows = training_rows(len(ids), k, args.train_rows or km.get("train_sample", 10**6))
    frac = rows / len(ids)
    mask = np.fromiter((hash01(str(i), TRAIN_SALT) < frac for i in ids), dtype=bool, count=len(ids)) if rows < len(ids) else np.ones(len(ids), bool)
    with stage("single_kmeans", args.log, rows_train=int(mask.sum()), max_iter=max_iter, seed=seed, tol=args.tol, **meta) as rec:
        c, its, cost, secs = lloyd(x[mask], k, max_iter, seed, args.tol)
        rec.update(rows=int(mask.sum()), iterations=its, training_cost=round(cost, 3),
                   seconds_per_iteration=round(float(np.mean(secs)), 3))
    with stage("single_assign", args.log, **meta) as rec:
        lab = assign_all(x, c)
        rec["rows"] = len(lab)
    with stage("single_lists", args.log, shards=shards, **meta) as rec:
        lists = write_lists(out, ids, x, lab, k, shards)
        rec["rows"] = len(lab)
    counts = np.zeros(k, dtype=np.int64)
    for l in lists:
        counts[l["cluster"]] = l["count"]
    stats = list_stats(counts)
    os.makedirs(join(out, "centroids"), exist_ok=True)
    pq.write_table(pa.table({"cluster": pa.array(np.arange(k, dtype=np.int32)),
                             "center": pa.array([r.astype(np.float64).tolist() for r in c])}),
                   join(out, "centroids", "part-00000.parquet"))
    with open(join(out, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump({"k": k, "variant": "single_machine", "shards": shards, "dim": x.shape[1],
                   "metric": "squared L2 on unit vectors", "stats": stats, "lists": lists}, f)
    with stage("single_total", args.log, **meta) as rec:
        rec["rows"] = len(lab)
        rec.update(stats)
        rec["disk_mb"] = dir_size_mb(join(out, "lists"))
    print(json.dumps({"iterations": its, "cost": cost, **stats}, indent=2))


if __name__ == "__main__":
    main()
