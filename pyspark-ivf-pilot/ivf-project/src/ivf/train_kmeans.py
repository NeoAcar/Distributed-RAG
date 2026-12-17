"""Stage 03: train the coarse quantiser in Spark on a sample of the vectors.

Two engines: `mllib` (pyspark.ml KMeans, the reference) and `arrow` (the same Lloyd iteration written with
mapInArrow and BLAS, see ivf.kmeans_arrow). Both use the same sample, seed, k and iteration limit.

Vectors are unit length, so squared L2 distance and cosine give the same order; KMeans runs with
squared L2. Writes, next to each other in index/<model>[-tag]/k=<k>/:
  centroids/     Parquet (cluster int, center array<double>), one row per centroid
  kmeans_model/  the MLlib model, for the `mllib` variant of stage 04 (engine mllib only)
  kmeans.json    parameters and training results

  python -m ivf.train_kmeans --data-root ~/ivf-data --master local[8] --tag 1m --k 1024 [--engine arrow]
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np

from .paths import Layout, join, load_config
from .sampling import hash01_col
from .spark import add_spark_args, get_spark, parse_conf, write_text
from .timing import spark_info, stage

TRAIN_SALT = "train"
ENGINES = ("mllib", "arrow")


def training_rows(total: int, k: int, limit: int, per_centroid: int = 256) -> int:
    """Training sample size: FAISS uses at most 256 points per centroid, and so do we."""
    return min(total, limit, k * per_centroid)


def sample_rows(df, rows: int, total: int):
    """The training sample: ids below the hash threshold (same rule everywhere)."""
    from pyspark.sql import functions as F

    return df.where(hash01_col(F.col("id"), TRAIN_SALT) < rows / total) if rows < total else df


def load_features(df, rows: int, total: int):
    """The sampled vectors as an MLlib `features` column."""
    from pyspark.ml.functions import array_to_vector
    from pyspark.sql import functions as F

    return sample_rows(df, rows, total).select(array_to_vector(F.col("emb").cast("array<double>")).alias("features"))


def write_centroids(spark, centers, uri: str) -> None:
    rows = [(i, [float(v) for v in c]) for i, c in enumerate(centers)]
    spark.createDataFrame(rows, "cluster int, center array<double>").coalesce(1).write.mode("overwrite").parquet(uri)


def _finish_arrow(spark, feats, out_uri: str, params: dict, info: dict, n_train: int, total: int, log: str | None) -> dict:
    from .kmeans_arrow import initial_centers, lloyd_spark

    k = params["k"]
    with stage("kmeans_fit", log, output=out_uri, rows_train=n_train, **params, **info) as rec:
        t0 = time.perf_counter()
        c0 = initial_centers(feats, k, params["seed"])
        rec["init_seconds"] = round(time.perf_counter() - t0, 3)
        res = lloyd_spark(spark, feats, c0, params["max_iter"], params["tol"])
        rec["rows"] = n_train
        rec["iterations"] = res["iterations"]
        rec["seconds_per_iteration"] = round(float(np.mean(res["seconds"])), 3)
        rec["training_cost"] = round(float(res["cost"]), 3)
        counts = res["counts"]
        rec["clusters_empty"] = int((counts == 0).sum())
        rec["cluster_max"] = int(counts.max())
        rec["cluster_min"] = int(counts.min())
    with stage("kmeans_save", log, output=out_uri, k=k, **info) as rec:
        write_centroids(spark, res["centers"], join(out_uri, "centroids"))
        meta = {**params, "rows_total": total, "rows_train": n_train, "iterations": res["iterations"],
                "training_cost": float(res["cost"]), "spark_version": info["spark_version"]}
        write_text(spark, join(out_uri, "kmeans.json"), json.dumps(meta, indent=2))
        rec["rows"] = k
    feats.unpersist()
    return meta


def run(spark, emb_uri: str, out_uri: str, k: int, train_rows: int, max_iter: int, seed: int, init_mode: str,
        tol: float, solver: str, block_mb: float, log: str | None, engine: str = "mllib") -> dict:
    from pyspark import StorageLevel
    from pyspark.ml.clustering import KMeans

    if engine not in ENGINES:
        raise ValueError(f"engine must be one of {ENGINES}, got {engine!r}")
    params = dict(engine=engine, k=k, max_iter=max_iter, seed=seed, init_mode=init_mode if engine == "mllib" else "hash",
                  tol=tol, solver=solver if engine == "mllib" else None, block_mb=block_mb if engine == "mllib" else None,
                  train_rows_requested=train_rows)
    info = spark_info(spark)

    with stage("kmeans_load", log, output=out_uri, **params, **info) as rec:
        df = spark.read.parquet(emb_uri).select("id", "emb")
        total = df.count()
        rec["rows_total"] = total
        rows = training_rows(total, k, train_rows)
        feats = load_features(df, rows, total) if engine == "mllib" else sample_rows(df, rows, total)
        feats = feats.persist(StorageLevel.MEMORY_AND_DISK)
        n_train = feats.count()  # materialises the cache
        rec["rows"] = n_train

    if engine == "arrow":
        return _finish_arrow(spark, feats, out_uri, params, info, n_train, total, log)

    with stage("kmeans_fit", log, output=out_uri, rows_train=n_train, **params, **info) as rec:
        km = KMeans(featuresCol="features", k=k, initMode=init_mode, maxIter=max_iter, seed=seed, tol=tol,
                    distanceMeasure="euclidean", solver=solver, maxBlockSizeInMB=block_mb)
        t0 = time.perf_counter()
        model = km.fit(feats)
        fit_seconds = time.perf_counter() - t0
        summary = model.summary
        rec["rows"] = n_train
        rec["iterations"] = summary.numIter
        rec["seconds_per_iteration"] = round(fit_seconds / max(summary.numIter, 1), 3)
        rec["training_cost"] = summary.trainingCost
        sizes = np.asarray(summary.clusterSizes, dtype=np.int64)
        rec["clusters_empty"] = int((sizes == 0).sum())
        rec["cluster_max"] = int(sizes.max())
        rec["cluster_min"] = int(sizes.min())

    with stage("kmeans_save", log, output=out_uri, k=k, **info) as rec:
        model.write().overwrite().save(join(out_uri, "kmeans_model"))
        write_centroids(spark, model.clusterCenters(), join(out_uri, "centroids"))
        meta = {**params, "rows_total": total, "rows_train": n_train, "iterations": int(summary.numIter),
                "training_cost": summary.trainingCost, "spark_version": info["spark_version"]}
        write_text(spark, join(out_uri, "kmeans.json"), json.dumps(meta, indent=2))
        rec["rows"] = k
    feats.unpersist()
    return meta


def main(argv=None) -> None:
    ap = add_spark_args(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    ap.add_argument("--model", default=None)
    ap.add_argument("--tag", default=None, help="embedding tag, e.g. 1m (default: full corpus)")
    ap.add_argument("--k", type=int, default=None)
    ap.add_argument("--train-rows", type=int, default=None, help="upper limit for the training sample")
    ap.add_argument("--max-iter", type=int, default=None)
    ap.add_argument("--tol", type=float, default=1e-4)
    ap.add_argument("--engine", choices=ENGINES, default="mllib")
    ap.add_argument("--solver", choices=["auto", "row", "block"], default="auto")
    ap.add_argument("--block-mb", type=float, default=0.0, help="maxBlockSizeInMB (0 = MLlib default)")
    ap.add_argument("--out-tag", default=None, help="suffix for the index directory (default: --tag)")
    args = ap.parse_args(argv)
    if not args.data_root:
        ap.error("--data-root or $IVF_DATA_ROOT is required")

    cfg = load_config(args.config)
    km = cfg.get("kmeans", {})
    model = args.model or cfg.get("embedding", {}).get("model")
    k = args.k or km.get("k", 4096)
    lay = Layout(args.data_root)
    out = lay.index(model, k, args.out_tag if args.out_tag is not None else args.tag)

    spark = get_spark("ivf-03-train-kmeans", args.master, parse_conf(args.conf), args.py_files)
    try:
        meta = run(spark, lay.emb(model, args.tag), out, k, args.train_rows or km.get("train_sample", 1_000_000),
                   args.max_iter or km.get("max_iter", 20), km.get("seed", 42), km.get("init_mode", "random"),
                   args.tol, args.solver, args.block_mb, args.log, args.engine)
        print(json.dumps(meta, indent=2))
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
