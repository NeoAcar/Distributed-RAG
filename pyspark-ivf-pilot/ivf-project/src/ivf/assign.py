"""Stage 04: assign every vector to its nearest centroid (Spark), in two interchangeable variants.

  mllib  KMeansModel.transform: one JVM call per row
  arrow  mapInArrow with broadcast centroids and one NumPy/BLAS matrix product per Arrow batch

Both use squared L2 on the same centroids, so they must agree (up to float ties, >99.9% of rows).
Output: (id string, cluster int, emb array<float>), written to assigned/<model>[-tag]/k=<k>/<variant>/
or to a no-op sink when only the computation should be timed.

  python -m ivf.assign --data-root ~/ivf-data --master local[8] --tag 1m --k 1024 --variant arrow
  python -m ivf.assign ... --variant mllib --sink noop
  python -m ivf.assign ... --compare                     # agreement of the two variants
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from .paths import Layout, join, load_config
from .spark import add_spark_args, get_spark, parse_conf
from .timing import spark_info, stage

VARIANTS = ("mllib", "arrow")
OUTPUT_SCHEMA = "id string, cluster int, emb array<float>"


def read_centroids(spark, index_uri: str) -> np.ndarray:
    rows = spark.read.parquet(join(index_uri, "centroids")).orderBy("cluster").collect()
    clusters = [r["cluster"] for r in rows]
    if clusters != list(range(len(rows))):
        raise RuntimeError(f"centroids in {index_uri} are not 0..{len(rows) - 1}")
    return np.asarray([r["center"] for r in rows], dtype=np.float32)


def assign_mllib(df, index_uri: str):
    from pyspark.ml.clustering import KMeansModel
    from pyspark.ml.functions import array_to_vector
    from pyspark.sql import functions as F

    model = KMeansModel.load(join(index_uri, "kmeans_model"))
    feats = df.select("id", "emb", array_to_vector(F.col("emb").cast("array<double>")).alias("features"))
    return model.transform(feats).select("id", F.col("prediction").cast("int").alias("cluster"), "emb")


def nearest(x: np.ndarray, centers: np.ndarray, center_sq: np.ndarray) -> np.ndarray:
    """Index of the closest center (squared L2) for each row of x: argmax of 2 x.c - |c|^2."""
    score = x @ centers.T
    score *= 2.0
    score -= center_sq
    return score.argmax(axis=1).astype(np.int32)


def assign_arrow(spark, df, centers: np.ndarray):
    centers = np.ascontiguousarray(centers, dtype=np.float32)
    bc = spark.sparkContext.broadcast((centers, np.einsum("ij,ij->i", centers, centers)))

    def run(batches):
        import pyarrow as pa

        c, csq = bc.value
        d = c.shape[1]
        for b in batches:
            if b.num_rows == 0:
                continue
            emb = b.column(b.schema.get_field_index("emb"))
            x = np.ascontiguousarray(emb.flatten().to_numpy(zero_copy_only=False), dtype=np.float32)
            if x.size != b.num_rows * d:
                raise ValueError(f"expected {d} values per vector, got {x.size / b.num_rows:.2f}")
            lab = nearest(x.reshape(b.num_rows, d), c, csq)
            yield pa.RecordBatch.from_arrays(
                [b.column(b.schema.get_field_index("id")), pa.array(lab), emb],
                names=["id", "cluster", "emb"])

    return df.select("id", "emb").mapInArrow(run, OUTPUT_SCHEMA)


def assign(spark, df, variant: str, index_uri: str):
    if variant == "mllib":
        return assign_mllib(df, index_uri)
    if variant == "arrow":
        return assign_arrow(spark, df, read_centroids(spark, index_uri))
    raise ValueError(f"variant must be one of {VARIANTS}, got {variant!r}")


def run(spark, emb_uri: str, index_uri: str, out_uri: str, variant: str, sink: str, k: int, log: str | None,
        partitions: int | None = None, extra: dict | None = None) -> dict:
    """`sink` is 'parquet' or 'noop' (compute everything, write nothing)."""
    with stage("assign", log, variant=variant, sink=sink, k=k, output=out_uri if sink == "parquet" else None,
               partitions=partitions, **spark_info(spark), **(extra or {})) as rec:
        df = spark.read.parquet(emb_uri).select("id", "emb")
        if partitions:
            df = df.repartition(partitions)
        out = assign(spark, df, variant, index_uri)
        if sink == "parquet":
            out.write.mode("overwrite").parquet(out_uri)
            rec["rows"] = spark.read.parquet(out_uri).count()
        else:
            out.write.mode("overwrite").format("noop").save()
            rec["rows"] = spark.read.parquet(emb_uri).count()
    return rec


def compare(spark, emb_uri: str, index_uri: str, k: int, log: str | None) -> dict:
    """Run both variants on the same data and count the rows they put in different clusters."""
    from pyspark.sql import functions as F

    with stage("assign_compare", log, k=k, **spark_info(spark)) as rec:
        df = spark.read.parquet(emb_uri).select("id", "emb")
        a = assign_mllib(df, index_uri).select("id", F.col("cluster").alias("a"))
        b = assign_arrow(spark, df, read_centroids(spark, index_uri)).select("id", F.col("cluster").alias("b"))
        joined = a.join(b, "id")
        row = joined.agg(F.count(F.lit(1)).alias("n"), F.sum((F.col("a") != F.col("b")).cast("long")).alias("diff")).first()
        rec["rows"] = row["n"]
        rec["different"] = row["diff"] or 0
        rec["agreement"] = 1 - (row["diff"] or 0) / row["n"]
    return rec


def main(argv=None) -> None:
    ap = add_spark_args(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    ap.add_argument("--model", default=None)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--index-tag", default=None, help="index directory tag (default: --tag)")
    ap.add_argument("--k", type=int, default=None)
    ap.add_argument("--variant", choices=VARIANTS, default="arrow")
    ap.add_argument("--sink", choices=["parquet", "noop"], default="parquet")
    ap.add_argument("--partitions", type=int, default=None, help="repartition the input first (fixes the task count)")
    ap.add_argument("--compare", action="store_true", help="report the agreement of the two variants")
    ap.add_argument("--repeat", type=int, default=1, help="run the assignment this many times (one metric line each)")
    args = ap.parse_args(argv)
    if not args.data_root:
        ap.error("--data-root or $IVF_DATA_ROOT is required")

    cfg = load_config(args.config)
    model = args.model or cfg.get("embedding", {}).get("model")
    k = args.k or cfg.get("kmeans", {}).get("k", 4096)
    lay = Layout(args.data_root)
    index_tag = args.index_tag if args.index_tag is not None else args.tag
    index_uri = lay.index(model, k, index_tag)
    emb_uri = lay.emb(model, args.tag)

    spark = get_spark("ivf-04-assign", args.master, parse_conf(args.conf), args.py_files)
    try:
        if args.compare:
            print(json.dumps(compare(spark, emb_uri, index_uri, k, args.log), indent=2, default=str))
            return
        for i in range(args.repeat):
            run(spark, emb_uri, index_uri, lay.assigned(model, k, index_tag, args.variant), args.variant, args.sink, k,
                args.log, args.partitions, {"repeat": i})
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
