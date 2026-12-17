"""Stage 05: turn the assigned vectors into inverted-list shards and a manifest (Spark).

The shards are Parquet files in which each cluster is one contiguous block: rows are range-partitioned
by cluster and sorted by (cluster, id) inside each file. `manifest.json` gives the file, first row and
row count of every list. Checks: every id exactly once, counts add up, clusters in range.

  python -m ivf.build_lists --data-root ~/ivf-data --master local[8] --tag 1m --k 1024 --shards 8
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from .paths import Layout, join, load_config
from .spark import add_spark_args, get_spark, parse_conf, write_text
from .timing import dir_size_mb, spark_info, stage


def write_lists(spark, assigned_uri: str, lists_uri: str, shards: int) -> int:
    from pyspark.sql import functions as F

    df = spark.read.parquet(assigned_uri).select("id", "cluster", "emb")
    out = df.repartitionByRange(shards, F.col("cluster")).sortWithinPartitions("cluster", "id")
    out.write.mode("overwrite").parquet(lists_uri)
    return spark.read.parquet(lists_uri).count()


def count_lists(spark, lists_uri: str):
    """Rows per (file, cluster), as a list of dicts."""
    from pyspark.sql import functions as F

    df = spark.read.parquet(lists_uri).select(F.element_at(F.split(F.input_file_name(), "/"), -1).alias("file"), "cluster")
    return [r.asDict() for r in df.groupBy("file", "cluster").count().collect()]


def make_manifest(counts: list[dict]) -> list[dict]:
    """Lists in cluster order with their file and first row. Each cluster lies in exactly one file."""
    by_file: dict[str, list[dict]] = {}
    for c in counts:
        by_file.setdefault(c["file"], []).append(c)
    lists = []
    for file, rows in by_file.items():
        start = 0
        for c in sorted(rows, key=lambda r: r["cluster"]):
            lists.append({"cluster": int(c["cluster"]), "file": file, "start": start, "count": int(c["count"])})
            start += c["count"]
    lists.sort(key=lambda r: r["cluster"])
    seen = [l["cluster"] for l in lists]
    if len(seen) != len(set(seen)):
        raise RuntimeError("a cluster is spread over several files; the range partitioning failed")
    return lists


def list_stats(counts: np.ndarray) -> dict:
    """Imbalance as in FAISS: mean of squared sizes over squared mean; 1.0 is perfectly balanced."""
    c = counts.astype(np.float64)
    return {
        "lists_nonempty": int((counts > 0).sum()),
        "list_min": int(counts.min()), "list_max": int(counts.max()),
        "list_mean": round(float(c.mean()), 1),
        "list_p50": int(np.percentile(counts, 50)),
        "imbalance": round(float((c**2).mean() / c.mean() ** 2), 4),
    }


def verify(spark, lists_uri: str, emb_uri: str, lists: list[dict], k: int) -> dict:
    """Every embedded id appears exactly once in the lists and no list is out of range."""
    from pyspark.sql import functions as F

    df = spark.read.parquet(lists_uri)
    src = spark.read.parquet(emb_uri)
    n_src = src.count()
    stats = df.agg(F.count(F.lit(1)).alias("n"), F.countDistinct("id").alias("ids"),
                   F.min("cluster").alias("lo"), F.max("cluster").alias("hi"),
                   F.sum(F.col("emb").isNull().cast("long")).alias("null_emb")).first()
    missing = src.select("id").join(df.select("id"), "id", "left_anti").count()
    checks = {
        "rows_in_lists": stats["n"], "rows_embedded": n_src, "distinct_ids": stats["ids"], "missing_ids": missing,
        "cluster_min": stats["lo"], "cluster_max": stats["hi"], "manifest_total": sum(l["count"] for l in lists),
        "null_vectors": stats["null_emb"] or 0,
    }
    if not (stats["n"] == n_src == stats["ids"] == checks["manifest_total"]) or missing or checks["null_vectors"]:
        raise RuntimeError(f"list check failed: {checks}")
    if stats["lo"] < 0 or stats["hi"] >= k:
        raise RuntimeError(f"cluster numbers out of range 0..{k - 1}: {checks}")
    return checks


def run(spark, assigned_uri: str, emb_uri: str, index_uri: str, k: int, shards: int, variant: str, log: str | None) -> dict:
    lists_uri = join(index_uri, "lists")
    info = spark_info(spark)
    with stage("lists_write", log, variant=variant, k=k, shards=shards, output=lists_uri, **info) as rec:
        rec["rows"] = write_lists(spark, assigned_uri, lists_uri, shards)

    with stage("lists_manifest", log, variant=variant, k=k, **info) as rec:
        counts = count_lists(spark, lists_uri)
        lists = make_manifest(counts)
        full = np.zeros(k, dtype=np.int64)
        for l in lists:
            full[l["cluster"]] = l["count"]
        stats = list_stats(full)
        rec.update(stats)
        rec["rows"] = int(full.sum())
        rec["disk_mb"] = dir_size_mb(lists_uri)

    with stage("lists_verify", log, variant=variant, k=k, **info) as rec:
        rec.update(verify(spark, lists_uri, emb_uri, lists, k))
        rec["rows"] = rec["rows_in_lists"]

    sample = spark.read.parquet(lists_uri).limit(1).collect()
    manifest = {"k": k, "variant": variant, "shards": shards, "dim": len(sample[0]["emb"]) if sample else None,
                "metric": "squared L2 on unit vectors", "stats": stats, "lists": lists}
    write_text(spark, join(index_uri, "manifest.json"), json.dumps(manifest))
    return manifest


def main(argv=None) -> None:
    ap = add_spark_args(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    ap.add_argument("--model", default=None)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--index-tag", default=None, help="index directory tag (default: --tag)")
    ap.add_argument("--k", type=int, default=None)
    ap.add_argument("--variant", choices=["mllib", "arrow"], default="arrow")
    ap.add_argument("--shards", type=int, default=None)
    args = ap.parse_args(argv)
    if not args.data_root:
        ap.error("--data-root or $IVF_DATA_ROOT is required")

    cfg = load_config(args.config)
    model = args.model or cfg.get("embedding", {}).get("model")
    k = args.k or cfg.get("kmeans", {}).get("k", 4096)
    lay = Layout(args.data_root)
    spark = get_spark("ivf-05-build-lists", args.master, parse_conf(args.conf), args.py_files)
    try:
        index_tag = args.index_tag if args.index_tag is not None else args.tag
        manifest = run(spark, lay.assigned(model, k, index_tag, args.variant), lay.emb(model, args.tag),
                       lay.index(model, k, index_tag), k, args.shards or cfg.get("index", {}).get("list_shards", 64),
                       args.variant, args.log)
        print(json.dumps({key: v for key, v in manifest.items() if key != "lists"}, indent=2))
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
