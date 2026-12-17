"""Stage 01b: select a nested, reproducible subset of the clean corpus (Spark).

Keeps the passages whose id hash is below --fraction and, with --include-relevant, every passage that
the qrels mark as relevant, so that all queries stay answerable. Writes (id, title, text) Parquet.

  python -m ivf.subset --data-root ~/ivf-data --master local[8] --name 1m --fraction 0.1123 --include-relevant dev
"""
from __future__ import annotations

import argparse
import json

from .paths import Layout, load_config
from .sampling import hash01_col
from .spark import add_spark_args, get_spark, parse_conf
from .timing import spark_info, stage

SALT = "subset"


def relevant_ids(spark, qrels_uri: str):
    """Distinct corpus ids with a positive judgement (BEIR TSV: query-id, corpus-id, score)."""
    from pyspark.sql import functions as F

    df = spark.read.option("sep", "\t").option("header", "true").csv(qrels_uri)
    return df.where(F.col("score").cast("int") > 0).select(F.col("corpus-id").alias("id")).distinct()


def select_subset(df, fraction: float, relevant=None):
    """Rows of `df` (id, ...) whose hash is below `fraction`, plus all rows whose id is in `relevant`."""
    from pyspark.sql import functions as F

    keep = hash01_col(F.col("id"), SALT) < fraction
    if relevant is None:
        return df.where(keep)
    marked = df.join(F.broadcast(relevant.withColumn("_rel", F.lit(True))), "id", "left")
    return marked.where(keep | F.col("_rel").isNotNull()).drop("_rel")


def run(spark, clean_uri: str, out_uri: str, fraction: float, qrels_uri: str | None, files: int,
        log: str | None) -> dict:
    from pyspark.sql import functions as F

    with stage("subset", log, fraction=fraction, include_relevant=bool(qrels_uri), output=out_uri,
               **spark_info(spark)) as rec:
        df = spark.read.parquet(clean_uri).select("id", "title", "text")
        rel = relevant_ids(spark, qrels_uri) if qrels_uri else None
        out = select_subset(df, fraction, rel)
        out.repartition(files).write.mode("overwrite").parquet(out_uri)
        written = spark.read.parquet(out_uri)
        rec["rows"] = written.count()
        rec["distinct_ids"] = written.select("id").distinct().count()
        if rel is not None:
            rec["relevant_total"] = rel.count()
            rec["relevant_in_corpus"] = df.join(rel, "id", "left_semi").count()
            rec["relevant_in_subset"] = written.join(rel, "id", "left_semi").count()
            rec["random_expected"] = int(round(fraction * df.count()))
    return rec


def main(argv=None) -> None:
    ap = add_spark_args(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    ap.add_argument("--name", required=True, help="output subset/<name>")
    ap.add_argument("--fraction", type=float, required=True, help="share of passages kept by the id hash, 0..1")
    ap.add_argument("--include-relevant", default=None, metavar="SPLIT", help="also keep all relevant passages of this qrels split")
    ap.add_argument("--files", type=int, default=8)
    args = ap.parse_args(argv)
    if not args.data_root:
        ap.error("--data-root or $IVF_DATA_ROOT is required")
    if not 0 < args.fraction <= 1:
        ap.error("--fraction must be in (0, 1]")

    lay = Layout(args.data_root)
    spark = get_spark("ivf-01b-subset", args.master, parse_conf(args.conf), args.py_files)
    try:
        rec = run(spark, lay.clean, lay.subset(args.name), args.fraction,
                  lay.qrels(args.include_relevant) if args.include_relevant else None, args.files, args.log)
        print(json.dumps(rec, indent=2, default=str))
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
