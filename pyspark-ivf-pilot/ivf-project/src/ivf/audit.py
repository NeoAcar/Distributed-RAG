"""Stage 01: data quality audit of the passage corpus (Spark).

Reports missing/empty fields, duplicate IDs, exact duplicate passage texts and length statistics,
then writes the valid rows as partitioned Parquet with columns (id, title, text).

Duplicate texts are reported but kept, so that every ID referenced by the qrels stays present.

  python -m ivf.audit --data-root D:/ivf-data --master local[4]
"""
from __future__ import annotations

import argparse
import json

from .paths import Layout, join, load_config
from .spark import add_spark_args, get_spark, parse_conf
from .timing import spark_info, stage


def read_corpus(spark, uri: str):
    """Read BEIR corpus from Parquet (file or directory) or JSON lines (.jsonl / .jsonl.gz)."""
    if uri.endswith((".jsonl", ".jsonl.gz", ".json", ".json.gz")):
        df = spark.read.json(uri)
    else:
        df = spark.read.parquet(uri)
    missing = {"_id", "text"} - set(df.columns)
    if missing:
        raise ValueError(f"corpus at {uri} lacks columns {sorted(missing)}; found {df.columns}")
    if "title" not in df.columns:
        from pyspark.sql import functions as F

        df = df.withColumn("title", F.lit(""))
    return df.select("_id", "title", "text")


def valid_conditions():
    from pyspark.sql import functions as F

    id_ok = F.col("_id").isNotNull() & (F.length(F.trim(F.col("_id").cast("string"))) > 0)
    text_ok = F.col("text").isNotNull() & (F.length(F.trim(F.col("text"))) > 0)
    return id_ok, text_ok


def compute_summary(df) -> dict:
    """Return audit counts as a plain dict. Three passes over the input."""
    from pyspark.sql import functions as F

    id_ok, text_ok = valid_conditions()
    words = F.size(F.split(F.trim(F.col("text")), r"\s+"))
    chars = F.length(F.col("text"))

    a = df.agg(
        F.count(F.lit(1)).alias("rows_in"),
        F.sum((~id_ok).cast("long")).alias("missing_id"),
        F.sum((~text_ok).cast("long")).alias("empty_text"),
        F.sum((id_ok & text_ok).cast("long")).alias("rows_valid"),
        F.sum(F.when(text_ok, chars)).alias("total_chars"),
        F.avg(F.when(text_ok, words)).alias("words_mean"),
        F.max(F.when(text_ok, words)).alias("words_max"),
        F.percentile_approx(F.when(text_ok, words), [0.5, 0.95, 0.99], 10000).alias("words_pct"),
    ).first()

    valid = df.where(id_ok & text_ok)
    dup_id = (
        valid.groupBy(F.col("_id").cast("string").alias("id")).count().where("count > 1")
        .agg(F.count(F.lit(1)).alias("groups"), F.sum(F.col("count") - 1).alias("extra")).first()
    )
    dup_text = (
        valid.groupBy(F.sha2(F.col("text"), 256).alias("h")).count().where("count > 1")
        .agg(F.count(F.lit(1)).alias("groups"), F.sum(F.col("count") - 1).alias("extra")).first()
    )

    pct = a["words_pct"] or [None, None, None]
    return {
        "rows_in": a["rows_in"],
        "missing_id": a["missing_id"] or 0,
        "empty_text": a["empty_text"] or 0,
        "rows_valid": a["rows_valid"] or 0,
        "duplicate_id_groups": dup_id["groups"] or 0,
        "duplicate_id_extra_rows": dup_id["extra"] or 0,
        "duplicate_text_groups": dup_text["groups"] or 0,
        "duplicate_text_extra_rows": dup_text["extra"] or 0,
        "total_chars": a["total_chars"] or 0,
        "words_mean": round(a["words_mean"], 2) if a["words_mean"] is not None else None,
        "words_p50": pct[0],
        "words_p95": pct[1],
        "words_p99": pct[2],
        "words_max": a["words_max"],
    }


def clean(df, drop_duplicate_ids: bool):
    from pyspark.sql import functions as F

    id_ok, text_ok = valid_conditions()
    out = df.where(id_ok & text_ok).select(
        F.col("_id").cast("string").alias("id"),
        F.coalesce(F.col("title"), F.lit("")).alias("title"),
        F.col("text"),
    )
    return out.dropDuplicates(["id"]) if drop_duplicate_ids else out


def summarise(spark, corpus_uri: str, log: str | None, **meta) -> dict:
    with stage("audit", log, input=corpus_uri, **meta, **spark_info(spark)) as rec:
        summary = compute_summary(read_corpus(spark, corpus_uri))
        rec.update(summary)
        rec["rows"] = summary["rows_in"]
    return summary


def run(spark, corpus_uri: str, clean_uri: str, report_uri: str | None, partitions: int, log: str | None) -> dict:
    summary = summarise(spark, corpus_uri, log)

    with stage("audit_write_clean", log, output=clean_uri, partitions=partitions, **spark_info(spark)) as rec:
        out = clean(read_corpus(spark, corpus_uri), summary["duplicate_id_extra_rows"] > 0)
        out.repartition(partitions).write.mode("overwrite").parquet(clean_uri)
        rec["rows"] = spark.read.parquet(clean_uri).count()

    expected = summary["rows_valid"] - summary["duplicate_id_extra_rows"]
    if rec["rows"] != expected:
        raise RuntimeError(f"clean output has {rec['rows']} rows, expected {expected}")

    if report_uri:
        spark.createDataFrame([(json.dumps(summary),)], ["value"]).coalesce(1) \
            .write.mode("overwrite").text(join(report_uri, "audit"))
    return summary


def main(argv=None) -> None:
    ap = add_spark_args(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    ap.add_argument("--corpus", default=None, help="override input URI (default: <data-root>/raw/corpus)")
    ap.add_argument("--partitions", type=int, default=None)
    ap.add_argument("--summary-only", action="store_true", help="count only, do not write the clean dataset (scaling runs)")
    ap.add_argument("--repeat", type=int, default=1, help="with --summary-only: repeat the count, one metric line each")
    args = ap.parse_args(argv)
    if not args.data_root:
        ap.error("--data-root or $IVF_DATA_ROOT is required")

    cfg = load_config(args.config)
    lay = Layout(args.data_root)
    partitions = args.partitions or cfg.get("audit", {}).get("output_partitions", 32)

    spark = get_spark("ivf-01-audit", args.master, parse_conf(args.conf), args.py_files)
    try:
        if args.summary_only:
            for i in range(args.repeat):
                summarise(spark, args.corpus or lay.raw_corpus, args.log, repeat=i, scaling_run=True)
            return
        summary = run(spark, args.corpus or lay.raw_corpus, lay.clean, lay.reports, partitions, args.log)
        print(json.dumps(summary, indent=2))
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
