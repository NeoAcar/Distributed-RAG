"""Spark offline build. Spark and the serving nodes must see the same paths."""

import argparse
import json
import os
from pathlib import Path
import time

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .index import Router, write_shard, assign
from .data import vector_files


def audit(spark, filename):
    from pyspark.sql import functions as F

    frame = spark.read.parquet(str(filename)).select("_id", "text")
    invalid_id = F.col("_id").isNull() | (F.trim("_id") == "")
    invalid_text = F.col("text").isNull() | (F.length(F.trim("text")) == 0)
    lengths = F.size(F.split(F.trim("text"), r"\s+"))
    report = (
        frame.agg(
            F.count("*").alias("rows"),
            F.count(F.when(invalid_id, 1)).alias("invalid_ids"),
            F.count(F.when(invalid_text, 1)).alias("invalid_texts"),
            F.avg(lengths).alias("mean_words"),
            F.max(lengths).alias("max_words"),
            F.percentile_approx(lengths, 0.5).alias("median_words"),
        )
        .first()
        .asDict()
    )
    for name, key in [("_id", "repeated_ids"), ("text", "repeated_texts")]:
        report[key] = report["rows"] - frame.select(name).distinct().count()
    return report


def fit(df, nlist, sample_size, iters, seed):
    from pyspark.ml.clustering import KMeans
    from pyspark.ml.functions import array_to_vector
    from pyspark.sql import functions as F

    # Deterministic sample independent of task partitioning and worker count.
    sample = df.orderBy(F.xxhash64("id", F.lit(seed)), "id").limit(sample_size)
    sample = sample.repartition(df.rdd.getNumPartitions()).select(
        array_to_vector("vector").alias("features")
    )
    model = KMeans(k=nlist, seed=seed, maxIter=iters, distanceMeasure="euclidean").fit(
        sample
    )
    return np.asarray(model.clusterCenters(), np.float32), float(
        model.summary.trainingCost
    )


def spark_build(spark, args):
    from pyspark import StorageLevel
    from pyspark.sql import functions as F

    target = args.out.resolve()
    if target.exists():
        raise FileExistsError(f"Choose a fresh output path: {target}")
    target.mkdir(parents=True)
    start = time.perf_counter()
    files = vector_files(args.data.resolve(), args.rows)
    df = spark.read.parquet(*map(str, files)).select("id", "vector")
    metrics = dict(
        rows=args.rows,
        workers=args.workers,
        partitions=df.rdd.getNumPartitions(),
        master=spark.sparkContext.master,
        seed=args.seed,
    )
    if args.centers:
        centers = np.load(args.centers).astype("f4")
    else:
        sample = min(args.sample, args.rows)
        centers, cost = fit(df, args.lists, sample, args.iterations, args.seed)
        metrics.update(
            training_cost=cost, sample=sample, max_iterations=args.iterations
        )
    trained = time.perf_counter()
    broadcast = spark.sparkContext.broadcast(centers)

    def label(batches):
        from threadpoolctl import threadpool_limits

        with threadpool_limits(limits=1):
            for batch in batches:
                vectors = batch.column(1)
                mat = vectors.flatten().to_numpy().reshape(len(batch), -1)
                if not np.isfinite(mat).all():
                    raise ValueError("Nonfinite vector")
                labels = assign(mat, broadcast.value)
                yield pa.record_batch(
                    [batch.column(0), vectors, pa.array(labels)],
                    names=["id", "vector", "cid"],
                )

    labeled = df.mapInArrow(label, "id long, vector array<float>, cid int").persist(
        StorageLevel.DISK_ONLY
    )
    counts = np.zeros(len(centers), np.int64)
    for row in labeled.groupBy("cid").count().collect():
        counts[row.cid] = row["count"]
    if counts.sum() != args.rows:
        raise ValueError("Incomplete assignments")
    # Unique build ID prevents mixing worker versions across runs.
    router = Router.build(centers, counts, args.workers, os.urandom(16).hex())
    assigned = time.perf_counter()
    mapping = spark.createDataFrame(
        [(i, int(w)) for i, w in enumerate(router.owners)], ["cid", "owner"]
    )
    owned = labeled.join(F.broadcast(mapping), "cid")
    (
        owned.repartition(max(args.workers, df.rdd.getNumPartitions()), "owner", "cid")
        .sortWithinPartitions("owner", "cid", "id")
        .write.partitionBy("owner")
        .mode("error")
        .parquet(str(target / "lists"))
    )
    labeled.unpersist()
    router.save(target)
    written = time.perf_counter()
    metrics.update(
        nlist=len(centers),
        nonempty=int(np.count_nonzero(counts)),
        max_list=int(counts.max()),
        read_train_s=trained - start,
        assign_count_s=assigned - trained,
        shuffle_write_s=written - assigned,
        parquet_bytes=sum(f.stat().st_size for f in target.rglob("*.parquet")),
    )
    return metrics


def pack(root, w, destination=None):
    """Run once per owner on the serving node. Input can be a mounted shared folder."""
    router = Router.load(root)
    if not 0 <= w < router.workers:
        raise ValueError("Invalid owner")

    def batches():
        for f in sorted((root / "lists" / f"owner={w}").glob("*.parquet")):
            for b in pq.ParquetFile(f).iter_batches(
                batch_size=32768, columns=["id", "vector", "cid"]
            ):
                yield b[0].to_numpy(), b[1].flatten().to_numpy().reshape(len(b), -1), b[
                    2
                ].to_numpy()

    write_shard(destination or root, w, router, batches())
    if destination:
        router.save(destination)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["audit", "build", "pack"])
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, default=Path("artifacts/spark"))
    p.add_argument("--destination", type=Path)
    p.add_argument("--metrics", type=Path)
    p.add_argument("--master", default="local[4]")
    p.add_argument("--partitions", type=int, default=64)
    p.add_argument("--rows", type=int, default=100000)
    p.add_argument(
        "--workers",
        type=int,
        default=2,
        help="serving owners, independent of Spark executors",
    )
    p.add_argument("--worker", type=int)
    p.add_argument("--seed", type=int, default=411)
    p.add_argument("--sample", type=int, default=32768)
    p.add_argument("--lists", type=int, default=1024)
    p.add_argument("--iterations", type=int, default=5)
    p.add_argument("--centers", type=Path)
    args = p.parse_args()
    start = time.perf_counter()
    if args.action == "pack":
        n = Router.load(args.out).workers
        for w in range(n) if args.worker is None else [args.worker]:
            pack(args.out, w, args.destination)
        metrics = dict(worker=args.worker)
    else:
        # Use the project JRE for local Arrow compatibility without changing system Java.
        home = Path(__file__).resolve().parents[1] / ".runtime" / "java17"
        if (home / "bin" / "java").is_file():
            os.environ.setdefault("JAVA_HOME", str(home))

        from pyspark.sql import SparkSession

        spark = (
            SparkSession.builder.master(args.master)
            .appName("DistributedIVF")
            .config("spark.sql.shuffle.partitions", args.partitions)
            .config("spark.sql.execution.arrow.maxRecordsPerBatch", 2048)
            .config("spark.sql.files.maxPartitionBytes", 32 * 1024 * 1024)
            .config("spark.sql.execution.topKSortFallbackThreshold", 10000)
            .config("spark.executorEnv.OPENBLAS_NUM_THREADS", "1")
            .config("spark.ui.enabled", "false")
            .config("spark.ui.showConsoleProgress", "false")
            .getOrCreate()
        )
        spark.sparkContext.setLogLevel("ERROR")
        startup = time.perf_counter() - start
        try:
            if args.action == "audit":
                metrics = audit(spark, (args.data / "raw/corpus.parquet").resolve())
            else:
                metrics = spark_build(spark, args)
            metrics.update(startup_s=startup, master=args.master, spark=spark.version)
        finally:
            spark.stop()
    metrics.update(action=args.action, total_s=time.perf_counter() - start)
    if "rows" in metrics:
        metrics["rows_s"] = metrics["rows"] / metrics["total_s"]
    if args.metrics:
        args.metrics.parent.mkdir(exist_ok=True, parents=True)
        args.metrics.write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics), flush=True)


if __name__ == "__main__":
    main()
