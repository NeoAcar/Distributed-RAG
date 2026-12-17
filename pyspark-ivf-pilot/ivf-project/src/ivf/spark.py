"""SparkSession factory shared by all Spark stages."""
from __future__ import annotations

import os
import sys


# One BLAS thread per Python worker: Spark already runs one task per core, so more threads per task
# would oversubscribe the cores and distort timings.
BLAS_THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")


def get_spark(app_name: str, master: str | None = None, conf: dict | None = None,
              py_files: list[str] | None = None):
    """Create a session.

    master=None leaves the master to spark-submit / Dataproc. For local runs pass e.g. 'local[4]';
    for a standalone cluster pass e.g. 'spark://host:7077'.
    """
    from pyspark.sql import SparkSession

    # Make executors use the same interpreter as the driver in local mode.
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    for var in BLAS_THREAD_VARS:
        os.environ.setdefault(var, "1")

    b = SparkSession.builder.appName(app_name)
    if master:
        b = b.master(master)
        # Local defaults: keep the UI off the network and give the driver room for 384-d arrays.
        b = b.config("spark.driver.memory", os.environ.get("IVF_DRIVER_MEMORY", "6g"))
        b = b.config("spark.ui.showConsoleProgress", "false")
        if master.startswith("local"):
            # Executors of a real cluster must be able to reach the driver, so only use loopback when
            # there is no cluster. Both settings are needed: a block manager that advertises the host
            # name while listening on loopback cannot be reached (broadcast blocks fail to load).
            b = b.config("spark.driver.bindAddress", "127.0.0.1")
            b = b.config("spark.driver.host", "127.0.0.1")
    for var in BLAS_THREAD_VARS:
        b = b.config(f"spark.executorEnv.{var}", "1")
    b = b.config("spark.sql.execution.arrow.pyspark.enabled", "true")
    b = b.config("spark.sql.execution.arrow.maxRecordsPerBatch", "10000")
    for k, v in (conf or {}).items():
        b = b.config(k, v)
    spark = b.getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    for path in py_files or []:
        spark.sparkContext.addPyFile(path)
    return spark


def write_text(spark, uri: str, text: str) -> None:
    """Write a small text file: a plain file locally, a one-part directory on remote storage."""
    from .paths import is_remote

    if is_remote(uri):
        spark.createDataFrame([(text,)], ["value"]).coalesce(1).write.mode("overwrite").text(uri)
    else:
        path = uri.removeprefix("file://")
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)


def parse_conf(pairs: list[str] | None) -> dict:
    """['spark.executor.memory=4g'] -> {'spark.executor.memory': '4g'}"""
    out = {}
    for p in pairs or []:
        key, sep, value = p.partition("=")
        if not sep:
            raise ValueError(f"--conf needs KEY=VALUE, got {p!r}")
        out[key.strip()] = value.strip()
    return out


def add_spark_args(parser):
    parser.add_argument("--master", default=None, help="e.g. local[4] or spark://host:7077; omit on a cluster")
    parser.add_argument("--conf", action="append", default=[], metavar="KEY=VALUE", help="extra Spark property (repeatable)")
    parser.add_argument("--py-files", action="append", default=[], help="zip or .py shipped to executors (repeatable)")
    parser.add_argument("--data-root", default=os.environ.get("IVF_DATA_ROOT"),
                        help="local directory or gs:// URI (default: $IVF_DATA_ROOT)")
    parser.add_argument("--config", default=None, help="path to config.yaml")
    parser.add_argument("--log", default=None, help="metrics JSONL path (default: logs/metrics.jsonl)")
    return parser
