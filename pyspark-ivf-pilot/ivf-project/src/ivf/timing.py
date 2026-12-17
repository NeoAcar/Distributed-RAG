"""Stage timer. Every measured number in the report must trace back to one line written here.

Each stage appends one JSON object to a local JSONL file and also prints it to stdout with the
prefix IVF_METRIC, so that on Dataproc the line is recoverable from the driver log.
"""
from __future__ import annotations

import json
import os
import platform
import threading
import time
from contextlib import contextmanager
from datetime import datetime, timezone

METRIC_PREFIX = "IVF_METRIC "
DEFAULT_LOG = os.environ.get("IVF_LOG", os.path.join("logs", "metrics.jsonl"))


def peak_rss_mb() -> float | None:
    """Peak resident memory of this process in MB (driver only; executors are not included)."""
    try:
        import psutil

        mem = psutil.Process().memory_info()
        peak = getattr(mem, "peak_wset", None)  # Windows
        if peak is None:
            import resource

            peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024  # Linux: KB
        return round(peak / 1e6, 1)
    except Exception:
        return None


class TreeMemory(threading.Thread):
    """Samples the resident memory of this process and all its children: Spark JVM and Python workers.

    The resident set is cheap to read (no page-table walk that would stall the JVM), but pages shared by
    the Python workers are counted once per worker. Executors of a standalone cluster are not children of
    the driver, so they are not included.
    """

    def __init__(self, interval: float = 1.0):
        super().__init__(daemon=True)
        self.interval = interval
        self.peak_mb = 0.0
        self._done = threading.Event()

    def sample(self) -> None:
        import psutil

        try:
            me = psutil.Process()
            procs = [me, *me.children(recursive=True)]
        except psutil.Error:
            return
        total = 0
        for p in procs:
            try:
                total += p.memory_info().rss
            except (psutil.Error, OSError):
                continue
        self.peak_mb = max(self.peak_mb, total / 1e6)

    def run(self) -> None:
        while not self._done.wait(self.interval):
            self.sample()

    def stop(self) -> float:
        self._done.set()
        self.join(timeout=5)
        self.sample()
        return round(self.peak_mb, 1)


def dir_size_mb(path: str) -> float | None:
    """Size of a local file or directory in MB (None for remote URIs)."""
    if "://" in path and not path.startswith("file://"):
        return None
    path = path.removeprefix("file://")
    if os.path.isfile(path):
        return round(os.path.getsize(path) / 1e6, 1)
    total = 0
    for base, _, files in os.walk(path):
        for f in files:
            fp = os.path.join(base, f)
            if not os.path.islink(fp):
                total += os.path.getsize(fp)
    return round(total / 1e6, 1)


def spark_info(spark) -> dict:
    """Cluster shape for a metric line: master, executor count, default parallelism."""
    sc = spark.sparkContext
    try:
        executors = sc._jsc.sc().getExecutorMemoryStatus().size() - 1  # minus the driver
    except Exception:
        executors = None
    return {
        "spark_master": sc.master,
        "spark_version": sc.version,
        "executors": executors if executors and executors > 0 else (0 if sc.master.startswith("local") else executors),
        "default_parallelism": sc.defaultParallelism,
        "app_id": sc.applicationId,
    }


@contextmanager
def stage(name: str, log_path: str | None = None, **meta):
    """Time a block. Yields a dict; anything put into it is written with the record.

    with stage("audit", rows_in=n) as rec:
        ...
        rec["rows_out"] = m
    """
    rec: dict = {"stage": name, **meta}
    rec["started_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    rec["host"] = platform.node()
    mem = TreeMemory()
    mem.start()
    t0 = time.perf_counter()
    status = "ok"
    try:
        yield rec
    except BaseException:
        status = "failed"
        raise
    finally:
        rec["seconds"] = round(time.perf_counter() - t0, 3)
        rec["status"] = status
        rec["driver_peak_rss_mb"] = peak_rss_mb()
        rec["tree_peak_mb"] = mem.stop()
        rows = rec.get("rows")
        if rows and rec["seconds"] > 0:
            rec["rows_per_s"] = round(rows / rec["seconds"], 1)
        line = json.dumps(rec, default=str)
        print(METRIC_PREFIX + line, flush=True)
        path = log_path or DEFAULT_LOG
        try:
            os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
            with open(path, "a", encoding="utf-8") as f:
                f.write(line + "\n")
        except OSError:
            pass  # stdout copy is still there


def read_metrics(path: str) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]
