"""Lloyd's KMeans in Spark with Arrow and BLAS: the training step of stage 03 without MLlib's per-row loop.

Each iteration broadcasts the centers; every partition labels its vectors with one NumPy/BLAS matrix
product per Arrow batch and returns only k partial sums and counts, which the driver adds up. This is
the same algorithm as `single_machine.lloyd`, distributed over the partitions, so with the same initial
centers it gives the same centers up to floating-point order.
"""
from __future__ import annotations

import numpy as np

from .sampling import hash01_col

RESULT_SCHEMA = "n long, cost double, counts binary, sums binary"


def _partial_sums(bc, k: int, d: int):
    """Function for mapInArrow: one output row per partition with the sums over its vectors."""

    def run(batches):
        import pyarrow as pa

        from .single_machine import nearest_with_score

        c, csq = bc.value
        sums = np.zeros((k, d), dtype=np.float64)
        counts = np.zeros(k, dtype=np.int64)
        cost, n = 0.0, 0
        for b in batches:
            if b.num_rows == 0:
                continue
            emb = b.column(0)
            x = np.ascontiguousarray(emb.flatten().to_numpy(zero_copy_only=False), dtype=np.float32).reshape(b.num_rows, d)
            lab, best = nearest_with_score(x, c, csq)
            cost += float(np.sum(1.0 - best))  # unit vectors: squared distance = 1 - (2 x.c - |c|^2)
            order = np.argsort(lab, kind="stable")
            ls = lab[order]
            starts = np.flatnonzero(np.r_[True, ls[1:] != ls[:-1]])
            sums[ls[starts]] += np.add.reduceat(x[order], starts, axis=0, dtype=np.float64)
            counts += np.bincount(lab, minlength=k)
            n += b.num_rows
        yield pa.RecordBatch.from_arrays(
            [pa.array([n], type=pa.int64()), pa.array([cost], type=pa.float64()),
             pa.array([counts.tobytes()], type=pa.binary()), pa.array([sums.tobytes()], type=pa.binary())],
            names=["n", "cost", "counts", "sums"])

    return run


def initial_centers(df, k: int, seed: int) -> np.ndarray:
    """k distinct rows chosen by a seeded hash of the id (independent of partitioning)."""
    from pyspark.sql import functions as F

    rows = df.select("id", "emb").orderBy(hash01_col(F.col("id"), f"kmeans-init-{seed}")).limit(k).collect()
    if len(rows) < k:
        raise ValueError(f"only {len(rows)} vectors for {k} centers")
    return np.asarray([r["emb"] for r in rows], dtype=np.float32)


def lloyd_spark(spark, df, centers: np.ndarray, max_iter: int, tol: float) -> dict:
    """`df` needs (id, emb array<float>), best persisted. Returns centers, iterations, cost, seconds, counts.

    `cost` and `counts` belong to the last iteration, i.e. to the centers before the last update
    (as in MLlib's training cost).
    """
    import time

    k, d = centers.shape
    sc = spark.sparkContext
    c = np.ascontiguousarray(centers, dtype=np.float32)
    cost, secs = float("inf"), []
    it = 0
    for it in range(1, max_iter + 1):
        t0 = time.perf_counter()
        csq = np.einsum("ij,ij->i", c, c)
        bc = sc.broadcast((c, csq))
        rows = df.select("emb").mapInArrow(_partial_sums(bc, k, d), RESULT_SCHEMA).collect()
        bc.unpersist()
        sums = np.zeros((k, d), dtype=np.float64)
        counts = np.zeros(k, dtype=np.int64)
        cost = 0.0
        for r in rows:
            cost += r["cost"]
            sums += np.frombuffer(r["sums"], dtype=np.float64).reshape(k, d)
            counts += np.frombuffer(r["counts"], dtype=np.int64)
        new = c.copy()
        ok = counts > 0
        new[ok] = (sums[ok] / counts[ok, None]).astype(np.float32)
        moved = float(np.max(np.linalg.norm(new - c, axis=1)))
        c = new
        secs.append(time.perf_counter() - t0)
        if moved <= tol:
            break
    return {"centers": c, "iterations": it, "cost": cost, "seconds": secs, "counts": counts}
