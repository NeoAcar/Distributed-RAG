"""The Spark Lloyd iteration must do exactly what the single-machine one does."""
import numpy as np
import pytest

from ivf import embed, single_machine
from ivf.kmeans_arrow import initial_centers, lloyd_spark

N, D, K = 500, 12, 6


@pytest.fixture(scope="module")
def vectors(spark, tmp_path_factory):
    rng = np.random.default_rng(3)
    x = embed.normalise(rng.standard_normal((N, D)) + 2.0 * rng.standard_normal((K, D))[rng.integers(0, K, N)])
    out = str(tmp_path_factory.mktemp("emb"))
    for j in range(2):
        half = slice(j * N // 2, (j + 1) * N // 2)
        embed.write_shard(embed.shard_path(out, j), [str(i) for i in range(N)][half], x[half])
    df = spark.read.parquet(out).select("id", "emb").repartition(4).cache()
    df.count()
    return df, x


def test_initial_centers_are_distinct_rows_independent_of_partitioning(vectors, spark):
    df, x = vectors
    a = initial_centers(df, K, seed=1)
    b = initial_centers(df.repartition(3), K, seed=1)
    np.testing.assert_allclose(a, b)
    assert a.shape == (K, D) and len({tuple(np.round(r, 5)) for r in a}) == K


def test_lloyd_spark_matches_the_single_machine_iteration(vectors, spark):
    df, x = vectors
    c0 = x[:K].copy()
    res = lloyd_spark(spark, df, c0, max_iter=5, tol=0.0)
    spark_c, its, cost = res["centers"], res["iterations"], res["cost"]
    sm_c, sm_its, sm_cost = _single_machine_from(x, c0, max_iter=5)
    assert its == sm_its <= 5  # both stop early when nothing moves any more
    np.testing.assert_allclose(spark_c, sm_c, atol=1e-4)
    assert abs(cost - sm_cost) < 1e-2
    assert len(res["seconds"]) == its and int(res["counts"].sum()) == N


def test_lloyd_spark_stops_when_the_centers_stop_moving(vectors, spark):
    df, _ = vectors
    res = lloyd_spark(spark, df, initial_centers(df, K, seed=2), max_iter=50, tol=1e-3)
    assert 1 <= res["iterations"] < 50 and res["centers"].shape == (K, D)


def _single_machine_from(x, c0, max_iter):
    """single_machine.lloyd, but starting from given centers instead of random ones."""
    import ivf.single_machine as sm

    c = c0.astype(np.float32).copy()
    k = len(c)
    cost = 0.0
    for it in range(1, max_iter + 1):
        csq = sm.center_sq(c)
        lab, best = sm.nearest_with_score(x, c, csq)
        cost = float(np.sum(1.0 - best))
        new = c.copy()
        for j in range(k):
            if (lab == j).any():
                new[j] = x[lab == j].mean(axis=0)
        moved = float(np.max(np.linalg.norm(new - c, axis=1)))
        c = new
        if moved <= 0.0:
            break
    return c, it, cost
