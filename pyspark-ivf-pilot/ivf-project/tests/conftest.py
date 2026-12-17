import pytest


@pytest.fixture(scope="session")
def spark():
    pytest.importorskip("pyspark")
    from ivf.spark import get_spark

    try:
        s = get_spark("ivf-tests", "local[2]", {"spark.sql.shuffle.partitions": "4"})
    except Exception as e:  # no Java available
        pytest.skip(f"Spark could not start: {e}")
    yield s
    s.stop()
