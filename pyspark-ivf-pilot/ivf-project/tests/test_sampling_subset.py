import math

from ivf import subset
from ivf.sampling import hash01, hash01_col


def test_spark_and_python_hash_agree(spark):
    ids = [str(i) for i in range(50)] + ["abc", "héllo", ""]
    df = spark.createDataFrame([(i,) for i in ids], "id string")
    got = {r["id"]: r["h"] for r in df.select("id", hash01_col(df["id"], "subset").alias("h")).collect()}
    assert set(got) == set(ids)
    for i in ids:
        assert math.isclose(got[i], hash01(i, "subset"), abs_tol=1e-12)
        assert 0 <= got[i] < 1


def test_hash_is_uniform_and_salted():
    vals = [hash01(str(i), "subset") for i in range(20000)]
    assert abs(sum(vals) / len(vals) - 0.5) < 0.01
    assert abs(sum(v < 0.1 for v in vals) / len(vals) - 0.1) < 0.01
    assert hash01("1", "subset") != hash01("1", "train")


def corpus(spark, n=2000):
    return spark.createDataFrame([(str(i), "", f"text {i}") for i in range(n)], "id string, title string, text string")


def test_subsets_are_nested_and_contain_the_relevant_ids(spark):
    df = corpus(spark)
    rel = spark.createDataFrame([(str(i),) for i in (3, 5, 1999)], "id string")
    small = {r["id"] for r in subset.select_subset(df, 0.05, rel).select("id").collect()}
    large = {r["id"] for r in subset.select_subset(df, 0.20, rel).select("id").collect()}
    assert {"3", "5", "1999"} <= small <= large
    random_only = {r["id"] for r in subset.select_subset(df, 0.20, None).select("id").collect()}
    assert random_only < large
    assert abs(len(random_only) / 2000 - 0.20) < 0.04


def test_run_writes_the_subset_with_unique_ids(spark, tmp_path):
    clean = str(tmp_path / "clean")
    corpus(spark, 500).write.parquet(clean)
    qrels = tmp_path / "dev.tsv"
    qrels.write_text("query-id\tcorpus-id\tscore\n1\t7\t1\n2\t8\t0\n3\t499\t1\n", encoding="utf-8")
    rec = subset.run(spark, clean, str(tmp_path / "out"), 0.1, str(qrels), 2, str(tmp_path / "m.jsonl"))
    assert rec["rows"] == rec["distinct_ids"]
    assert rec["relevant_total"] == 2 and rec["relevant_in_subset"] == 2  # score 0 is not relevant
