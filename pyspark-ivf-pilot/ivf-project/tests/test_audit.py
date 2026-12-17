import os

import pytest

from ivf import audit

ROWS = [
    ("1", "", "alpha beta gamma"),
    ("2", "T", "delta epsilon"),
    ("3", "", "alpha beta gamma"),   # duplicate text of id 1
    ("4", "", "   "),                # empty text
    ("5", None, None),               # null text
    (None, "", "orphan passage"),    # missing id
    ("2", "", "second copy of id two"),  # duplicate id
]


def make_df(spark):
    return spark.createDataFrame(ROWS, "_id string, title string, text string")


def test_summary_counts(spark):
    s = audit.compute_summary(make_df(spark))
    assert s["rows_in"] == 7
    assert s["missing_id"] == 1
    assert s["empty_text"] == 2
    assert s["rows_valid"] == 4
    assert (s["duplicate_id_groups"], s["duplicate_id_extra_rows"]) == (1, 1)
    assert (s["duplicate_text_groups"], s["duplicate_text_extra_rows"]) == (1, 1)
    assert s["words_max"] == 5 and s["words_p50"] in (2, 3)


def test_clean_keeps_valid_rows_once(spark):
    out = audit.clean(make_df(spark), drop_duplicate_ids=True)
    assert out.columns == ["id", "title", "text"]
    ids = sorted(r["id"] for r in out.collect())
    assert ids == ["1", "2", "3"]  # duplicate text kept, duplicate id collapsed
    assert out.where("title is null").count() == 0


@pytest.mark.skipif(os.name == "nt" and not os.environ.get("HADOOP_HOME"),
                    reason="Spark cannot write files on native Windows without winutils; run in WSL2, Docker or Dataproc")
def test_run_end_to_end(spark, tmp_path):
    src = str(tmp_path / "raw")
    make_df(spark).write.parquet(src)
    summary = audit.run(spark, src, str(tmp_path / "clean"), str(tmp_path / "reports"), 2,
                        str(tmp_path / "m.jsonl"))
    assert summary["rows_valid"] == 4
    assert spark.read.parquet(str(tmp_path / "clean")).count() == 3
