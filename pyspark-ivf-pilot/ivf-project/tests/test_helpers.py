from ivf import paths, timing


def test_join_and_layout():
    assert paths.join("gs://b/root/", "emb", "/x/") == "gs://b/root/emb/x"
    assert paths.join("D:\\data\\", "raw") == "D:\\data/raw"
    assert paths.is_remote("gs://b/x") and not paths.is_remote("D:/data") and not paths.is_remote("file:///x")
    lay = paths.Layout("gs://b/r")
    assert lay.emb("sentence-transformers/all-MiniLM-L6-v2") == "gs://b/r/emb/all-MiniLM-L6-v2/corpus"
    assert lay.index("org/m", 4096) == "gs://b/r/index/m/k=4096"
    assert lay.qrels("dev") == "gs://b/r/raw/qrels/dev.tsv"


def test_config_loads():
    cfg = paths.load_config()
    assert cfg["kmeans"]["k"] == 4096 and cfg["embedding"]["dim"] == 384
    assert paths.load_config("does-not-exist.yaml") == {}


def test_stage_writes_one_line(tmp_path):
    log = str(tmp_path / "m.jsonl")
    with timing.stage("demo", log, k=3) as rec:
        rec["rows"] = 100
    try:
        with timing.stage("boom", log):
            raise ValueError("x")
    except ValueError:
        pass
    recs = timing.read_metrics(log)
    assert [r["stage"] for r in recs] == ["demo", "boom"]
    assert recs[0]["status"] == "ok" and recs[0]["k"] == 3 and recs[0]["seconds"] >= 0
    assert recs[1]["status"] == "failed"


def test_local_spark_advertises_loopback(spark):
    # A driver that listens on loopback but advertises its host name cannot serve broadcast blocks.
    assert spark.conf.get("spark.driver.host") == "127.0.0.1"
    assert spark.conf.get("spark.driver.bindAddress") == "127.0.0.1"


def test_parse_conf():
    from ivf.spark import parse_conf

    assert parse_conf(["spark.executor.memory=4g", "spark.cores.max = 4"]) == {"spark.executor.memory": "4g", "spark.cores.max": "4"}
