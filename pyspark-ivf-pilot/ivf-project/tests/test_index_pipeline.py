"""Stages 03 to 05 end to end on a tiny fixture: train, assign (both variants), build lists."""
import json
import os

import numpy as np
import pyarrow.parquet as pq
import pytest

from ivf import assign, build_lists, embed, train_kmeans
from ivf.paths import Layout

N, D, K = 400, 16, 5
MODEL = "org/tiny"


@pytest.fixture(scope="module")
def built(spark, tmp_path_factory):
    root = str(tmp_path_factory.mktemp("data"))
    rng = np.random.default_rng(0)
    centers = embed.normalise(rng.standard_normal((K, D)))
    x = embed.normalise(centers[rng.integers(0, K, N)] + 0.15 * rng.standard_normal((N, D)))
    emb_dir = Layout(root).emb(MODEL, "t")
    os.makedirs(emb_dir)
    ids = [str(1000 + i) for i in range(N)]
    for j in range(2):
        half = slice(j * N // 2, (j + 1) * N // 2)
        embed.write_shard(embed.shard_path(emb_dir, j), ids[half], x[half])
    log = str(tmp_path_factory.mktemp("logs") / "m.jsonl")
    index = Layout(root).index(MODEL, K, "t")
    meta = train_kmeans.run(spark, emb_dir, index, K, 10**6, 10, 1, "random", 1e-4, "auto", 0.0, log)
    return {"root": root, "x": x, "ids": ids, "emb": emb_dir, "index": index, "log": log, "meta": meta}


def test_training_wrote_centroids(built):
    assert built["meta"]["rows_train"] == N and built["meta"]["k"] == K
    assert built["meta"]["iterations"] >= 1


def test_both_assignment_variants_agree_with_brute_force(built, spark):
    df = spark.read.parquet(built["emb"]).select("id", "emb")
    c = assign.read_centroids(spark, built["index"])
    assert c.shape == (K, D) and c.dtype == np.float32
    expected = {i: int(np.argmin(((x - c) ** 2).sum(1))) for i, x in zip(built["ids"], built["x"])}
    for variant in assign.VARIANTS:
        out = assign.assign(spark, df, variant, built["index"]).select("id", "cluster").collect()
        assert {r["id"]: r["cluster"] for r in out} == expected, variant


def test_compare_reports_full_agreement(built, spark):
    rec = assign.compare(spark, built["emb"], built["index"], K, built["log"])
    assert rec["agreement"] == 1.0 and rec["rows"] == N


@pytest.fixture(scope="module")
def listed(built, spark):
    lay = Layout(built["root"])
    assigned = lay.assigned(MODEL, K, "t", "arrow")
    assign.run(spark, built["emb"], built["index"], assigned, "arrow", "parquet", K, built["log"])
    man = build_lists.run(spark, assigned, built["emb"], built["index"], K, 3, "arrow", built["log"])
    return {"assigned": assigned, "manifest": man}


def test_lists_hold_every_id_exactly_once_and_match_the_manifest(built, listed):
    man = listed["manifest"]
    assert man["k"] == K and man["dim"] == D and sum(l["count"] for l in man["lists"]) == N
    lists = {l["cluster"]: l for l in man["lists"]}
    seen: list[str] = []
    for c, l in lists.items():
        t = pq.read_table(os.path.join(built["index"], "lists", l["file"]))
        block = t.slice(l["start"], l["count"])
        assert set(block.column("cluster").to_pylist()) == {c}
        seen += block.column("id").to_pylist()
    assert sorted(seen) == sorted(built["ids"])
    with open(os.path.join(built["index"], "manifest.json"), encoding="utf-8") as f:
        assert json.load(f)["lists"] == man["lists"]


def test_verify_detects_a_missing_vector(built, listed, spark, tmp_path):
    bad = str(tmp_path / "bad")
    spark.read.parquet(listed["assigned"]).limit(N - 1).write.parquet(bad)
    with pytest.raises(RuntimeError):
        build_lists.run(spark, bad, built["emb"], str(tmp_path / "idx"), K, 2, "arrow", str(tmp_path / "m.jsonl"))


def test_lists_loaded_into_faiss_equal_exact_search(built, listed):
    """With nprobe = nlist every list is scanned, so the result must equal brute force."""
    faiss = pytest.importorskip("faiss")
    from ivf import faiss_baselines

    index, total, _ = faiss_baselines.load_lists(built["index"], D)
    assert total == N == index.ntotal
    index.nprobe = K
    ids = np.asarray([int(i) for i in built["ids"]])
    q = built["x"][:20]
    _, found = index.search(q, 10)
    flat = faiss.IndexFlatIP(D)
    flat.add(built["x"])
    _, pos = flat.search(q, 10)
    for a, b in zip(found, ids[pos]):
        assert set(a.tolist()) == set(b.tolist())


def test_list_stats_measures_imbalance():
    assert build_lists.list_stats(np.array([10, 10, 10]))["imbalance"] == 1.0
    assert build_lists.list_stats(np.array([30, 0, 0]))["imbalance"] == 3.0
