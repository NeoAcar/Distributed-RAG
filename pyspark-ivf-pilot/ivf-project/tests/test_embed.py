import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from ivf import embed


def fake_encoder(dim=8):
    calls = []

    def encode(texts):
        calls.append(len(texts))
        rng = np.random.default_rng(len(texts))
        return embed.normalise(rng.standard_normal((len(texts), dim)))

    return encode, calls


def make_input(tmp_path, n=25):
    d = tmp_path / "clean"
    d.mkdir()
    half = n // 2
    for name, lo, hi in [("a.parquet", 0, half), ("b.parquet", half, n)]:
        pq.write_table(pa.table({
            "id": [str(i) for i in range(lo, hi)],
            "title": ["" if i % 2 else "T" for i in range(lo, hi)],
            "text": [f"passage {i}" for i in range(lo, hi)],
        }), d / name)
    return str(d)


def test_iter_shards_sizes_and_order():
    rows = [(["a", "b", "c"], ["1", "2", "3"]), (["d", "e"], ["4", "5"])]
    shards = list(embed.iter_shards(rows, shard_rows=2))
    assert [(i, ids) for i, ids, _ in shards] == [(0, ["a", "b"]), (1, ["c", "d"]), (2, ["e"])]
    assert [ids for _, ids, _ in embed.iter_shards(rows, 2, limit=3)] == [["a", "b"], ["c"]]


def test_title_is_prepended(tmp_path):
    files = embed.list_parquet(make_input(tmp_path, 4))
    ids, texts = next(embed.iter_rows(files, "id", "text", "title"))
    assert ids[:2] == ["0", "1"]
    assert texts[0] == "T passage 0" and texts[1] == "passage 1"


def test_shards_roundtrip_and_resume(tmp_path):
    src = make_input(tmp_path, 25)
    out = tmp_path / "emb"
    out.mkdir()
    encode, calls = fake_encoder()

    def rows():
        return embed.iter_rows(embed.list_parquet(src), "id", "text", "title", batch_rows=7)

    r1 = embed.embed_to_shards(rows(), str(out), encode, shard_rows=10)
    assert r1 == {"shards_written": 3, "shards_skipped": 0, "rows_total": 25, "rows": 25}

    all_ids = []
    for i in range(3):
        ids, vecs = embed.read_shard(embed.shard_path(str(out), i))
        assert vecs.dtype == np.float32 and vecs.shape == (len(ids), 8)
        np.testing.assert_allclose(np.linalg.norm(vecs, axis=1), 1.0, atol=1e-5)
        all_ids += ids
    assert all_ids == [str(i) for i in range(25)]  # every id exactly once, in order

    # Resume: delete one shard, only that one is re-encoded.
    (out / "part-00001.parquet").unlink()
    calls.clear()
    r2 = embed.embed_to_shards(rows(), str(out), encode, shard_rows=10)
    assert r2["shards_written"] == 1 and r2["shards_skipped"] == 2 and calls == [10]


def test_meta_mismatch_is_refused(tmp_path):
    out = str(tmp_path / "emb")
    embed.check_meta(out, {"model": "a", "shard_rows": 10})
    embed.check_meta(out, {"model": "a", "shard_rows": 10})
    with pytest.raises(RuntimeError):
        embed.check_meta(out, {"model": "b", "shard_rows": 10})


def test_qrels_ids(tmp_path):
    p = tmp_path / "dev.tsv"
    p.write_text("query-id\tcorpus-id\tscore\n1\t10\t1\n2\t11\t0\n3\t12\t1\n", encoding="utf-8")
    assert embed.read_qrels_query_ids(str(p)) == {"1", "3"}
