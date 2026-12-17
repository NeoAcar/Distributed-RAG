import json
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from distrag.data import prepare, select_text, judgments, read_cache, vector_files
from distrag.bench import quality


def test_subsets_and_labels(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "dev.tsv").write_text("query-id\tcorpus-id\tscore\n2\t11000\t1\n3\t500\t1\n")
    pq.write_table(
        pa.table({"_id": ["2", "3", "4"], "text": ["hello", "world", "other"]}),
        raw / "queries.parquet",
    )
    table = pa.table({"_id": list(map(str, range(11001))), "text": ["same"] * 11001})
    pq.write_table(table, raw / "corpus.parquet")
    prepare(tmp_path)
    info = json.loads((tmp_path / "queries.json").read_text())
    assert {q["split"] for q in info} == {"validation", "evaluation"}
    first = sorted((tmp_path / "passages").glob("*.parquet"))[0]
    assert set(pq.read_table(first)["id"].to_pylist()) >= {500, 11000}
    assert len(pq.read_table(tmp_path / "passages")["id"].unique()) == 11001
    assert select_text(raw / "corpus.parquet", [1, 4]) == {1: "same", 4: "same"}
    assert judgments(raw) == {2: {11000}, 3: {500}}
    with pytest.raises(ValueError):
        vector_files(tmp_path, 10000)


def test_cached_random_order(tmp_path):
    d = tmp_path / "rowcache"
    d.mkdir()
    np.save(d / "000000000.npy", np.eye(4, 384, dtype=np.float32))
    x = read_cache(tmp_path, np.array([2, 1]))
    assert x.argmax(1).tolist() == [2, 1]


def test_overlap_is_distinct_from_recall():
    assert quality([1, 2, 3], [1, 2, 3], [2, 4]) == (1.0, 0.5)


def test_long_evidence_preserves_question():
    from distrag.demo import prompt_ids

    class Tokenizer:
        def encode(self, text, add_special_tokens):
            return list(text) + (["EOS"] if add_special_tokens else [])

    ids = prompt_ids(Tokenizer(), "why?", [{"text": "A" * 600}, {"text": "unused"}])
    assert len(ids) == 512 and ids[-5:] == ["w", "h", "y", "?", "EOS"]
    with pytest.raises(ValueError):
        prompt_ids(Tokenizer(), "Q" * 700, [{"text": "a"}])
