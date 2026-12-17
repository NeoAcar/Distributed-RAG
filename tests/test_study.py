import json
import pytest
from distrag.study import choose
from distrag.check import check


def test_budget():
    rows = [
        dict(nprobe=0, overlap=1, p95_ms=10),
        dict(nprobe=2, overlap=0.92, p95_ms=20.01),
        dict(nprobe=1, overlap=0.91, p95_ms=20),
    ]
    assert choose(rows, 20) == rows[-1]
    assert choose(rows, 19) is None


def test_multiple_workers_checked(tmp_path):
    for split in ["validation", "evaluation"]:
        for mode in ["direct", "remote2"]:
            log = tmp_path / f"{mode}-{split}.jsonl"
            log.write_text(
                "".join(
                    json.dumps(
                        dict(
                            query=8,
                            repeat=0,
                            nprobe=p,
                            nlist=2,
                            ids=[1, 2],
                            counts=([2, 2] if mode == "remote2" else [4]),
                        )
                    )
                    + "\n"
                    for p in [0, 2]
                )
            )
    assert (
        check(tmp_path)["evaluation"]["comparisons"]["remote2-evaluation"][
            "id_mismatch"
        ]
        == 0
    )
    log.write_text(log.read_text().splitlines()[0] + "\n")
    with pytest.raises(ValueError):
        check(tmp_path)
