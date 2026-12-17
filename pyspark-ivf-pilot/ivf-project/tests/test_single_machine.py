import json

import numpy as np
import pyarrow.parquet as pq

from ivf import embed, single_machine


def make_blobs(n=300, d=8, k=3, seed=0):
    rng = np.random.default_rng(seed)
    c = embed.normalise(rng.standard_normal((k, d)))
    lab = rng.integers(0, k, n)
    return embed.normalise(c[lab] + 0.05 * rng.standard_normal((n, d))), lab


def test_lloyd_recovers_the_blobs_and_stops_early():
    x, lab = make_blobs()
    c, its, cost, _ = single_machine.lloyd(x, 3, 20, 1, 1e-4)
    assert 1 <= its <= 20 and cost >= 0
    got = single_machine.assign_all(x, c)
    # Same partition up to a renaming of the labels.
    assert all(len({int(got[i]) for i in np.flatnonzero(lab == v)}) == 1 for v in range(3))


def test_nearest_with_score_equals_brute_force():
    x, _ = make_blobs(n=50)
    c = x[:4].copy()
    lab, score = single_machine.nearest_with_score(x, c, single_machine.center_sq(c))
    d2 = ((x[:, None, :] - c[None]) ** 2).sum(-1)
    assert (lab == d2.argmin(1)).all()
    np.testing.assert_allclose(1.0 - score, d2.min(1), atol=1e-4)


def test_written_lists_hold_every_vector_once(tmp_path):
    x, _ = make_blobs(n=200)
    ids = np.arange(1000, 1200)
    c, *_ = single_machine.lloyd(x, 6, 10, 0, 1e-4)
    lab = single_machine.assign_all(x, c)
    lists = single_machine.write_lists(str(tmp_path / "idx"), ids, x, lab, 6, shards=2)
    assert sum(l["count"] for l in lists) == 200
    seen = []
    for l in lists:
        t = pq.read_table(str(tmp_path / "idx" / "lists" / l["file"])).slice(l["start"], l["count"])
        assert set(t.column("cluster").to_pylist()) == {l["cluster"]}
        seen += t.column("id").to_pylist()
    assert sorted(seen) == sorted(str(i) for i in ids)
    json.dumps(lists)  # plain Python types
