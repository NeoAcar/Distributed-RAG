import numpy as np
from distrag.index import build
from distrag.build import redistribute, verify
from distrag.search import Coordinator


def test_frozen_lists_survive_redistribution(tmp_path):
    src = tmp_path / "source"
    rng = np.random.default_rng(411)
    x = rng.normal(size=(500, 7)).astype("float32")
    ids = rng.permutation(len(x))
    old = build(src, ids, x, x[:12], 2)
    for p in [1, 3, 7]:
        out = tmp_path / str(p)
        new = redistribute(src, out, p)
        assert (new.counts == old.counts).all()
        assert verify(out, ids)["workers"] == p
        with Coordinator(src) as a, Coordinator(out) as b:
            for query in x[:10]:
                for probes in [1, 3, 12, None]:
                    np.testing.assert_array_equal(
                        a.search(query, probes)[0], b.search(query, probes)[0]
                    )
