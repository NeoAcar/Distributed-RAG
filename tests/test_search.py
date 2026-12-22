import numpy as np
import pytest
from threading import Thread
from contextlib import ExitStack, contextmanager

from distrag.index import balance, build, assign, train, Shard, Router, topk
from distrag.search import Coordinator, Server


@contextmanager
def servers(root, r):
    with ExitStack() as stack:
        sockets = []
        for w in range(r.workers):
            server = stack.enter_context(Server(("127.0.0.1", 0), Shard(root, w, r)))
            t = Thread(target=server.serve_forever, args=(0.01,), daemon=True)
            t.start()
            stack.callback(server.shutdown)
            sockets.append(server.server_address)
        yield sockets


def test_ties():
    a = np.arange(100)[::-1]
    ids, _ = topk(a, np.ones(100), 10)
    assert ids.tolist() == list(range(10))


def test_balance():
    counts = np.array([400, 300, 100, 80, 50, 40, 20, 10])
    assert np.bincount(balance(counts, 2), weights=counts).tolist() == [500, 500]


@pytest.mark.parametrize("workers", [1, 2, 3, 4, 5, 6, 7])
def test_exact_and_ivf(tmp_path, workers):
    rng = np.random.default_rng(11)
    x = rng.normal(size=(500, 16)).astype("f4")
    x /= np.linalg.norm(x, axis=1)[:, None]
    centers = train(x, 14, iterations=3)
    ids = rng.permutation(500) + 2**34
    labels = assign(x, centers)
    r = build(tmp_path, ids, x, centers, workers, labels)
    with servers(tmp_path, r) as addrs, Coordinator(tmp_path, addrs) as c:
        for q in x[:4]:
            for p in [None, 1, 4, len(centers)]:
                found, scores, counts = c.search(q, p)
                nearest = np.argsort(np.linalg.norm(centers - q, axis=1))[:p]
                rows = np.where(np.isin(labels, nearest))[0]
                wanted = rows[np.argsort(-(x[rows] @ q))[:10]]
                np.testing.assert_array_equal(ids[wanted], found)
                np.testing.assert_allclose(x[wanted] @ q, scores, atol=1e-6)
                assert sum(counts) == len(rows)


def test_one_owner_and_empty(tmp_path):
    centers = np.eye(3, dtype=np.float32)
    x = np.vstack([np.repeat(centers[:1], 13, axis=0), centers[1]])
    r = build(tmp_path, np.arange(len(x))[::-1], x, centers, 2)
    with servers(tmp_path, r) as addrs, Coordinator(tmp_path, addrs) as c:
        ids, _, counts = c.search(centers[0])
        assert ids.tolist() == list(range(1, 11))
        assert counts == [13, 1]
        assert c.search(centers[0], 1)[2] == [13, 0]
        assert c.search(centers[2], 1)[0].size == 0
        with pytest.raises(ValueError):
            c.search(centers[0], 4)
        with pytest.raises(ValueError):
            c.search(np.ones(5), 1)
        c.nodes[1].close()
        with pytest.raises(OSError):
            c.search(centers[0])
        with pytest.raises(RuntimeError):
            c.search(centers[0])


def test_invalid_shard(tmp_path):
    x = np.eye(3, dtype="f4")
    r = build(tmp_path, np.arange(3), x, x, 2)
    (tmp_path / "0" / "version").write_text("bad")
    with pytest.raises(ValueError):
        Shard(tmp_path, 0, r)
    with pytest.raises(ValueError):
        build(tmp_path, np.zeros(3), x, x, 2)

def test_compact_wire_reply_has_eight_bytes_per_hit(tmp_path):
    import socket
    from distrag.search import REQUEST, REPLY, COMPACT_FLAG, receive

    x = np.eye(2, dtype="f4")
    ids = np.array([0, 2**32 - 1], dtype=np.int64)
    r = build(tmp_path, ids, x, x, 1)
    with servers(tmp_path, r) as addrs, socket.create_connection(addrs[0]) as sock:
        for flag, width in ((COMPACT_FLAG, 4), (0, 8)):
            sock.sendall(REQUEST.pack(bytes.fromhex(r.version), 2 | flag, 0)
                         + x[1].astype("<f4").tobytes())
            count, scanned = REPLY.unpack(receive(sock, REPLY.size))
            assert count == 2 | flag and scanned == 2
            payload = receive(sock, 2 * (width + 4))
            assert np.frombuffer(payload, "<u4" if flag else "<i8", 2).tolist() == [2**32 - 1, 0]
