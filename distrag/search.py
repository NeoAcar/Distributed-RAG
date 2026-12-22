"""Persistent TCP scatter/gather for trusted loopback or isolated private workers.

Request header (big-endian) = version digest, k, list count. Zero lists means
exhaustive. Payload = float32 query + int32 list IDs. Reply = counts then
uint32 IDs + float32 scores when requested and representable; otherwise int64 IDs.
The high bit in request k and reply candidate count indicates compact IDs.
Numeric arrays use little-endian encoding.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import socket
import socketserver
import struct

import numpy as np

from .index import Router, Shard, topk

REQUEST = struct.Struct("!32sII")
REPLY = struct.Struct("!IQ")
MAX_K = 10000
COMPACT_FLAG = 1 << 31


def receive(sock, n):
    data = bytearray(n)
    view = memoryview(data)
    while view:
        num = sock.recv_into(view)
        if not num:
            raise EOFError("Worker connection closed before the full response")
        view = view[num:]
    return data


class Handler(socketserver.BaseRequestHandler):
    def handle(self):
        sock = self.request
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        shard = self.server.shard
        r = shard.router
        dim = r.centers.shape[1]
        try:
            while True:
                digest, requested, n = REQUEST.unpack(receive(sock, REQUEST.size))
                k = requested & ~COMPACT_FLAG
                if (
                    digest != bytes.fromhex(r.version)
                    or k < 1
                    or k > MAX_K
                    or n > len(r.centers)
                ):
                    return
                raw = receive(sock, 4 * (dim + n))
                q = np.frombuffer(raw, dtype="<f4", count=dim)
                lists = (
                    np.frombuffer(raw, dtype="<i4", offset=4 * dim).tolist()
                    if n
                    else None
                )
                if not np.isfinite(q).all() or lists and len(set(lists)) != n:
                    return
                ids, scores, count = shard.search(q, lists, k)
                compact = bool(requested & COMPACT_FLAG) and (
                    not len(ids) or (ids.min() >= 0 and ids.max() <= np.iinfo(np.uint32).max)
                )
                sock.sendall(
                    REPLY.pack(len(ids) | (COMPACT_FLAG if compact else 0), count)
                    + ids.astype("<u4" if compact else "<i8", copy=False).tobytes()
                    + scores.astype("<f4", copy=False).tobytes()
                )
        except (EOFError, ConnectionError, ValueError):
            return


class Server(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, addr, shard):
        self.shard = shard
        super().__init__(addr, Handler)


class Remote:
    def __init__(self, addr, router, timeout):
        self.router = router
        self.sock = socket.create_connection(addr, timeout)
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

    def search(self, q, lists, k):
        packet = REQUEST.pack(bytes.fromhex(self.router.version), k | COMPACT_FLAG, len(lists or []))
        packet += q.astype("<f4", copy=False).tobytes()
        if lists:
            packet += np.asarray(lists, dtype="<i4").tobytes()
        self.sock.sendall(packet)
        encoded, count = REPLY.unpack(receive(self.sock, REPLY.size))
        compact = bool(encoded & COMPACT_FLAG)
        n = encoded & ~COMPACT_FLAG
        id_bytes = 4 if compact else 8
        if n != min(k, count):
            raise ValueError("Worker returned the wrong number of candidates")
        data = receive(self.sock, n * (id_bytes + 4))
        return (
            np.frombuffer(data, "<u4" if compact else "<i8", n).astype(np.int64, copy=False),
            np.frombuffer(data, "<f4", n, id_bytes * n),
            count,
        )

    def close(self):
        self.sock.close()


class Coordinator:
    """One synchronous client stream with parallel RPCs within each query."""

    def __init__(self, root, addresses=None, timeout=30):
        self.router = Router.load(root)
        self.remote = addresses is not None
        self.failed = False
        self.nodes = []
        if self.remote:
            if len(addresses) != self.router.workers:
                raise ValueError("Supply one endpoint per owner in worker ID order")
            self.pool = ThreadPoolExecutor(max_workers=len(addresses))
            try:
                for a in addresses:
                    self.nodes.append(Remote(a, self.router, timeout))
            except Exception:
                self.close()
                raise
        else:
            self.nodes = [
                Shard(root, w, self.router) for w in range(self.router.workers)
            ]

    def search(self, q, nprobe=None, k=10):
        if not 1 <= k <= MAX_K:
            raise ValueError("Invalid k")
        if self.failed:
            raise RuntimeError("Reconnect all workers after a failed query")
        q = np.asarray(q, np.float32)
        groups = self.router.route(q, nprobe)
        try:
            if self.remote:
                jobs = {
                    self.pool.submit(self.nodes[w].search, q, lists, k): w
                    for w, lists in groups.items()
                }
                parts = {jobs[f]: f.result() for f in as_completed(jobs)}
            else:
                parts = {
                    w: self.nodes[w].search(q, lists, k) for w, lists in groups.items()
                }
            counts = [0] * len(self.nodes)
            for w, (_, _, count) in parts.items():
                expected = (
                    self.router.counts[groups[w]].sum()
                    if groups[w] is not None
                    else self.router.counts[self.router.owners == w].sum()
                )
                if count != expected:
                    raise ValueError("Incomplete scan")
                counts[w] = count
            if not parts:
                return np.empty(0, np.int64), np.empty(0, np.float32), counts
            ids = np.concatenate([d[0] for d in parts.values()])
            scores = np.concatenate([d[1] for d in parts.values()])
            return (*topk(ids, scores, k), counts)
        except Exception:
            if self.remote:
                self.failed = True
            raise

    def close(self):
        if self.remote:
            self.pool.shutdown()
            for node in self.nodes:
                node.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def serve(root, w, host, port):
    shard = Shard(root, w, Router.load(root))
    # Touch the memory maps before reporting readiness.
    if len(shard.ids):
        _ = shard.x.ravel()[::1024].sum() + shard.ids[::512].sum()
    with Server((host, port), shard) as server:
        print("READY", server.server_address[1], len(shard.ids), flush=True)
        server.serve_forever()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root")
    p.add_argument("worker", type=int)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8041)
    a = p.parse_args()
    serve(a.root, a.worker, a.host, a.port)
