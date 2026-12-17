"""IVF-Flat. Offline builders produce the same on-disk format for local and remote scans."""

from dataclasses import dataclass
from pathlib import Path
import hashlib

import numpy as np


def topk(ids, scores, k):
    """Select by descending score then ascending original ID, including ties at k."""
    if k < 1:
        raise ValueError("k must be positive")
    if len(scores) > k:
        threshold = np.partition(scores, -k)[-k]
        better = np.flatnonzero(scores > threshold)
        equal = np.flatnonzero(scores == threshold)
        needed = k - len(better)
        if len(equal) > needed:
            equal = equal[np.argpartition(ids[equal], needed - 1)[:needed]]
        chosen = np.concatenate((better, equal))
        ids, scores = ids[chosen], scores[chosen]
    order = np.lexsort((ids, -scores))
    return ids[order], scores[order]


def distances(x, centers):
    # ||x||^2 is constant over the centroids for a given input vector.
    return np.einsum("ij,ij->i", centers, centers) - 2 * (x @ centers.T)


def assign(x, centers, batch=4096):
    return np.concatenate(
        [
            np.argmin(distances(x[a : a + batch], centers), axis=1)
            for a in range(0, len(x), batch)
        ]
    ).astype("int32")


def train(x, nlist, seed=411, iterations=10):
    """Batched NumPy Lloyd reference. Keep the previous center of any empty cluster."""
    centers = x[np.random.default_rng(seed).choice(len(x), nlist, replace=False)].copy()
    for _ in range(iterations):
        labels = assign(x, centers)
        order = np.argsort(labels, kind="stable")
        counts = np.bincount(labels, minlength=nlist)
        start = counts.cumsum() - counts
        for j in np.flatnonzero(counts):
            centers[j] = x[order[start[j] : start[j] + counts[j]]].mean(
                axis=0, dtype="float64"
            )
    return centers


def balance(counts, workers):
    if not 1 <= workers <= len(counts):
        raise ValueError("Require 1 <= workers <= nlist")
    loads = np.zeros(workers, dtype=np.int64)
    owners = np.empty(len(counts), dtype=np.int32)
    for cid in np.argsort(-np.asarray(counts), kind="stable"):
        worker = loads.argmin()
        owners[cid] = worker
        loads[worker] += counts[cid]
    return owners


@dataclass
class Router:
    centers: np.ndarray
    owners: np.ndarray
    counts: np.ndarray
    start: np.ndarray
    version: str

    @classmethod
    def build(cls, centers, counts, workers, identity):
        owners = balance(counts, workers)
        starts = np.zeros_like(counts)
        for w in range(workers):
            mask = owners == w
            starts[mask] = np.cumsum(counts[mask]) - counts[mask]
        digest = hashlib.sha256(identity.encode())
        for a in (centers, counts, owners):
            digest.update(np.ascontiguousarray(a))
        return cls(centers, owners, counts, starts, digest.hexdigest())

    @property
    def workers(self):
        return int(self.owners.max()) + 1

    def route(self, query, nprobe):
        if query.shape != (self.centers.shape[1],) or not np.isfinite(query).all():
            raise ValueError("Invalid query")
        if nprobe is None:  # exhaustive scan skips centroid search entirely
            return {w: None for w in range(self.workers)}
        if not 1 <= nprobe <= len(self.centers):
            raise ValueError("nprobe outside [1,nlist]")
        nearest = np.argsort(distances(query, self.centers), kind="stable")[:nprobe]
        groups = {}
        for j in nearest.tolist():
            if self.counts[j]:
                groups.setdefault(int(self.owners[j]), []).append(j)
        return groups

    def save(self, directory):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        np.savez(directory / "routing.npz", **vars(self))

    @classmethod
    def load(cls, directory):
        with np.load(Path(directory) / "routing.npz") as f:
            return cls(
                f["centers"], f["owners"], f["counts"], f["start"], str(f["version"])
            )


class Shard:
    """Each list occupies contiguous rows in the worker's memory-mapped arrays."""

    def __init__(self, root, w, router):
        self.router = router
        self.worker = w
        folder = Path(root) / str(w)
        if (folder / "version").read_text() != router.version:
            raise ValueError("Worker index version mismatch")
        self.x = np.load(folder / "vectors.npy", mmap_mode="r")
        self.ids = np.load(folder / "ids.npy", mmap_mode="r")
        if self.x.shape != (
            router.counts[router.owners == w].sum(),
            router.centers.shape[1],
        ) or len(self.ids) != len(self.x):
            raise ValueError("Invalid shard shape")

    def search(self, q, lists, k):
        if lists is None:
            scores = self.x @ q
            ids = self.ids
        else:
            parts = []
            for j in lists:
                if (
                    j < 0
                    or j >= len(self.router.owners)
                    or self.router.owners[j] != self.worker
                ):
                    raise ValueError("Wrong list owner")
                a = self.router.start[j]
                b = a + self.router.counts[j]
                parts.append((self.ids[a:b], self.x[a:b] @ q))
            ids = np.concatenate([p[0] for p in parts])
            scores = np.concatenate([p[1] for p in parts])
        return (*topk(ids, scores, k), len(ids))


def write_shard(root, w, router, blocks):
    """Accept unordered blocks of (IDs, vectors, list IDs). Stream rows into list offsets."""
    folder = Path(root) / str(w)
    folder.mkdir(parents=True, exist_ok=True)
    version = folder / "version"
    version.unlink(missing_ok=True)
    size = int(router.counts[router.owners == w].sum())
    ids = np.lib.format.open_memmap(folder / "ids.npy", "w+", np.int64, (size,))
    x = np.lib.format.open_memmap(
        folder / "vectors.npy", "w+", np.float32, (size, router.centers.shape[1])
    )
    cursor = router.start.copy()
    for keys, vec, labels in blocks:
        if len(keys) != len(vec) or len(vec) != len(labels):
            raise ValueError("Mismatched rows")
        order = np.argsort(labels, kind="stable")
        unique, starts, counts = np.unique(
            labels[order], return_index=True, return_counts=True
        )
        for j, i, n in zip(unique, starts, counts):
            a = cursor[j]
            if (
                j < 0
                or router.owners[j] != w
                or a + n > router.start[j] + router.counts[j]
            ):
                raise ValueError("Invalid list ownership or count")
            rows = order[i : i + n]
            ids[a : a + n] = keys[rows]
            x[a : a + n] = vec[rows]
            cursor[j] += n
    expected = router.counts * (router.owners == w)
    if not np.array_equal(cursor - router.start, expected):
        raise ValueError("Incomplete shard")
    ids.flush()
    x.flush()
    version.write_text(router.version)


def build(root, ids, x, centers, workers, labels=None):
    if labels is None:
        labels = assign(x, centers)
    if len(np.unique(ids)) != len(ids) or len(labels) != len(ids):
        raise ValueError("Require unique document IDs and one label per ID")
    router = Router.build(
        centers,
        np.bincount(labels, minlength=len(centers)),
        workers,
        hashlib.sha256(np.ascontiguousarray(ids)).hexdigest(),
    )
    placement = router.owners[labels]
    for w in range(workers):
        ix = np.flatnonzero(placement == w)

        def blocks():
            for a in range(0, len(ix), 32768):
                rows = ix[a : a + 32768]
                yield ids[rows], x[rows], labels[rows]

        write_shard(root, w, router, blocks())
    router.save(root)
    return router
