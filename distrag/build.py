"""Build the batched NumPy reference, or redistribute a frozen index for serving comparisons."""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from .data import load_vectors
from .index import assign, train, build, Router, Shard, write_shard


def load_blocks(root, r, worker, new):
    """Copy whole contiguous ranges from their old owners. Never change list membership."""
    for w in range(r.workers):
        shard = Shard(root, w, r)
        for j in np.flatnonzero(
            (new.owners == worker) & (r.owners == w) & (r.counts > 0)
        ):
            a = r.start[j]
            b = a + r.counts[j]
            yield shard.ids[a:b], shard.x[a:b], np.full(b - a, j, np.int32)


def redistribute(source, target, workers):
    r = Router.load(source)
    new = Router.build(r.centers, r.counts, workers, r.version)
    for w in range(workers):
        write_shard(target, w, new, load_blocks(source, r, w, new))
    new.save(target)
    return new


def verify(root, expected=None):
    r = Router.load(root)
    ids = np.concatenate([Shard(root, w, r).ids for w in range(r.workers)])
    if len(np.unique(ids)) != len(ids):
        raise ValueError("Duplicate IDs across shards")
    if expected is not None and not np.array_equal(np.sort(ids), np.sort(expected)):
        raise ValueError("Index IDs differ from input")
    return dict(
        rows=len(ids),
        nlist=len(r.centers),
        workers=r.workers,
        version=r.version,
        counts=np.bincount(r.owners, weights=r.counts).astype(int).tolist(),
        bytes=sum(f.stat().st_size for f in root.glob("*/*.npy")),
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--rows", type=int, default=100000)
    p.add_argument("--lists", type=int, default=1024)
    p.add_argument("--iterations", type=int, default=5)
    p.add_argument("--sample", type=int, default=32768)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--seed", type=int, default=411)
    p.add_argument("--source", type=Path, help="Reuse a frozen index")
    p.add_argument("--metrics", type=Path)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    root = args.out
    if args.verify:
        print(json.dumps(verify(root)))
        return
    root.mkdir(parents=True, exist_ok=False)
    t = time.perf_counter()
    if args.source:
        redistribute(args.source, root, args.workers)
        result = dict(mode="repartition", write_s=time.perf_counter() - t)
        expected = None
    else:
        ids, x = load_vectors(args.data, args.rows)
        expected = ids
        ix = np.random.default_rng(args.seed).choice(
            len(ids), min(len(ids), args.sample), replace=False
        )
        loaded = time.perf_counter()
        centers = train(x[ix], args.lists, args.seed, args.iterations)
        trained = time.perf_counter()
        labels = assign(x, centers)
        assigned = time.perf_counter()
        build(root, ids, x, centers, args.workers, labels)
        result = dict(
            mode="numpy",
            load_s=loaded - t,
            train_s=trained - loaded,
            assign_s=assigned - trained,
            write_s=time.perf_counter() - assigned,
            sample=len(ix),
            iterations=args.iterations,
            seed=args.seed,
        )
    result.update(total_s=time.perf_counter() - t)
    result.update(verify(root, expected))
    if args.metrics:
        args.metrics.parent.mkdir(exist_ok=True, parents=True)
        args.metrics.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
