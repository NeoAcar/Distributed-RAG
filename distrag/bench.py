"""Run one index on fixed queries. Save individual query timings and an aggregate CSV."""

import argparse
import csv
import json
import os
import platform
import subprocess
import sys
import time
from contextlib import contextmanager, ExitStack
from pathlib import Path

import numpy as np

from .data import load_vectors
from .index import Router, topk
from .search import Coordinator


def queries(data, limit, split):
    info = json.loads((data / "queries.json").read_text())
    selected = [i for i, q in enumerate(info) if q["split"] == split][:limit]
    if not selected:
        raise ValueError("No queries in split")
    return [info[i] for i in selected], np.load(data / "queries.npy")[selected]


def quality(ids, exact, labels):
    found = set(map(int, ids))
    return len(found.intersection(exact)) / len(exact), len(
        found.intersection(labels)
    ) / len(labels)


def ground_truth(root, n, q, out, k=10, block=100000):
    """Compute exact top-k in batches without duplicating the full corpus in FAISS."""
    import faiss
    from .data import vector_files
    import pyarrow.parquet as pq

    candidates = [(np.empty(0, np.int64), np.empty(0, np.float32)) for _ in q]
    for name in vector_files(root, n):
        for batch in pq.ParquetFile(name).iter_batches(batch_size=block):
            x = batch[1].flatten().to_numpy().reshape(len(batch), -1)
            ids = batch[0].to_numpy()
            index = faiss.IndexFlatIP(x.shape[1])
            index.add(x)
            distances, rows = index.search(q, min(k, len(x)))
            for j, (old_ids, old_scores) in enumerate(candidates):
                candidates[j] = topk(
                    np.r_[old_ids, ids[rows[j]]], np.r_[old_scores, distances[j]], k
                )
    np.savez(
        out,
        ids=np.stack([c[0] for c in candidates]),
        scores=np.stack([c[1] for c in candidates]),
        q=q,
        n=n,
    )


@contextmanager
def loopback(root, workers):
    """Spawn separate processes with ephemeral ports. No loopback times are labelled multi-node."""
    jobs = []
    try:
        for i in range(workers):
            jobs.append(
                subprocess.Popen(
                    [
                        sys.executable,
                        "-m",
                        "distrag.search",
                        str(root),
                        str(i),
                        "--port",
                        "0",
                    ],
                    stdout=subprocess.PIPE,
                    text=True,
                )
            )
        addresses = []
        for proc in jobs:
            msg = proc.stdout.readline().strip().split()
            if len(msg) != 3 or msg[0] != "READY":
                raise RuntimeError(f"Worker failed at startup: {msg}")
            addresses.append(("127.0.0.1", int(msg[1])))
        yield addresses
    finally:
        for proc in jobs:
            proc.terminate()
        for proc in jobs:
            try:
                proc.wait(10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def measure(search, q, info, gt, config, summary, raw, repeats=1):
    for v in q[: min(len(q), 8)]:
        search(v)
    elapsed = []
    overlaps = []
    recalls = []
    candidates = []
    fanout = []
    maxload = []
    for repeat in range(repeats):
        for j in np.random.default_rng(411 + repeat).permutation(len(q)):
            v = q[j]
            start = time.perf_counter_ns()
            ids, scores, counts = search(v)
            ms = (time.perf_counter_ns() - start) / 1e6
            elapsed.append(ms)
            overlap, recall = quality(ids, gt[j], info[j]["relevant"])
            overlaps.append(overlap)
            recalls.append(recall)
            if counts is not None:
                candidates.append(sum(counts))
                fanout.append(sum(c > 0 for c in counts))
                maxload.append(max(counts))
            raw.write(
                json.dumps(
                    dict(
                        **config,
                        query=info[j]["id"],
                        repeat=repeat,
                        ms=ms,
                        overlap=overlap,
                        recall=recall,
                        counts=counts,
                        ids=ids.tolist(),
                    )
                )
                + "\n"
            )
    mean = lambda xs: round(float(np.mean(xs)), 6) if xs else ""
    result = dict(
        **config,
        queries=len(q),
        repeats=repeats,
        overlap=mean(overlaps),
        recall=mean(recalls),
        p50_ms=float(np.percentile(elapsed, 50)),
        p95_ms=float(np.percentile(elapsed, 95)),
        p99_ms=float(np.percentile(elapsed, 99)),
        serial_qps=1000 / np.mean(elapsed),
        scanned=mean(candidates),
        fanout=mean(fanout),
        busiest=mean(maxload),
    )
    summary.writerow(result)
    raw.flush()
    print(json.dumps(result), flush=True)
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "mode", choices=["truth", "numpy", "faiss", "direct", "loopback", "remote"]
    )
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--rows", type=int, required=True)
    p.add_argument("--root", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--truth", type=Path, required=True)
    p.add_argument("--queries", type=int, default=100)
    p.add_argument(
        "--split", choices=["validation", "evaluation"], default="validation"
    )
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument(
        "--probes",
        type=int,
        nargs="+",
        default=[0, 4, 8, 16, 32, 64, 128, 256],
        help="0 is exact",
    )
    p.add_argument(
        "--addresses", nargs="+", help="private host:port in worker ID order"
    )
    p.add_argument("--lists", type=int, default=1024)
    p.add_argument("--sample", type=int, default=32768)
    p.add_argument("--iterations", type=int, default=5)
    args = p.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.truth.parent.mkdir(parents=True, exist_ok=True)
    info, q = queries(args.data, args.queries, args.split)
    if args.mode == "truth":
        ground_truth(args.data, args.rows, q, args.truth)
        return
    with np.load(args.truth) as truth:
        if int(truth["n"]) != args.rows or not np.array_equal(truth["q"], q):
            raise ValueError("Wrong exact reference for this run")
        gt = truth["ids"]
    with ExitStack() as stack:
        mode = args.mode
        workers = 1
        probes = args.probes
        meta = dict(
            host=platform.node(),
            platform=platform.platform(),
            omp=os.getenv("OMP_NUM_THREADS"),
            blas=os.getenv("OPENBLAS_NUM_THREADS"),
        )
        if mode in ("direct", "loopback", "remote"):
            if not args.root:
                p.error("--root required for serving")
            r = Router.load(args.root)
            if int(r.counts.sum()) != args.rows:
                raise ValueError("Mismatched index size")
            workers = r.workers
            nlist = len(r.centers)
            meta["version"] = r.version
            endpoints = None
            if mode == "loopback":
                endpoints = stack.enter_context(loopback(args.root, workers))
            elif mode == "remote":
                if not args.addresses:
                    p.error("--addresses required")
                endpoints = [
                    (a.split(":")[0], int(a.split(":")[1])) for a in args.addresses
                ]
            c = stack.enter_context(Coordinator(args.root, endpoints))

            def search(v):
                return c.search(v, probe or None)

        elif mode == "numpy":
            ids, x = load_vectors(args.data, args.rows)
            nlist = 0
            probes = [0]

            def search(v):
                return (*topk(ids, x @ v, 10), [len(x)])

        else:
            import faiss

            ids, x = load_vectors(args.data, args.rows)
            nlist = args.lists
            if 0 in probes and nlist > 0:
                p.error(
                    "Use --lists 0 for FAISS Flat, or supply only positive probes for IVF"
                )
            start = time.perf_counter()
            flat = faiss.IndexFlatIP(x.shape[1])
            if nlist:
                # L2 for clustering, unit-vector L2 for ranking, converted back to IP.
                index = faiss.IndexIVFFlat(
                    faiss.IndexFlatL2(x.shape[1]), x.shape[1], nlist, faiss.METRIC_L2
                )
                index.cp.niter = args.iterations
                index.cp.seed = 411
                ix = np.random.default_rng(411).choice(
                    len(ids), min(args.sample, len(ids)), replace=False
                )
                index.train(x[ix])
            else:
                index = flat
                probes = [0]
            index.add(x)
            del x
            meta["faiss_build_s"] = time.perf_counter() - start

            def search(v):
                if nlist:
                    index.nprobe = probe
                d, row = index.search(v[None], 10)
                ok = row[0] >= 0
                return (
                    ids[row[0, ok]],
                    (1 - d[0, ok] / 2 if nlist else d[0, ok]),
                    None if nlist else [len(ids)],
                )

        args.out.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")
        file = stack.enter_context(args.out.with_suffix(".csv").open("w"))
        raw = stack.enter_context(args.out.with_suffix(".jsonl").open("w"))
        summary = csv.DictWriter(
            file,
            fieldnames="mode rows workers nlist nprobe split queries repeats overlap recall p50_ms p95_ms p99_ms serial_qps scanned fanout busiest".split(),
        )
        summary.writeheader()
        for probe in probes:
            if probe < 0 or probe > nlist:
                raise ValueError("Invalid probe count")
            config = dict(
                mode=mode,
                rows=args.rows,
                workers=workers,
                nlist=nlist,
                nprobe=probe,
                split=args.split,
            )
            measure(search, q, info, gt, config, summary, raw, args.repeats)
            file.flush()


if __name__ == "__main__":
    main()
