"""Reproducible fixed-index comparison. Run one stage at a time from a shared directory."""

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from .build import redistribute, verify
from .data import vector_files
from .index import Router


def run(*cmd):
    subprocess.run([sys.executable, "-m", "distrag.bench", *map(str, cmd)], check=True)


def choose(rows, budget):
    ok = [r for r in rows if float(r["p95_ms"]) <= budget and int(r["nprobe"]) > 0]
    return max(
        ok, key=lambda row: (float(row["overlap"]), -float(row["p95_ms"])), default=None
    )


def study(args):
    base = Path("artifacts") / f"spark-{args.rows}-{args.lists}-2"
    tag = f"{args.rows}-{args.lists}"
    root = Path("artifacts") / tag
    results = Path("results") / tag
    results.mkdir(exist_ok=True, parents=True)
    root.mkdir(exist_ok=True, parents=True)
    probes = sorted(
        set(
            [1]
            + [p for p in (4, 8, 16, 32, 64, 128, 256) if p < args.lists]
            + [args.lists]
        )
    )

    def common(split):
        return [
            "--data",
            args.data,
            "--rows",
            args.rows,
            "--truth",
            root / (split + ".npz"),
            "--split",
            split,
            "--queries",
            args.queries,
            "--repeats",
            args.repeats,
        ]

    if args.stage == "prepare":
        ids = np.concatenate(
            [
                pq.read_table(file, columns=["id"])["id"].to_numpy()
                for file in vector_files(args.data, args.rows)
            ]
        )
        ref = Router.load(base)
        checks = {}
        for p in args.workers:
            path = root / str(p)
            if not (path / "routing.npz").exists():
                redistribute(base, path, p)
            router = Router.load(path)
            if not np.array_equal(router.centers, ref.centers) or not np.array_equal(
                router.counts, ref.counts
            ):
                raise ValueError("Changed index")
            checks[p] = verify(path, ids)
        (results / "layouts.json").write_text(json.dumps(checks, indent=2) + "\n")
        for split in ["validation", "evaluation"]:
            run("truth", *common(split), "--out", root / split)
        return
    if args.stage == "baseline":
        modes = [
            ("numpy", "numpy", []),
            ("flat", "faiss", ["--lists", 0]),
            ("faiss", "faiss", ["--lists", args.lists, "--probes", *probes]),
            ("direct", "direct", ["--root", root / "1", "--probes", 0, *probes]),
        ]
    else:
        modes = []
        for p in args.workers:
            flags = ["--root", root / str(p), "--probes", 0, *probes]
            if args.stage == "remote":
                if len(args.hosts) < p:
                    raise ValueError("Need one private address per worker")
                flags += [
                    "--addresses",
                    *[f"{host}:{args.port+p}" for host in args.hosts[:p]],
                ]
            modes.append((args.stage + str(p), args.stage, flags))
    for name, mode, flags in modes:
        val = results / (name + "-validation")
        run(mode, *common("validation"), "--out", val, *flags)
        with val.with_suffix(".csv").open() as f:
            choice = choose(list(csv.DictReader(f)), args.budget)
        record = dict(budget_ms=args.budget, objective="overlap", chosen=choice)
        (results / (name + "-selection.json")).write_text(
            json.dumps(record, indent=2) + "\n"
        )
        # Log the entire evaluation curve. Only the frozen point is used for the budget comparison.
        run(
            mode,
            *common("evaluation"),
            "--out",
            results / (name + "-evaluation"),
            *flags,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["prepare", "baseline", "loopback", "remote"])
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--rows", type=int, default=100000)
    parser.add_argument("--lists", type=int, default=1024)
    parser.add_argument("--queries", type=int, default=128)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--workers", type=int, nargs="+", default=[1, 2, 4, 8])
    parser.add_argument("--hosts", nargs="+", default=[])
    parser.add_argument("--port", type=int, default=8040)
    parser.add_argument("--budget", type=float, default=20.0)
    study(parser.parse_args())
