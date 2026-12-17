"""Measure the RAM needed to load the dataset into memory (required by the TA for the report).

Each kind of load runs in its own process, so the reported process peak belongs to it alone.
  arrow     the corpus Parquet as an Arrow table (id, title, text)
  pandas    the same file with pandas.read_parquet (default string type)
  vectors   the embedding matrix of one subset as a float32 NumPy array

  python -m ivf.load_ram --data-root ~/ivf-data --what arrow
"""
from __future__ import annotations

import argparse
import json
import os

import psutil

from .paths import Layout, load_config
from .timing import stage


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", default=os.environ.get("IVF_DATA_ROOT"))
    ap.add_argument("--config", default=None)
    ap.add_argument("--log", default=None)
    ap.add_argument("--what", choices=["arrow", "pandas", "vectors"], required=True)
    ap.add_argument("--model", default=None)
    ap.add_argument("--tag", default=None)
    args = ap.parse_args(argv)
    lay = Layout(args.data_root)
    cfg = load_config(args.config)
    proc = psutil.Process()
    with stage("load_ram", args.log, what=args.what, tag=args.tag) as rec:
        before = proc.memory_info().rss
        if args.what == "arrow":
            import pyarrow.parquet as pq

            t = pq.read_table(lay.raw_corpus)
            rec["rows"], rec["data_mb"] = t.num_rows, round(t.nbytes / 1e6, 1)
        elif args.what == "pandas":
            import pandas as pd

            df = pd.read_parquet(lay.raw_corpus)
            rec["rows"], rec["data_mb"] = len(df), round(df.memory_usage(deep=True).sum() / 1e6, 1)
            rec["dtypes"] = {c: str(t) for c, t in df.dtypes.items()}
        else:
            from .vectors import load_matrix

            model = args.model or cfg.get("embedding", {}).get("model")
            ids, x = load_matrix(lay.emb(model, args.tag))
            rec["rows"], rec["data_mb"] = len(ids), round(x.nbytes / 1e6, 1)
        rec["rss_after_mb"] = round(proc.memory_info().rss / 1e6, 1)
        rec["rss_increase_mb"] = round((proc.memory_info().rss - before) / 1e6, 1)
    print(json.dumps(rec, indent=2, default=str))


if __name__ == "__main__":
    main()
