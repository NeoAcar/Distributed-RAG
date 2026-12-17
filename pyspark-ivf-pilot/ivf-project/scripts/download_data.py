"""Download BEIR/MS MARCO (corpus, queries, qrels) into <data-root>/raw.

Sources (public, no login needed):
  https://huggingface.co/datasets/BeIR/msmarco          corpus (1.63 GB parquet), queries
  https://huggingface.co/datasets/BeIR/msmarco-qrels    dev.tsv, test.tsv

Usage:
  python scripts/download_data.py --data-root D:/ivf-data
"""
from __future__ import annotations

import argparse
import os

FILES = [
    # (repo_id, filename in repo, subdirectory under raw/)
    ("BeIR/msmarco", "corpus/corpus-00000-of-00001.parquet", ""),
    ("BeIR/msmarco", "queries/queries-00000-of-00001.parquet", ""),
    ("BeIR/msmarco-qrels", "dev.tsv", "qrels"),
    ("BeIR/msmarco-qrels", "test.tsv", "qrels"),
]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", default=os.environ.get("IVF_DATA_ROOT"), required=not os.environ.get("IVF_DATA_ROOT"))
    ap.add_argument("--skip-corpus", action="store_true", help="only queries and qrels (a few MB)")
    args = ap.parse_args()

    from huggingface_hub import hf_hub_download

    raw = os.path.join(args.data_root, "raw")
    for repo, name, sub in FILES:
        if args.skip_corpus and name.startswith("corpus/"):
            continue
        target_dir = os.path.join(raw, sub) if sub else raw
        os.makedirs(target_dir, exist_ok=True)
        path = hf_hub_download(repo_id=repo, filename=name, repo_type="dataset", local_dir=target_dir)
        print(f"{os.path.getsize(path) / 1e6:10.1f} MB  {path}")


if __name__ == "__main__":
    main()
