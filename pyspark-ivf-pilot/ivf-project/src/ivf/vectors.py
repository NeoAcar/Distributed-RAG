"""Read embedding shards into one NumPy matrix (single machine, used by the FAISS baselines)."""
from __future__ import annotations

import glob
import os

import numpy as np
import pyarrow.parquet as pq


def shard_files(emb_dir: str) -> list[str]:
    files = sorted(glob.glob(os.path.join(emb_dir, "part-*.parquet")))
    if not files:
        raise FileNotFoundError(f"no embedding shards under {emb_dir}")
    return files


def load_matrix(emb_dir: str) -> tuple[np.ndarray, np.ndarray]:
    """(ids int64, vectors float32 C-contiguous). Ids are the numeric MS MARCO passage ids."""
    files = shard_files(emb_dir)
    n = sum(pq.ParquetFile(f).metadata.num_rows for f in files)
    ids = np.empty(n, dtype=np.int64)
    x = None
    pos = 0
    for f in files:
        t = pq.read_table(f, columns=["id", "emb"])
        emb = t.column("emb").combine_chunks()
        m = len(t)
        flat = emb.flatten().to_numpy(zero_copy_only=False)
        if x is None:
            x = np.empty((n, flat.size // m), dtype=np.float32)
        x[pos:pos + m] = flat.reshape(m, -1)
        ids[pos:pos + m] = np.asarray(t.column("id").to_pylist(), dtype=np.int64)
        pos += m
    if len(np.unique(ids)) != n:
        raise RuntimeError(f"{emb_dir} contains duplicate ids")
    return ids, x


def load_queries(emb_dir: str) -> tuple[list[str], np.ndarray]:
    """Query ids (strings, may be non-numeric) and their vectors."""
    ids: list[str] = []
    parts = []
    for f in shard_files(emb_dir):
        t = pq.read_table(f, columns=["id", "emb"])
        emb = t.column("emb").combine_chunks()
        parts.append(emb.flatten().to_numpy(zero_copy_only=False).reshape(len(t), -1))
        ids += t.column("id").to_pylist()
    return ids, np.concatenate(parts).astype(np.float32)
