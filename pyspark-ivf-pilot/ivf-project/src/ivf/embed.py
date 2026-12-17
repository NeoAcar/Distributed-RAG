"""Stage 02: embed passages (or queries) on one GPU and write resumable Parquet shards.

Output schema: id string, emb list<float32> (L2-normalised). One file per `shard_rows` input rows,
named part-00000.parquet, part-00001.parquet, ... A shard that already exists is skipped, so an
interrupted run continues where it stopped.

  python -m ivf.embed --data-root D:/ivf-data --kind corpus              # full corpus
  python -m ivf.embed --data-root D:/ivf-data --kind corpus --limit 100000 --tag pilot
  python -m ivf.embed --data-root D:/ivf-data --kind corpus --input D:/ivf-data/subset/1m --tag 1m
  python -m ivf.embed --data-root D:/ivf-data --kind queries             # dev queries with qrels

This stage is single-node by design (one GPU); it reads local files with PyArrow, not Spark.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from typing import Callable, Iterable, Iterator

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .paths import Layout, load_config
from .timing import stage

Encoder = Callable[[list[str]], np.ndarray]


def list_parquet(path: str) -> list[str]:
    if os.path.isfile(path):
        return [path]
    files = sorted(glob.glob(os.path.join(path, "*.parquet")))
    if not files:
        raise FileNotFoundError(f"no .parquet files under {path}")
    return files


def iter_rows(files: list[str], id_col: str, text_col: str, title_col: str | None,
              batch_rows: int = 20000) -> Iterator[tuple[list[str], list[str]]]:
    """Yield (ids, texts) batches in a deterministic order. Title is prepended when non-empty."""
    for f in files:
        pf = pq.ParquetFile(f)
        cols = [id_col, text_col] + ([title_col] if title_col and title_col in pf.schema_arrow.names else [])
        for b in pf.iter_batches(batch_size=batch_rows, columns=cols):
            ids = [str(x) for x in b.column(id_col).to_pylist()]
            texts = b.column(text_col).to_pylist()
            if len(cols) == 3:
                titles = b.column(title_col).to_pylist()
                texts = [f"{t} {x}" if t else x for t, x in zip(titles, texts)]
            yield ids, texts


def iter_shards(rows: Iterable[tuple[list[str], list[str]]], shard_rows: int,
                limit: int | None = None) -> Iterator[tuple[int, list[str], list[str]]]:
    """Regroup row batches into fixed-size shards: (shard_index, ids, texts)."""
    ids: list[str] = []
    texts: list[str] = []
    idx = 0
    seen = 0
    for bi, bt in rows:
        if limit is not None:
            room = limit - seen
            if room <= 0:
                break
            bi, bt = bi[:room], bt[:room]
        seen += len(bi)
        ids.extend(bi)
        texts.extend(bt)
        while len(ids) >= shard_rows:
            yield idx, ids[:shard_rows], texts[:shard_rows]
            ids, texts = ids[shard_rows:], texts[shard_rows:]
            idx += 1
    if ids:
        yield idx, ids, texts


def shard_path(out_dir: str, idx: int) -> str:
    return os.path.join(out_dir, f"part-{idx:05d}.parquet")


def write_shard(path: str, ids: list[str], emb: np.ndarray) -> None:
    """Write atomically (temp file then rename) so a crash never leaves a half-written shard."""
    emb = np.ascontiguousarray(emb, dtype=np.float32)
    n, d = emb.shape
    if n != len(ids):
        raise ValueError(f"{len(ids)} ids but {n} vectors")
    offsets = pa.array(np.arange(0, (n + 1) * d, d, dtype=np.int32))
    vectors = pa.ListArray.from_arrays(offsets, pa.array(emb.reshape(-1), type=pa.float32()))
    table = pa.table({"id": pa.array(ids, type=pa.string()), "emb": vectors})
    tmp = path + ".tmp"
    pq.write_table(table, tmp, compression="zstd")
    os.replace(tmp, path)


def read_shard(path: str) -> tuple[list[str], np.ndarray]:
    t = pq.read_table(path)
    emb = t.column("emb").combine_chunks()
    flat = emb.flatten().to_numpy(zero_copy_only=False)
    return t.column("id").to_pylist(), flat.reshape(len(t), -1)


def normalise(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float32, copy=False)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(norms, 1e-12)


def make_encoder(model_name: str, max_seq_length: int, batch_size: int, device: str | None = None) -> tuple[Encoder, str]:
    import torch
    from sentence_transformers import SentenceTransformer

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = SentenceTransformer(model_name, device=device)
    model.max_seq_length = max_seq_length
    if device == "cuda":
        model.half()

    def encode(texts: list[str]) -> np.ndarray:
        out = model.encode(texts, batch_size=batch_size, convert_to_numpy=True,
                           normalize_embeddings=False, show_progress_bar=False)
        return normalise(out)  # renormalise in float32 after fp16 inference

    return encode, device


def check_meta(out_dir: str, meta: dict) -> None:
    """Refuse to resume into a directory produced with different settings or inputs."""
    path = os.path.join(out_dir, "_meta.json")
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            old = json.load(f)
        if old != meta:
            diff = {k: (old.get(k), meta.get(k)) for k in set(old) | set(meta) if old.get(k) != meta.get(k)}
            raise RuntimeError(f"{out_dir} was created with different settings: {diff}. "
                               "Use another --tag or delete the directory.")
    else:
        os.makedirs(out_dir, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)


def embed_to_shards(rows: Iterable[tuple[list[str], list[str]]], out_dir: str, encode: Encoder,
                    shard_rows: int, limit: int | None = None) -> dict:
    """Encode every missing shard. Returns counts for the metric record."""
    done = skipped = n_rows = n_encoded = 0
    for idx, ids, texts in iter_shards(rows, shard_rows, limit):
        n_rows += len(ids)
        path = shard_path(out_dir, idx)
        if os.path.exists(path):
            skipped += 1
            continue
        write_shard(path, ids, encode(texts))
        done += 1
        n_encoded += len(ids)
        print(f"shard {idx:05d}: {len(ids)} rows -> {path}", flush=True)
    return {"shards_written": done, "shards_skipped": skipped, "rows_total": n_rows, "rows": n_encoded}


def read_qrels_query_ids(path: str) -> set[str]:
    """BEIR qrels TSV: header 'query-id<TAB>corpus-id<TAB>score'."""
    ids: set[str] = set()
    with open(path, "r", encoding="utf-8") as f:
        next(f)
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 3 and int(parts[2]) > 0:
                ids.add(parts[0])
    return ids


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", default=os.environ.get("IVF_DATA_ROOT"))
    ap.add_argument("--kind", choices=["corpus", "queries"], default="corpus")
    ap.add_argument("--config", default=None)
    ap.add_argument("--model", default=None)
    ap.add_argument("--limit", type=int, default=None, help="embed only the first N rows (pilot)")
    ap.add_argument("--tag", default=None, help="suffix for the output directory, e.g. 'pilot'")
    ap.add_argument("--input", default=None, help="Parquet directory with (id, title, text) instead of <data-root>/clean")
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--log", default=None)
    args = ap.parse_args(argv)
    if not args.data_root:
        ap.error("--data-root or $IVF_DATA_ROOT is required")

    cfg = load_config(args.config).get("embedding", {})
    model = args.model or cfg.get("model", "sentence-transformers/all-MiniLM-L6-v2")
    shard_rows = cfg.get("shard_rows", 100000)
    max_len = cfg.get("max_seq_length", 128)
    batch_size = args.batch_size or cfg.get("batch_size", 256)
    lay = Layout(args.data_root)

    if args.kind == "corpus":
        files = list_parquet(args.input or lay.clean)
        rows = iter_rows(files, "id", "text", "title")
        out_dir = lay.emb(model, args.tag)
    else:
        split = load_config(args.config).get("eval", {}).get("qrels_split", "dev")
        keep = read_qrels_query_ids(lay.qrels(split))
        files = list_parquet(lay.raw_queries)
        rows = (([i for i in ids if i in keep], [t for i, t in zip(ids, texts) if i in keep])
                for ids, texts in iter_rows(files, "_id", "text", None))
        out_dir = lay.query_emb(model) + (f"-{args.tag}" if args.tag else "")

    check_meta(out_dir, {
        "model": model, "max_seq_length": max_len, "shard_rows": shard_rows, "limit": args.limit,
        "kind": args.kind, "source_files": [os.path.basename(f) for f in files],
    })

    encode, device = make_encoder(model, max_len, batch_size, args.device)
    with stage(f"embed_{args.kind}", args.log, model=model, device=device, batch_size=batch_size,
               max_seq_length=max_len, output=out_dir) as rec:
        rec.update(embed_to_shards(rows, out_dir, encode, shard_rows, args.limit))
    print(json.dumps(rec, indent=2, default=str))


if __name__ == "__main__":
    main()
