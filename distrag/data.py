"""Shared MS MARCO inputs. All subsets are nested and keep every dev positive."""

import argparse
import csv
import json
from pathlib import Path
import time

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq


def judgments(raw):
    labels = {}
    with open(raw / "dev.tsv") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            if int(row["score"]) > 0:
                labels.setdefault(int(row["query-id"]), set()).add(
                    int(row["corpus-id"])
                )
    return labels


def select_text(file, ids):
    table = pq.read_table(
        file,
        columns=["_id", "text"],
        filters=[("_id", "in", [str(int(i)) for i in ids])],
    )
    return dict(zip(map(int, table["_id"].to_pylist()), table["text"].to_pylist()))


def prepare(root, seed=411):
    """Use a random rank for each nonpositive. Write in small, reusable shards."""
    raw = root / "raw"
    labels = judgments(raw)
    positives = np.array(sorted(set.union(*labels.values())), np.int64)
    queries = select_text(raw / "queries.parquet", labels)
    if set(queries) != set(labels):
        raise ValueError("Missing labeled queries")
    corpus = pq.ParquetFile(raw / "corpus.parquet")
    n = corpus.metadata.num_rows
    cuts = sorted(
        set(
            min(n, max(len(positives), m))
            for m in [10_000, 100_000, n // 10, 1_000_000, n // 4, n // 2, n]
        )
    )
    dest = root / "passages"
    dest.mkdir(exist_ok=True)
    # Rank by input row, then filter positives into the first group.
    rng = np.random.default_rng(seed)
    ranks = rng.permutation(n).astype("int32")
    ids = (
        pq.read_table(raw / "corpus.parquet", columns=["_id"])["_id"]
        .cast(pa.int64())
        .to_numpy()
    )
    if len(np.unique(ids)) != n or not np.isin(positives, ids).all():
        raise ValueError("Check missing/duplicate passage IDs and relevance labels")
    ranks[np.isin(ids, positives)] = -1
    group = np.empty(n, dtype="int8")
    order = np.argsort(ranks, kind="stable")
    for i, (a, b) in enumerate(zip([0] + cuts, cuts)):
        group[order[a:b]] = i
    del ranks, order
    writers = {}
    offset = 0
    try:
        for chunk in corpus.iter_batches(batch_size=131072, columns=["text"]):
            text = chunk[0]
            if (
                text.null_count
                or pc.any(pc.equal(pc.utf8_trim_whitespace(text), "")).as_py()
            ):
                raise ValueError("Check missing text before encoding")
            stop = offset + len(text)
            table = pa.table({"id": ids[offset:stop], "text": text})
            for i, size in enumerate(cuts):
                t = table.filter(group[offset:stop] == i)
                if i not in writers:
                    writers[i] = pq.ParquetWriter(dest / f"{size:09}.parquet", t.schema)
                writers[i].write_table(t)
            offset = stop
    finally:
        for w in writers.values():
            w.close()
    qids = np.array(sorted(queries))
    rng = np.random.default_rng(seed)
    rng.shuffle(qids)
    (root / "queries.json").write_text(
        json.dumps(
            [
                dict(
                    id=int(i),
                    text=queries[i],
                    relevant=sorted(labels[i]),
                    split="validation" if j % 2 == 0 else "evaluation",
                )
                for j, i in enumerate(qids)
            ],
            indent=1,
        )
    )
    print(
        json.dumps(
            dict(
                rows=n,
                positive_ids=len(positives),
                queries=len(queries),
                seed=seed,
                sizes=cuts,
            )
        )
    )


def load_encoder(folder, device=None):
    import torch
    from transformers import AutoModel, AutoTokenizer

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = AutoModel.from_pretrained(folder, local_files_only=True).eval().to(device)
    tok = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    return tok, model


def encode(pair, texts, batch=128, half=True):
    """Masked mean pooling for all-MiniLM-L6-v2. Keep output float32."""
    import torch

    tok, model = pair
    if not len(texts):
        raise ValueError("No text supplied")
    tokens = tok(
        list(texts),
        max_length=128,
        truncation=True,
        padding=False,
        return_token_type_ids=False,
    )["input_ids"]
    order = np.argsort(list(map(len, tokens)))
    vectors = np.empty((len(texts), model.config.hidden_size), np.float32)
    pad = tok.pad_token_id
    with (
        torch.inference_mode(),
        torch.autocast(
            "cuda", dtype=torch.float16, enabled=half and model.device.type == "cuda"
        ),
    ):
        for start in range(0, len(texts), batch):
            ix = order[start : start + batch]
            width = (len(tokens[ix[-1]]) + 7) // 8 * 8
            rows = np.full((len(ix), width), pad, dtype=np.int64)
            for j, k in enumerate(ix):
                rows[j, : len(tokens[k])] = tokens[k]
            x = torch.from_numpy(rows).to(model.device)
            mask = x.ne(pad)
            h = model(input_ids=x, attention_mask=mask).last_hidden_state.float()
            pooled = (h * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True)
            vectors[ix] = torch.nn.functional.normalize(pooled, dim=1).cpu().numpy()
    if not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-5):
        raise ValueError("Invalid embedding")
    return vectors


def cache_rows(root, batch=128, limit=None, device="cpu"):
    """Optional sequential encoding pass over the row-ordered BEIR mirror, checkpointed by block."""
    enc = load_encoder(root / "encoder", device)
    out = root / "rowcache"
    out.mkdir(exist_ok=True)
    offset = 0
    for b in pq.ParquetFile(root / "raw/corpus.parquet").iter_batches(
        batch_size=32768, columns=["_id", "text"]
    ):
        if limit is not None and offset >= limit:
            break
        ids = b[0].cast(pa.int64()).to_numpy()
        if not np.array_equal(ids, np.arange(offset, offset + len(b))):
            raise ValueError(
                "Cache requires the row-ordered mirror. Use encode without --from-cache."
            )
        file = out / f"{offset:09}.npy"
        if not file.exists():
            t = time.perf_counter()
            x = encode(enc, b[1].to_pylist(), batch)
            tmp = file.with_suffix(".tmp.npy")
            np.save(tmp, x)
            tmp.replace(file)
            print(
                json.dumps(
                    dict(
                        row=offset,
                        rows=offset + len(b),
                        rate=len(b) / (time.perf_counter() - t),
                    )
                ),
                flush=True,
            )
        offset += len(b)


def read_cache(root, ids):
    data = np.empty((len(ids), 384), np.float32)
    for block in np.unique(ids // 32768):
        mask = ids // 32768 == block
        x = np.load(root / "rowcache" / f"{block*32768:09}.npy", mmap_mode="r")
        data[mask] = x[ids[mask] % 32768]
    if not np.allclose(np.linalg.norm(data, axis=1), 1, atol=1e-5):
        raise ValueError("Invalid cached embeddings")
    return data


def encode_all(root, batch=128, limit=None, from_cache=False, device="cpu"):
    import torch

    pair = load_encoder(root / "encoder", device)
    half = pair[1].device.type == "cuda"
    dest = root / "vectors"
    dest.mkdir(exist_ok=True)
    queries = json.loads((root / "queries.json").read_text())
    texts = [q["text"] for q in queries]
    if half:
        check = texts[:128]
        v1 = encode(pair, check, batch, False)
        v2 = encode(pair, check, batch, True)
        print(
            "FP16 minimum query cosine vs FP32",
            float((v1 * v2).sum(1).min()),
            flush=True,
        )
        if (v1 * v2).sum(1).min() < 0.999:
            half = False
    np.save(root / "queries.npy", encode(pair, texts, batch, half))
    started = time.perf_counter()
    count = 0
    for part in sorted((root / "passages").glob("*.parquet")):
        size = int(part.stem)
        if limit and size > limit:
            break
        for i, rows in enumerate(pq.ParquetFile(part).iter_batches(batch_size=32768)):
            file = dest / f"{part.stem}-{i:04}.parquet"
            if file.exists():
                if pq.ParquetFile(file).metadata.num_rows != len(rows):
                    raise ValueError(
                        "Inconsistent resume, use a clean output directory"
                    )
                continue
            v = (
                read_cache(root, rows[0].to_numpy())
                if from_cache
                else encode(pair, rows[1].to_pylist(), batch, half)
            )
            out = pa.table(
                {
                    "id": rows[0],
                    "vector": pa.FixedSizeListArray.from_arrays(
                        pa.array(v.reshape(-1)), v.shape[1]
                    ),
                }
            )
            tmp = file.with_suffix(".tmp")
            pq.write_table(out, tmp, compression="NONE", use_dictionary=False)
            tmp.replace(file)
            count += len(rows)
            print(
                json.dumps(
                    dict(
                        shard=file.name,
                        rows=count,
                        rows_s=round(count / (time.perf_counter() - started), 1),
                        half=half,
                        peak_gpu_mib=(
                            round(torch.cuda.max_memory_allocated() / 2**20)
                            if half
                            else 0
                        ),
                    )
                ),
                flush=True,
            )
        print("Ready", size, flush=True)


def vector_files(root, n):
    files = sorted(
        f
        for f in (root / "vectors").glob("*.parquet")
        if int(f.name.split("-")[0]) <= n
    )
    if sum(pq.ParquetFile(f).metadata.num_rows for f in files) != n:
        raise ValueError(f"Missing or incomplete vector files for {n}")
    return files


def load_vectors(root, n):
    ids = np.empty(n, np.int64)
    vectors = None
    a = 0
    for f in vector_files(root, n):
        t = pq.read_table(f)
        if vectors is None:
            vectors = np.empty((n, t["vector"].type.list_size), np.float32)
        ids[a : a + len(t)] = t["id"].to_numpy()
        vectors[a : a + len(t)] = (
            t["vector"].combine_chunks().values.to_numpy().reshape(len(t), -1)
        )
        a += len(t)
    return ids, vectors


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["prepare", "encode", "cache"])
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--limit", type=int)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--from-cache", action="store_true")
    args = p.parse_args()
    if args.action == "prepare":
        prepare(args.data)
    elif args.action == "cache":
        cache_rows(args.data, args.batch, args.limit, args.device)
    else:
        encode_all(args.data, args.batch, args.limit, args.from_cache, args.device)
