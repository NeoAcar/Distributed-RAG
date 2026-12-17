"""Optional CPU encoding on independent machines. Run one rank per worker on a shared volume."""

import argparse
from pathlib import Path
import time
import json

import pyarrow as pa
import pyarrow.parquet as pq
from .data import load_encoder, encode


def generate(root, rank, workers, after, limit, batch, cached):
    if not 0 <= rank < workers:
        raise ValueError("Invalid encoder rank")
    pair = load_encoder(root / "encoder", "cpu")
    # CPU shards are written separately from the smaller, already-completed cuts.
    out = root / "vectors"
    out.mkdir(exist_ok=True)
    counter = 0
    for part in sorted((root / "passages").glob("*.parquet")):
        if not after < int(part.stem) <= limit:
            continue
        for i, rows in enumerate(pq.ParquetFile(part).iter_batches(batch_size=8192)):
            if i < cached.get(int(part.stem), 0) * 4:
                continue
            owner = counter % workers
            counter += 1
            if owner != rank:
                continue
            dest = out / f"{part.stem}-{i:04}.parquet"
            if dest.exists():
                if (
                    not pq.read_table(dest, columns=["id"])[0]
                    .combine_chunks()
                    .equals(rows[0])
                ):
                    raise ValueError("Inconsistent checkpoint")
                continue
            start = time.perf_counter()
            x = encode(pair, rows[1].to_pylist(), batch, False)
            table = pa.table(
                {
                    "id": rows[0],
                    "vector": pa.FixedSizeListArray.from_arrays(
                        pa.array(x.reshape(-1)), x.shape[1]
                    ),
                }
            )
            tmp = dest.with_suffix(".tmp")
            pq.write_table(table, tmp, compression="NONE", use_dictionary=False)
            tmp.replace(dest)
            print(
                json.dumps(
                    dict(
                        file=dest.name,
                        rank=rank,
                        rows=len(x),
                        seconds=time.perf_counter() - start,
                    )
                ),
                flush=True,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--rank", type=int, required=True)
    p.add_argument("--workers", type=int, required=True)
    p.add_argument("--after", type=int, required=True)
    p.add_argument("--limit", type=int, required=True)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument(
        "--cached",
        nargs="*",
        default=[],
        help="Cut and number of leading 32768-row GPU batches, e.g. 884182:15",
    )
    a = p.parse_args()
    generate(
        a.data,
        a.rank,
        a.workers,
        a.after,
        a.limit,
        a.batch,
        dict(tuple(map(int, v.split(":"))) for v in a.cached),
    )
