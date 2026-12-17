"""Convert 32 cached MiniLM blocks to a separate prefix pilot and keep eligible queries."""

import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .data import load_encoder, encode, judgments, select_text


def pilot(data, out):
    n = 1048576
    size = 32768
    out.mkdir(exist_ok=True, parents=True)
    labels = {
        i: values for i, values in judgments(data / "raw").items() if max(values) < n
    }
    text = select_text(data / "raw/queries.parquet", labels)
    info = [
        dict(
            id=i,
            text=text[i],
            relevant=sorted(labels[i]),
            split="validation" if j % 2 == 0 else "evaluation",
        )
        for j, i in enumerate(labels)
    ]
    (out / "queries.json").write_text(json.dumps(info))
    model = load_encoder(data / "encoder", "cpu")
    np.save(
        out / "queries.npy", encode(model, [item["text"] for item in info], 64, False)
    )
    dest = out / "vectors"
    dest.mkdir(exist_ok=True)
    for start in range(0, n, size):
        x = np.load(data / "rowcache" / f"{start:09}.npy")
        if x.shape != (size, 384):
            raise ValueError("Incorrect cache block shape")
        table = pa.table(
            {
                "id": np.arange(start, start + size, dtype="int64"),
                "vector": pa.FixedSizeListArray.from_arrays(
                    pa.array(x.reshape(-1)), 384
                ),
            }
        )
        pq.write_table(
            table,
            dest / f"{n:09}-{start//size:04}.parquet",
            compression="NONE",
            use_dictionary=False,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, default=Path("data/pilot"))
    args = p.parse_args()
    pilot(args.data, args.out)
