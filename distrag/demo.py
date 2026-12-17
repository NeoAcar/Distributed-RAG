"""Retrieve with the benchmarked index and optionally generate an answer on the laptop."""

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from .data import encode, load_encoder, select_text


def passages_by_id(data, ids, rows):
    import pyarrow.parquet as pq

    files = sorted(
        p for p in (data / "passages").glob("*.parquet") if int(p.stem) <= rows
    )
    if not files:
        return select_text(data / "raw/corpus.parquet", ids)
    table = pq.read_table(
        files, columns=["id", "text"], filters=[("id", "in", ids.tolist())]
    )
    return dict(zip(table["id"].to_pylist(), table["text"].to_pylist()))


def prompt_ids(tok, question, passages, limit=512):
    """Budget for the question first. Drop low-ranked context at the right edge."""
    prefix = tok.encode(
        "Answer the following question based on the context.\n",
        add_special_tokens=False,
    )
    suffix = tok.encode("\n" + question, add_special_tokens=True)
    space = limit - len(prefix) - len(suffix)
    if space < 1:
        raise ValueError("Question leaves no space for retrieved evidence")
    context = tok.encode(
        "\n".join(x["text"] for x in passages), add_special_tokens=False
    )
    return prefix + context[:space] + suffix


def retrieve(binary, root, query, probes, addresses):
    """Pass one model output to Rust. Process startup is outside retrieval benchmarks."""
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "query.npy"
        np.save(path, query[None, :])
        command = [binary, "query", root, path, "0", str(probes), *addresses]
        result = json.loads(subprocess.check_output(command))
    return result["hits"][:3], result["scans"]


def demo(
    root,
    data,
    question,
    probes,
    addresses=(),
    generate=True,
    binary="target/release/distrag",
):
    query = encode(load_encoder(data / "encoder", "cpu"), [question], 1, False)[0]
    hits, counts = retrieve(binary, root, query, probes, addresses)
    ids = np.array([h["id"] for h in hits], dtype=np.int64)
    with np.load(root / "routing.npz") as routing:
        found = passages_by_id(data, ids, routing["counts"].sum()) if hits else {}
    passages = [dict(**hit, text=found[hit["id"]]) for hit in hits]
    result = dict(
        question=question, retrieval="Rust IVF-Flat", scans=counts, passages=passages
    )
    if generate and passages:
        from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

        model = AutoModelForSeq2SeqLM.from_pretrained(
            data / "generator", local_files_only=True
        ).eval()
        tok = AutoTokenizer.from_pretrained(data / "generator", local_files_only=True)
        import torch

        tokens = torch.tensor([prompt_ids(tok, question, passages)])
        answer = model.generate(
            input_ids=tokens,
            attention_mask=torch.ones_like(tokens),
            max_new_tokens=64,
            do_sample=False,
        )
        result.update(
            generator="google/flan-t5-small",
            answer=tok.decode(answer[0], skip_special_tokens=True),
        )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("question")
    p.add_argument("--probes", type=int, default=64)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--addresses", nargs="+", default=[])
    p.add_argument("--binary", default="target/release/distrag")
    p.add_argument("--retrieve-only", action="store_true")
    a = p.parse_args()
    print(
        json.dumps(
            demo(
                a.root,
                a.data,
                a.question,
                a.probes,
                a.addresses,
                not a.retrieve_only,
                a.binary,
            ),
            indent=2,
        )
    )
