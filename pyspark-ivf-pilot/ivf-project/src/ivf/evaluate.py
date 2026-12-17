"""Retrieval metrics: Recall@k and MRR@k against relevance labels, overlap with exact search."""
from __future__ import annotations

import numpy as np


def read_qrels(path: str) -> dict[str, set[str]]:
    """BEIR TSV (query-id, corpus-id, score); only positive judgements."""
    out: dict[str, set[str]] = {}
    with open(path, "r", encoding="utf-8") as f:
        next(f)
        for line in f:
            p = line.rstrip("\n").split("\t")
            if len(p) >= 3 and int(p[2]) > 0:
                out.setdefault(p[0], set()).add(p[1])
    return out


def relevant_lists(query_ids: list[str], qrels: dict[str, set[str]], known: set[str] | None = None) -> list[set[int]]:
    """Relevant passage ids (int) per query, optionally only those in the searched corpus."""
    out = []
    for q in query_ids:
        rel = qrels.get(q, set())
        if known is not None:
            rel = rel & known
        out.append({int(i) for i in rel})
    return out


def recall_at_k(found: np.ndarray, relevant: list[set[int]], k: int = 10) -> float:
    """Mean over queries with at least one relevant passage of |found[:k] & relevant| / |relevant|."""
    scores = [len(rel.intersection(found[i, :k].tolist())) / len(rel) for i, rel in enumerate(relevant) if rel]
    return float(np.mean(scores)) if scores else float("nan")


def mrr_at_k(found: np.ndarray, relevant: list[set[int]], k: int = 10) -> float:
    total, n = 0.0, 0
    for i, rel in enumerate(relevant):
        if not rel:
            continue
        n += 1
        for rank, doc in enumerate(found[i, :k].tolist(), start=1):
            if doc in rel:
                total += 1.0 / rank
                break
    return total / n if n else float("nan")


def overlap_at_k(found: np.ndarray, exact: np.ndarray, k: int = 10) -> float:
    """Mean |found[:k] & exact[:k]| / k."""
    hits = [len(set(found[i, :k].tolist()) & set(exact[i, :k].tolist())) / k for i in range(len(found))]
    return float(np.mean(hits)) if hits else float("nan")
