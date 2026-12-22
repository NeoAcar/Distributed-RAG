"""Exhaustive FP32 top 100 for every evaluation query. Run from the repo root."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch


def top(scores, start, k):
    # torch.topk breaks ties arbitrarily. Include every tied cutoff candidate
    # when needed, then sort the short lists by score and passage ID.
    values, ids = scores.topk(min(k + 1, scores.shape[1]))
    if values.shape[1] > k:
        for i in torch.where(values[:, k] == values[:, k - 1])[0].tolist():
            candidates = torch.where(scores[i] >= values[i, k])[0]
            order = torch.argsort(scores[i, candidates], descending=True, stable=True)
            ids[i, :k] = candidates[order[:k]]
    return values[:, :k].numpy(), ids[:, :k].numpy() + start


def main():
    data = Path('data')
    out = data / 'dim-truth-100.npz'
    if out.exists():
        raise FileExistsError(out)
    torch.set_num_threads(8)
    freeze = json.loads(Path('results/full-cloud/freeze.json').read_text())
    meta = json.loads((data / 'paired/queries.json').read_text())
    selected = [i for i, item in enumerate(meta) if item['split'] == 'evaluation']
    qids = np.array([meta[i]['id'] for i in selected], dtype='<i8')
    q = np.load(data / 'paired/queries.npy')[selected]
    n, d = freeze['rows'], freeze['dimensions']
    if q.dtype != np.float32 or q.shape != (len(qids), d) or not np.isfinite(q).all():
        raise ValueError('Bad queries')
    best = np.empty((len(q), 0), dtype=np.float32)
    ids = np.empty_like(best, dtype=np.int64)
    digest = hashlib.sha256()
    for b, start in enumerate(range(0, n, 32768)):
        x = np.load(data / f'rowcache/{start:09}.npy')
        if x.shape != (min(32768, n - start), d) or x.dtype != np.float32:
            raise ValueError(start)
        digest.update(x)
        scores, rows = top(torch.from_numpy(q) @ torch.from_numpy(x).T, start, 100)
        merged = np.concatenate((best, scores), axis=1)
        indices = np.concatenate((ids, rows), axis=1)
        order = np.lexsort((indices, -merged), axis=1)[:, :100]
        best = np.take_along_axis(merged, order, axis=1)
        ids = np.take_along_axis(indices, order, axis=1)
        if b % 20 == 0:
            print(f'Block {b + 1} of {(n + 32767) // 32768}', file=sys.stderr, flush=True)
    if digest.hexdigest() != freeze['vector_sha256']:
        raise ValueError('Corpus hash mismatch')
    with out.open('xb') as f:
        np.savez(f, q=q, qids=qids, ids=ids, scores=best, n=np.array([n], dtype='<i8'))


if __name__ == '__main__':
    main()
