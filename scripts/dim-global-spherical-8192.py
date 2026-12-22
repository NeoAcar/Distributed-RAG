"""Build the larger global spherical IVF index without altering the old index."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import time

import faiss
import numpy as np

N, D, K, BLOCK, SAMPLE = 8_841_823, 384, 8192, 32768, 524288
SEED, ITERS = 411, 12
root = Path("artifacts/spherical-ivf-k8192")
work = root.with_suffix(".building")
old = json.loads(Path("results/full-cloud/freeze.json").read_text())
files = sorted(Path("data/rowcache").glob("*.npy"))
assert len(files) == (N + BLOCK - 1) // BLOCK
assert not root.exists(), "Index already exists"
work.mkdir(exist_ok=True)
THREADS = int(os.environ.get("IVF_ASSIGN_THREADS", "8"))
faiss.omp_set_num_threads(1)

def search_parallel(index, rows, pool):
    def search(block):
        faiss.omp_set_num_threads(1)
        return index.search(np.ascontiguousarray(block), 1)
    blocks = (rows[i:i+4096] for i in range(0, len(rows), 4096))
    result = list(pool.map(search, blocks))
    return np.concatenate([r[0][:, 0] for r in result]), np.concatenate([r[1][:, 0] for r in result])



def blocks():
    end = 0
    for path in files:
        data = np.load(path, mmap_mode="r")
        assert data.dtype == np.float32 and data.shape == (min(BLOCK, N-end), D)
        yield end, data
        end += len(data)
    assert end == N


def sample_docs():
    rng = np.random.default_rng(SEED)
    ids = rng.choice(N, SAMPLE, replace=False)
    order = np.argsort(ids)
    sorted_ids = ids[order]
    sample = np.empty((SAMPLE, D), dtype=np.float32)
    digest = hashlib.sha256()
    for start, x in blocks():
        digest.update(memoryview(x).cast("B"))
        a, b = np.searchsorted(sorted_ids, [start, start+len(x)])
        sample[order[a:b]] = x[sorted_ids[a:b]-start]
    assert digest.hexdigest() == old["vector_sha256"]
    assert np.isfinite(sample).all()
    return sample


checkpoint = work/"training.json"
if checkpoint.exists() and (work/"centers.npy").exists():
    centers = np.load(work/"centers.npy")
    training = json.loads(checkpoint.read_text())
    assert centers.shape == (K, D)
    assert training["centers_f32_sha256"] == hashlib.sha256(centers.tobytes()).hexdigest()
else:
    training = None
if training is None or len(training["training_objective"]) < ITERS:
    print(f"Drawing a frozen sample of {SAMPLE:,} documents", flush=True)
    x = sample_docs()
    sample_hash = hashlib.sha256(memoryview(x).cast("B")).hexdigest()
    if training is None:
        centers = np.ascontiguousarray(x[:K].copy())
        centers /= np.linalg.norm(centers, axis=1, keepdims=True)
        training = {
            "metric":"spherical_cosine","sample":SAMPLE,"sample_sha256":sample_hash,
            "sample_seed":SEED,"iterations":ITERS,"init":"first_8192_of_uniform_random_sample",
            "faiss_version":faiss.__version__,"fit_seconds":0.,"training_objective":[],
            "assignment":"parallel exact IndexFlatIP",
        }
    else:
        assert training["sample_sha256"] == sample_hash
    print(f"Training spherical Lloyd K-means K={K}, n={SAMPLE}, threads={THREADS}", flush=True)
    with ThreadPoolExecutor(max_workers=THREADS) as pool:
        for iteration in range(len(training["training_objective"]),ITERS):
            t=time.monotonic()
            index=faiss.IndexFlatIP(D)
            index.add(centers)
            scores,ids=search_parallel(index,x,pool)
            counts=np.bincount(ids,minlength=K)
            order=np.argsort(ids,kind="stable")
            nonempty=np.flatnonzero(counts)
            starts=np.cumsum(np.r_[0,counts[:-1]])
            sums=np.add.reduceat(x[order].astype(np.float64),starts[nonempty],axis=0)
            sums/=np.linalg.norm(sums,axis=1,keepdims=True)
            centers[nonempty]=sums.astype(np.float32)
            for j in np.flatnonzero(counts==0):
                v=x[((iteration+1)*K+j)%SAMPLE]
                centers[j]=v/np.linalg.norm(v)
            objective=float(scores.sum(dtype=np.float64))
            training["training_objective"].append(objective)
            training["fit_seconds"]+=time.monotonic()-t
            training["centers_f32_sha256"]=hashlib.sha256(centers.tobytes()).hexdigest()
            np.save(work/"centers.npy",centers)
            checkpoint.write_text(json.dumps(training,indent=2))
            print(f"Iteration {iteration+1}/{ITERS}: objective={objective:.3f}, seconds={time.monotonic()-t:.2f}, empty={int((counts==0).sum())}",flush=True)
    del x
assert np.allclose(np.linalg.norm(centers,axis=1),1,atol=1e-5)

index = faiss.IndexFlatIP(D)
index.add(centers)
counts = np.zeros(K, dtype=np.int64)
labels = np.memmap(work/"assign.u16", dtype="<u2", mode="w+", shape=(N,))
digest = hashlib.sha256()
t = time.monotonic()
with ThreadPoolExecutor(max_workers=THREADS) as pool:
    for start, x in blocks():
        digest.update(memoryview(x).cast("B"))
        _, ids = search_parallel(index, x, pool)
        assert ids.min() >= 0 and ids.max() < K
        labels[start:start+len(x)] = ids
        counts += np.bincount(ids, minlength=K)
        if start % (BLOCK*10) == 0:
            print(f"Assignment block {start//BLOCK+1}/{len(files)} ({time.monotonic()-t:.1f}s)", flush=True)
labels.flush()
assert counts.sum() == N and digest.hexdigest() == old["vector_sha256"]
label_hash = hashlib.sha256(memoryview(labels).cast("B")).hexdigest()
del labels
version = hashlib.sha256(f"spherical:{training['centers_f32_sha256']}:{label_hash}".encode()).hexdigest()
starts = np.concatenate((np.zeros(1, dtype=np.int64), np.cumsum(counts[:-1], dtype=np.int64)))
np.savez(work/"routing.npz", centers=centers, owners=np.zeros(K, dtype=np.int32),
         counts=counts, start=starts, version=np.array(version, dtype="<U64"))
freeze = {**training, "rows": N, "dimensions": D, "nlist": K,
          "vector_sha256": digest.hexdigest(), "labels_sha256": label_hash,
          "min_list": int(counts.min()), "max_list": int(counts.max()),
          "empty_lists": int((counts == 0).sum()), "assignment_seconds": time.monotonic()-t}
(work/"freeze.json").write_text(json.dumps(freeze, indent=2))
work.rename(root)
print(json.dumps(freeze), flush=True)
