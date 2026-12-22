"""Build a shared 48-dimensional global-centroid target from frozen IVF centers."""
import hashlib
import json
from pathlib import Path
import numpy as np

index = np.load("artifacts/cloud-mirror/routing.npz")
centers = index["centers"]
freeze = json.loads(Path("results/full-cloud/freeze.json").read_text())
assert hashlib.sha256(centers.tobytes()).hexdigest() == freeze["centers_f32_sha256"]
weights = index["counts"].astype(np.float64)
weights /= weights.sum()
x = centers.astype(np.float64)
x -= weights @ x
cov = (x.T * weights) @ x
values, vectors = np.linalg.eigh(cov)
basis = vectors[:, -48:][:, ::-1]
for col in basis.T:
    if col[np.argmax(np.abs(col))] < 0:
        col *= -1
target = (x @ basis).astype("<f4")
target.tofile("artifacts/fit/global-centroid-pca48.f32")
print("Between-centroid variance retained:", values[-48:].sum()/values.sum())
