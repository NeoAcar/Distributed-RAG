"""The streaming reference must keep deterministic IDs at the cutoff."""
from pathlib import Path
import runpy

import numpy as np
import pytest

torch = pytest.importorskip("torch")
top = runpy.run_path(str(Path(__file__).parents[1] / "scripts/dim-truth.py"))["top"]


@pytest.mark.parametrize("width", [17, 100, 101, 300])
def test_reference_ties_and_short_blocks(width):
    rng = np.random.default_rng(411)
    scores = rng.integers(-6, 5, size=(10, width)).astype(np.float32)
    scores[0] = 1
    values, indices = top(torch.from_numpy(scores), 32768, 100)
    order = np.argsort(-scores, kind="stable")[:, :100]
    np.testing.assert_array_equal(values, np.take_along_axis(scores, order, axis=1))
    np.testing.assert_array_equal(np.sort(indices, axis=1), np.sort(order + 32768, axis=1))
