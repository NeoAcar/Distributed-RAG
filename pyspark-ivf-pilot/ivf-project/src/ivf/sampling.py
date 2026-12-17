"""Deterministic, engine-independent sampling by a hash of the passage id.

Every passage gets a number in [0, 1) that depends only on its id and a salt, computed identically in
Spark and in plain Python. So the same subset is selected on a laptop, in a cluster and in FAISS
scripts, and smaller subsets are contained in larger ones (nested). A prefix of the corpus file is
not usable instead: MS MARCO is ordered, and only about 3% of the dev relevant passages are in the
first 10% of the corpus.
"""
from __future__ import annotations

import hashlib

_MOD = float(2**32)


def hash01(passage_id: str, salt: str) -> float:
    """First 32 bits of md5(salt:id), scaled to [0, 1)."""
    return int(hashlib.md5(f"{salt}:{passage_id}".encode("utf-8")).hexdigest()[:8], 16) / _MOD


def hash01_col(id_col, salt: str):
    """Same value as hash01, as a Spark column expression."""
    from pyspark.sql import functions as F

    digest = F.md5(F.concat(F.lit(salt + ":"), id_col.cast("string")))
    return F.conv(F.substring(digest, 1, 8), 16, 10).cast("double") / F.lit(_MOD)
