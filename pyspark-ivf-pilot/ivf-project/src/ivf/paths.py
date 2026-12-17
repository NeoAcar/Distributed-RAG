"""Data layout and config loading. Every stage takes one --data-root (local dir or gs://)."""
from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path

DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "conf" / "config.yaml"


def is_remote(uri: str) -> bool:
    return "://" in uri and not uri.startswith("file://")


def join(base: str, *parts: str) -> str:
    """Join with forward slashes so the same code works for local paths and gs:// URIs."""
    out = base.rstrip("/\\")
    for p in parts:
        out += "/" + p.strip("/\\")
    return out


def model_tag(model: str) -> str:
    """'sentence-transformers/all-MiniLM-L6-v2' -> 'all-MiniLM-L6-v2' (safe as a directory name)."""
    return re.sub(r"[^A-Za-z0-9._-]", "_", model.split("/")[-1])


@dataclass(frozen=True)
class Layout:
    root: str

    @property
    def raw_corpus(self) -> str:
        return join(self.root, "raw", "corpus")

    @property
    def raw_queries(self) -> str:
        return join(self.root, "raw", "queries")

    def qrels(self, split: str = "dev") -> str:
        return join(self.root, "raw", "qrels", f"{split}.tsv")

    @property
    def clean(self) -> str:
        return join(self.root, "clean")

    def subset(self, name: str) -> str:
        """Filtered copy of `clean` (stage 01b), e.g. 'pilot' or '1m'."""
        return join(self.root, "subset", name)

    def emb(self, model: str, tag: str | None = None) -> str:
        return join(self.root, "emb", model_tag(model), "corpus" + (f"-{tag}" if tag else ""))

    def query_emb(self, model: str) -> str:
        return join(self.root, "emb", model_tag(model), "queries")

    def index(self, model: str, k: int, tag: str | None = None) -> str:
        return join(self.root, "index", model_tag(model) + (f"-{tag}" if tag else ""), f"k={k}")

    def assigned(self, model: str, k: int, tag: str | None = None, variant: str = "arrow") -> str:
        """Stage 04 output: (id, cluster, emb), before the lists are sorted."""
        return join(self.root, "assigned", model_tag(model) + (f"-{tag}" if tag else ""), f"k={k}", variant)

    def gt(self, model: str) -> str:
        return join(self.root, "gt", model_tag(model))

    @property
    def reports(self) -> str:
        return join(self.root, "reports")


def load_config(path: str | os.PathLike | None = None) -> dict:
    """Load conf/config.yaml. Returns {} if the file is absent (e.g. on a cluster driver)."""
    import yaml

    p = Path(path) if path else DEFAULT_CONFIG
    if not p.exists():
        return {}
    with open(p, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def default_data_root() -> str | None:
    return os.environ.get("IVF_DATA_ROOT")
