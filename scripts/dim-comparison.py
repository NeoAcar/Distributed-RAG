"""Summarize paired retrieval changes in percentage points at fixed worker limits."""
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "results" / "dim-study"
LIMITS = (10, 25, 50, 100, 122, 200, 500, 1000)
NAMES = {
    "contiguous": "Untouched",
    "random": "Random",
    "energy": "Energy",
    "document": "Global moment",
    "ivf": "IVF-aware",
    "hadamard": "Hadamard",
    "rotation": "Rotation",
}
METRICS = {"recall": "Labeled Recall@10", "overlap": "Overlap@10", "coverage": "Coverage@10"}


def load():
    rows = [json.loads(line) for line in (ROOT / "retrieval-all.jsonl").read_text().splitlines()]
    index = {(r["layout"], r["limit"]): r for r in rows}
    if len(index) != len(rows) or set(index) != {(k, l) for k in NAMES for l in LIMITS}:
        raise ValueError("Incomplete or repeated configuration")
    if len({r["ivf_digest"] for r in rows}) != 1:
        raise ValueError("IVF reference mismatch")
    for name in NAMES:
        last = 0
        for limit in LIMITS:
            row = index[name, limit]
            base = index["contiguous", limit]
            if (row["queries"], row["workers"], row["probes"]) != (3490, 8, 64):
                raise ValueError("Unexpected study parameters")
            if row["modeled_bytes"] != base["modeled_bytes"] or not (
                last <= row["coverage"] <= row["ivf_overlap"] + 1e-10
                and row["overlap"] <= row["coverage"] + 1e-10
            ):
                raise ValueError(f"Inconsistent candidate or traffic accounting for {name}, {limit}")
            last = row["coverage"]
            for metric in METRICS:
                pair = row["vs_contiguous"][metric]
                if not math.isclose(pair["delta"], row[metric] - base[metric], abs_tol=1e-10):
                    raise ValueError(f"Incorrect baseline for {name}, {limit}, {metric}")
    return index


def main():
    rows = load()
    print("# Does changing dimensions improve retrieval?\n")
    print("Each row compares layouts with the same number of hits per worker. "
          "The untouched column is the absolute percentage for contiguous 48-dimensional slices. "
          "All other columns show **changes in percentage points** versus that row’s untouched result. "
          "Positive values favor the transformation. All layouts use the same one-round cutoff merge.\n")
    print("The local FP32 run uses 3,490 evaluation queries, 8 workers, 64 shared IVF probes "
          "and the same exhaustive top-ten sets. The local limit applies across all probed lists combined. "
          "The query and document transforms were fixed before the sweep. "
          "Workers send the same number of bytes at a given limit.\n")
    for metric, title in METRICS.items():
        print(f"## {title}\n")
        print("| Hits per worker | " + " | ".join(NAMES.values()) + " |")
        print("|---:" * (1 + len(NAMES)) + "|")
        for limit in LIMITS:
            base = rows["contiguous", limit][metric]
            gains = [100 * rows[name, limit]["vs_contiguous"][metric]["delta"]
                     for name in NAMES if name != "contiguous"]
            print(f"| {limit} | {100 * base:.2f}% | " + " | ".join(f"{g:+.2f}" for g in gains) + " |")
        print()
    print("## Paired uncertainty\n")
    print("Each cell below is the mean change in percentage points and its approximate 95% interval "
          "for the difference across queries. Intervals use the paired standard error and treat queries "
          "as independent. They are exploratory, with no adjustment for selecting among multiple "
          "layouts and limits. A win means that query’s labeled recall increased. Ties are omitted "
          "from the win and loss counts.\n")
    print("| Hits | Layout | Recall change | Wins / losses | Overlap change | Coverage change |")
    print("|---:|---|---:|---:|---:|---:|")
    for limit in LIMITS:
        for name, label in NAMES.items():
            if name == "contiguous":
                continue
            pair = rows[name, limit]["vs_contiguous"]
            fields = [str(limit), label]
            for metric in METRICS:
                p = pair[metric]
                gain, margin = 100 * p["delta"], 196 * p["paired_se"]
                fields.append(f"{gain:+.2f} [{gain-margin:+.2f}, {gain+margin:+.2f}]")
                if metric == "recall":
                    fields.append(f"{p['wins']} / {p['losses']}")
            print("| " + " | ".join(fields) + " |")


if __name__ == "__main__":
    main()
