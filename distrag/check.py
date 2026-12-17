"""Compare IDs and routing work for every query, including the fully probed scan."""

import argparse
import json
from pathlib import Path


def read(path):
    records = {}
    for line in path.read_text().splitlines():
        r = json.loads(line)
        key = (r["query"], r["repeat"], r["nprobe"])
        if key in records:
            raise ValueError("Repeated measurement")
        records[key] = r
    if not records:
        raise ValueError("No measurements")
    return records


def check(root):
    results = {}
    for split in ["validation", "evaluation"]:
        direct = read(root / f"direct-{split}.jsonl")
        comparisons = {}
        score_mismatch = 0
        for (qid, rep, p), r in direct.items():
            if p == r["nlist"] and r["ids"] != direct[qid, rep, 0]["ids"]:
                score_mismatch += 1
        for log in sorted(
            [
                *root.glob(f"remote*-{split}.jsonl"),
                *root.glob(f"loopback*-{split}.jsonl"),
            ]
        ):
            other = read(log)
            if other.keys() != direct.keys():
                raise ValueError(f"Missing measurements: {log}")
            mismatch = 0
            changed_work = 0
            for key, r in other.items():
                if r["ids"] != direct[key]["ids"]:
                    mismatch += 1
                if sum(r["counts"]) != sum(direct[key]["counts"]):
                    changed_work += 1
            comparisons[log.stem] = dict(
                measurements=len(other),
                id_mismatch=mismatch,
                work_mismatch=changed_work,
            )
        if not comparisons:
            raise ValueError("No network runs")
        results[split] = dict(
            full_probe_id_mismatch=score_mismatch, comparisons=comparisons
        )
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("path", type=Path)
    root = parser.parse_args().path
    report = check(root)
    (root / "agreement.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))
    if any(
        r["full_probe_id_mismatch"]
        or any(
            c["id_mismatch"] or c["work_mismatch"] for c in r["comparisons"].values()
        )
        for r in report.values()
    ):
        raise SystemExit(1)
