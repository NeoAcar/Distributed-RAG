"""Figure of the progress report, built only from the metric logs (no numbers typed by hand).

  python make_figures.py [logs-dir]      -> figures/fig_results.pdf (and a printed summary)

Colours: the reference palette's first three categorical slots (blue, orange, aqua), which stay
distinguishable for all pairs; different markers repeat the identity for grayscale printing.
"""
from __future__ import annotations

import collections
import json
import pathlib
import statistics as st
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = pathlib.Path(__file__).resolve().parent
LOGS = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "results"  # copies of ../ivf-project/logs
BLUE, ORANGE, AQUA, GRAY = "#257de0", "#f47230", "#00b894", "#666666"
TEXT = "#191919"

plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 7.5, "axes.labelsize": 7.5, "axes.titlesize": 8, "xtick.labelsize": 7,
    "ytick.labelsize": 7, "legend.fontsize": 6.8, "axes.edgecolor": "#b3b3b3", "axes.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
    "text.color": TEXT, "axes.labelcolor": TEXT, "xtick.color": "#4d4d4d", "ytick.color": "#4d4d4d",
    "pdf.fonttype": 42, "figure.dpi": 200,
})


def load(name: str) -> list[dict]:
    path = LOGS / name
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()] if path.exists() else []


def mean_sd(v: list[float]) -> tuple[float, float]:
    return st.mean(v), (st.stdev(v) if len(v) > 1 else 0.0)


def panel_scaling(ax) -> dict:
    rows = load("audit_scaling.jsonl")
    by = collections.defaultdict(list)
    for r in rows:
        by[r["default_parallelism"]].append(r["seconds"])
    threads = sorted(by)
    base = st.mean(by[1])
    speed = [base / st.mean(by[t]) for t in threads]
    err = [base / st.mean(by[t]) * (st.stdev(by[t]) / st.mean(by[t])) for t in threads]
    ax.plot([1, 16], [1, 16], color="#cccccc", lw=1.0, zorder=1)
    ax.text(10.6, 14.2, "ideal", color=GRAY, fontsize=6.8, rotation=30, ha="right", va="center")
    ax.errorbar(threads, speed, yerr=err, color=BLUE, marker="o", ms=4, lw=1.6, capsize=2, zorder=3)
    for t, s in zip(threads, speed):
        if t in (8, 16):
            ax.annotate(f"{s:.1f}×", (t, s), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=7)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log", base=2)
    ax.set_xticks(threads, [str(t) for t in threads])
    ax.set_yticks([1, 2, 4, 8, 16], ["1", "2", "4", "8", "16"])
    ax.set_xlabel("Spark threads, local[n]")
    ax.set_ylabel("speed-up over 1 thread")
    ax.set_title("(a) Audit of 8.84M passages", loc="left")
    ax.grid(True)
    return {t: (round(s, 2), round(st.mean(by[t]), 1), round(st.stdev(by[t]), 2)) for t, s in zip(threads, speed)}


def panel_workers(ax) -> dict:
    jobs = [("audit", "audit\n(8.84M rows)"), ("assign", "assign 1M\n(k=1024)"), ("kmeans_fit", "KMeans\n(k=256)")]
    out: dict = {}
    for wi, (w, color) in enumerate([(1, GRAY), (2, BLUE)]):
        rows = load(f"standalone_w{w}.jsonl")
        vals, errs = [], []
        for stage, _ in jobs:
            # The first audit/assign run in a session also pays for JVM and executor start-up; use the
            # warm repeats. KMeans runs are separate processes (3 repeats).
            v = [r["seconds"] for r in rows if r["stage"] == stage and r["status"] == "ok"
                 and (stage == "kmeans_fit" or r["repeat"] >= 1)]
            out[(stage, w)] = v
            m, sd = mean_sd(v)
            vals.append(m)
            errs.append(sd)
        x = [i + (wi - 0.5) * 0.38 for i in range(len(jobs))]
        ax.bar(x, vals, width=0.34, color=color, yerr=errs, error_kw={"lw": 0.8, "capsize": 2, "ecolor": "#4d4d4d"},
               label=f"{w} worker" + ("s" if w > 1 else ""), edgecolor="none")
    for i, (stage, _) in enumerate(jobs):
        m1, m2 = st.mean(out[(stage, 1)]), st.mean(out[(stage, 2)])
        ax.annotate(f"{m1 / m2:.2f}×", (i + 0.19, m2), textcoords="offset points", xytext=(0, 3), ha="center", fontsize=6.8)
    ax.set_xticks(range(len(jobs)), [n for _, n in jobs])
    ax.set_ylabel("seconds (warm mean)")
    ax.set_title("(b) Standalone, one machine", loc="left")
    ax.legend(frameon=False, loc="upper right", handlelength=1.0)
    ax.grid(True, axis="y")
    ax.set_axisbelow(True)
    return {f"{s}_{w}w": [round(x, 1) for x in v] for (s, w), v in out.items()}


def search_points(label: str, key: str, k: int | None = 1024) -> list[dict]:
    rows = [r for r in load("metrics.jsonl") if r["stage"] == "baseline_search" and r["label"] == label and r["tag"] == "1m"
            and r["status"] == "ok" and (k is None or r.get("k") in (k, None))]
    latest: dict = {}
    for r in rows:
        latest[r.get(key)] = r
    return [latest[v] for v in sorted(latest, key=lambda v: (v is None, v))]


def panel_retrieval(ax) -> None:
    # The FAISS and Spark IVF curves coincide, so the FAISS one is drawn as a wide pale band below.
    for label, key, name, color, marker, style in [
            ("faiss", "nprobe", "FAISS IVF-Flat", BLUE, "o", dict(lw=5, alpha=0.35, ms=6, zorder=2)),
            ("spark", "nprobe", "Spark-built lists", ORANGE, "s", dict(lw=1.3, ms=3.5, zorder=3)),
            ("hnsw", "ef_search", "FAISS HNSW", AQUA, "^", dict(lw=1.4, ms=4, zorder=3))]:
        pts = search_points(label, key)
        if not pts:
            continue
        xs = [p["qps_mean"] for p in pts]
        ys = [p["overlap_at_10"] for p in pts]
        ax.plot(xs, ys, color=color, marker=marker, label=name, mec="white", mew=0.5, **style)
    ax.axhline(1.0, color="#bbbbbb", lw=0.8)
    ax.text(0.02, 1.006, "exact search (Flat)", transform=ax.get_yaxis_transform(), color=GRAY, fontsize=6.6, ha="left", va="bottom")
    ax.set_xscale("log")
    ax.set_ylim(0.42, 1.06)
    ax.set_xlabel("queries per second (8 threads)")
    ax.set_ylabel("overlap@10 with exact")
    ax.set_title("(c) Retrieval on 1M passages, k=1024", loc="left")
    ax.legend(frameon=False, loc="lower left")
    ax.grid(True, which="major")


def main() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.05), gridspec_kw={"width_ratios": [0.95, 1.15, 1.35]})
    scaling = panel_scaling(axes[0])
    workers = panel_workers(axes[1])
    panel_retrieval(axes[2])
    fig.tight_layout(pad=0.4, w_pad=1.0)
    (HERE / "figures").mkdir(exist_ok=True)
    out = HERE / "figures" / "fig_results.pdf"
    fig.savefig(out, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(out.with_suffix(".png"), bbox_inches="tight", pad_inches=0.02)
    print("scaling", scaling)
    print("workers", workers)
    print("wrote", out)


if __name__ == "__main__":
    main()
