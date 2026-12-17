#!/usr/bin/env bash
# Local pilot on one machine: build and evaluate the index on the 1M subset (after subset + embed).
#   IVF_DATA_ROOT=~/ivf-data scripts/run_local_pilot.sh <model> <tag> <k> [spark-master] [python]
# Every step appends to logs/metrics.jsonl. Run from the repository root.
set -euo pipefail
MODEL="${1:?model}"; TAG="${2:?tag}"; K="${3:?k}"; MASTER="${4:-local[8]}"; PY="${5:-python}"
export IVF_DRIVER_MEMORY="${IVF_DRIVER_MEMORY:-12g}" IVF_TMP="${IVF_TMP:-${IVF_DATA_ROOT}/tmp}"
mkdir -p "${IVF_TMP}"
run() { echo "== $*"; "${PY}" -I -m "$@" 2>/dev/null | grep --line-buffered -E '^IVF_METRIC|^ERROR' || { echo "FAILED: $*" >&2; exit 1; }; }

run ivf.train_kmeans --master "${MASTER}" --data-root "${IVF_DATA_ROOT}" --model "${MODEL}" --tag "${TAG}" --k "${K}"
run ivf.assign       --master "${MASTER}" --data-root "${IVF_DATA_ROOT}" --model "${MODEL}" --tag "${TAG}" --k "${K}" --variant arrow --sink parquet
run ivf.build_lists  --master "${MASTER}" --data-root "${IVF_DATA_ROOT}" --model "${MODEL}" --tag "${TAG}" --k "${K}" --variant arrow --shards 8
run ivf.assign       --master "${MASTER}" --data-root "${IVF_DATA_ROOT}" --model "${MODEL}" --tag "${TAG}" --k "${K}" --compare
