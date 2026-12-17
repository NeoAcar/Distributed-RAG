#!/usr/bin/env bash
# FAISS baselines and evaluation on the same vectors, one process per index.
#   IVF_DATA_ROOT=~/ivf-data scripts/run_baselines.sh <model> <tag> <k> [python] [index...]
# Order: flat first (it writes the exact ground truth that the others need).
set -euo pipefail
MODEL="${1:?model}"; TAG="${2:?tag}"; K="${3:?k}"; PY="${4:-python}"; shift 4 || true
INDEXES=("$@")
[ "${#INDEXES[@]}" -gt 0 ] || INDEXES=(flat ivf hnsw spark)
export IVF_TMP="${IVF_TMP:-${IVF_DATA_ROOT}/tmp}"
mkdir -p "${IVF_TMP}"
run() { "${PY}" -I -m ivf.faiss_baselines --data-root "${IVF_DATA_ROOT}" --model "${MODEL}" --tag "${TAG}" --threads 8 "$@" 2>/dev/null \
  | grep --line-buffered -E '^IVF_METRIC' | cut -c1-40 || { echo "FAILED: $*" >&2; exit 1; }; }
for i in "${INDEXES[@]}"; do
  echo "== ${i} k=${K}"
  case "${i}" in
    flat)  run --index flat --label exact ;;
    ivf)   run --index ivf --k "${K}" --label faiss ;;
    hnsw)  run --index hnsw --label hnsw ;;
    spark) run --index lists --k "${K}" --label spark ;;
    single) run --index lists --k "${K}" --index-tag "${TAG}-single" --label single ;;
    *) echo "unknown index ${i}" >&2; exit 1 ;;
  esac
done
