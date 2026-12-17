#!/usr/bin/env bash
# Run the same fixed jobs on a local Spark Standalone cluster with N worker processes (one machine).
#   scripts/run_standalone_test.sh <workers> <model> <tag> <k> [python] [cores-per-worker] [repeats]
# Data, partitions and parameters are the same for every worker count; only the number of worker
# processes (and so the total cores) changes. Results go to logs/standalone_w<N>.jsonl.
# One machine: this checks that the pipeline runs on a real cluster manager with separate executors and
# network shuffles; it is NOT a multi-node measurement.
set -euo pipefail
WORKERS="${1:?workers}"; MODEL="${2:?model}"; TAG="${3:?tag}"; K="${4:?k}"; PY="${5:-python}"; CORES="${6:-4}"; REPEATS="${7:-3}"
MASTER_URL="spark://127.0.0.1:7077"
LOG="logs/standalone_w${WORKERS}.jsonl"
export SPARK_LOCAL_IP=127.0.0.1 IVF_DRIVER_MEMORY="${IVF_DRIVER_MEMORY:-4g}" IVF_TMP="${IVF_TMP:-${IVF_DATA_ROOT}/tmp}"
EXEC="--conf spark.executor.memory=4g --conf spark.executor.cores=${CORES} --conf spark.cores.max=$((WORKERS * CORES))"
run() { "${PY}" -I -m "$@" --log "${LOG}" 2>/dev/null | grep --line-buffered -E '^IVF_METRIC' | cut -c1-40 || { echo "FAILED: $*" >&2; exit 1; }; }

rm -f "${LOG}"
scripts/standalone_local.sh start "${WORKERS}" "${CORES}" 4g
trap 'scripts/standalone_local.sh stop' EXIT

run ivf.audit --master "${MASTER_URL}" ${EXEC} --data-root "${IVF_DATA_ROOT}" --summary-only --repeat "${REPEATS}"
run ivf.assign --master "${MASTER_URL}" ${EXEC} --data-root "${IVF_DATA_ROOT}" --model "${MODEL}" --tag "${TAG}" --k "${K}" --variant arrow --sink noop --partitions 32 --repeat "${REPEATS}"
for r in $(seq 1 "${REPEATS}"); do
  run ivf.train_kmeans --master "${MASTER_URL}" ${EXEC} --data-root "${IVF_DATA_ROOT}" --model "${MODEL}" --tag "${TAG}" --k 256 --train-rows 65536 --max-iter 10 --tol 0 --out-tag "standalone-w${WORKERS}"
done
echo "done: ${LOG}"
