#!/usr/bin/env bash
# Start or stop a Spark Standalone cluster of worker processes on this machine (pseudo-distributed).
#   scripts/standalone_local.sh start 2 [cores-per-worker] [memory-per-worker]
#   scripts/standalone_local.sh stop
# The same processes run on a real cluster: one master, one worker per machine. Only then are the
# results multi-node; on one machine all workers share the same CPUs, so never report them as scaling
# across machines.
set -euo pipefail

PORT="${SPARK_MASTER_PORT:-7077}"
DIR="${STANDALONE_DIR:-${HOME}/ivf-data/standalone}"
PIDS="${DIR}/pids"

start() {
  local workers="${1:?number of workers}" cores="${2:-4}" mem="${3:-5g}"
  if [ -f "${PIDS}" ]; then echo "already running (${PIDS}); stop it first" >&2; exit 1; fi
  local spark_home; spark_home="$(python -c 'import os, pyspark; print(os.path.dirname(pyspark.__file__))')"
  mkdir -p "${DIR}/logs" "${DIR}/work"
  export SPARK_HOME="${spark_home}" SPARK_LOCAL_IP=127.0.0.1 SPARK_MASTER_HOST=127.0.0.1
  nohup "${spark_home}/bin/spark-class" org.apache.spark.deploy.master.Master --host 127.0.0.1 --port "${PORT}" \
    --webui-port 18080 > "${DIR}/logs/master.log" 2>&1 &
  echo $! > "${PIDS}"
  for _ in $(seq 1 60); do grep -q "Started Master\|started at spark" "${DIR}/logs/master.log" 2>/dev/null && break; sleep 0.5; done
  for i in $(seq 1 "${workers}"); do
    nohup "${spark_home}/bin/spark-class" org.apache.spark.deploy.worker.Worker "spark://127.0.0.1:${PORT}" \
      --cores "${cores}" --memory "${mem}" --webui-port "$((18080 + i))" --work-dir "${DIR}/work" \
      > "${DIR}/logs/worker-${i}.log" 2>&1 &
    echo $! >> "${PIDS}"
  done
  for _ in $(seq 1 60); do
    [ "$(grep -c "Registering worker" "${DIR}/logs/master.log" 2>/dev/null || true)" -ge "${workers}" ] && break; sleep 0.5
  done
  echo "master spark://127.0.0.1:${PORT}  workers: ${workers} x ${cores} cores, ${mem} (one machine, not multi-node)"
}

stop() {
  if [ ! -f "${PIDS}" ]; then echo "not running"; return; fi
  while read -r pid; do kill "${pid}" 2>/dev/null || true; done < "${PIDS}"
  rm -f "${PIDS}"
  sleep 2
}

case "${1:-}" in
  start) shift; start "$@" ;;
  stop) stop ;;
  *) echo "usage: $0 start <workers> [cores] [memory] | stop" >&2; exit 1 ;;
esac
