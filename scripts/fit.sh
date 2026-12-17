#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ -z ${SPARK_HOME:-} ]]; then
  spark_dirs=(.venv/lib/python*/site-packages/pyspark)
  export SPARK_HOME="$PWD/${spark_dirs[0]}"
fi
if [[ -x .runtime/java17/bin/java ]]; then export JAVA_HOME="$PWD/.runtime/java17"; fi
java=${JAVA_HOME:+$JAVA_HOME/bin/}java
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p artifacts/fit/classes logs
if [[ ${1:-} == compile ]]; then
 "$java" -Xmx1g -cp "$SPARK_HOME/jars/*" scala.tools.nsc.Main -usejavacp -d artifacts/fit/classes spark/*.scala
 (cd artifacts/fit/classes; zip -q ../fit.jar *.class)
 exit
fi
input=(data/fit.f32)
if [[ ${STAGE:-Fit} == Assign ]]; then input=("$PWD" "${CENTERS:?Specify CENTERS}"); fi
mode=$1
hosts=$2
out=$3
driver=${SPARK_LOCAL_IP:-127.0.0.1}
export SPARK_LOCAL_IP=$driver
"$SPARK_HOME/bin/spark-submit" --master "$mode" --driver-memory 3g --executor-memory 4g --class "${STAGE:-Fit}" \
 --conf "spark.driver.host=$driver" --conf spark.ui.enabled=false --conf spark.ui.showConsoleProgress=false \
 --conf spark.executor.cores=2 --conf spark.cores.max=$((2*hosts)) --conf spark.sql.adaptive.enabled=false \
 --conf spark.executorEnv.OPENBLAS_NUM_THREADS=1 --conf spark.executorEnv.OMP_NUM_THREADS=1 \
 artifacts/fit/fit.jar "${input[@]}" "$out" "$hosts"
