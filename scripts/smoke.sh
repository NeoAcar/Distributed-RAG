#!/usr/bin/env bash
# Tiny Spark build on the existing 10k cut, followed by a Rust loading and routing check.
set -euo pipefail
export PYTHONPATH="$PWD" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' SPARK_LOCAL_IP=127.0.0.1
export PYSPARK_PYTHON=${PYTHON:-"$PWD/.venv/bin/python"}
if [[ -z ${JAVA_HOME:-} ]]; then
  for jvm in "$PWD/.runtime/java17" /usr/lib/jvm/java-{17,11,8}-openjdk-amd64; do
    if [[ -x "$jvm/bin/java" ]]; then export JAVA_HOME="$jvm"; break; fi
  done
fi
if [[ -n ${JAVA_HOME:-} ]]; then "$JAVA_HOME/bin/java" -version; fi
root=${1:-artifacts/bridge}
data=${DATA:-data/paired}
"$PYSPARK_PYTHON" -m distrag.spark build --data "$data" --rows 10000 --lists 128 --workers 2 --out "$root" --master 'local[2]'
"$PYSPARK_PYTHON" -m distrag.spark pack --out "$root"
bin=${BINARY:-target/release/distrag}
exact=$("$bin" query "$root" "$data/queries.npy" 0 0)
all=$("$bin" query "$root" "$data/queries.npy" 0 128)
[[ "$exact" == "$all" ]] || { echo "Full probe failed" >&2; exit 1; }
echo "Spark index passed Rust search check"
