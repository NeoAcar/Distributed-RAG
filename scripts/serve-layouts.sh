#!/usr/bin/env bash
# Start one listener per requested layout that includes this worker.
set -eu
cd /srv/ivf
source scripts/cluster-env.sh
tag=${1:?rows-lists}
id=${2:?zero-based worker id}
offset=${3:?port offset}
shift 3
children=()
trap 'for pid in "${children[@]}"; do kill "$pid" 2>/dev/null || true; done' EXIT
for p in "$@"; do
  if (( id < p )); then
    python -m distrag.search "artifacts/$tag/$p" "$id" --host "$SPARK_LOCAL_IP" --port "$((offset+p))" &
    children+=($!)
  fi
done
wait -n
