#!/usr/bin/env bash
# Run on the coordinator after starting two 2-core Spark workers.
set -eu
cd /srv/ivf
n=${1:?pass a corpus size}
lists=${2:-1024}
mkdir -p results logs artifacts
tag=${n}-${lists}
for p in 1 2; do
  export CORES=$((p*2))
  source scripts/cluster-env.sh
  base=artifacts/spark-$tag-$p
  if [ ! -f "$base/routing.npz" ]; then
    python scripts/measure-build.py distrag.spark build --data "${DATA:-data}" --master "spark://$SPARK_MASTER_HOST:7077" --rows "$n" --workers 2 --lists "$lists" --out "$base" --metrics "results/build-$tag-$p.json"
  fi
  if [ "$p" -eq 2 ]; then
    python -m distrag.spark pack --out "$base" --metrics "results/pack-$tag.json"
    python -m distrag.build --out "$base" --verify
  fi
done
if [ ! -f "artifacts/numpy-$tag/routing.npz" ]; then
   python scripts/measure-build.py distrag.build --data "${DATA:-data}" --rows "$n" --workers 2 --lists "$lists" --out "artifacts/numpy-$tag" --metrics "results/numpy-$tag.json"
fi
