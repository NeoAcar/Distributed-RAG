#!/bin/bash
# After the four Spark fits, assign every row with each matching model.
set -euo pipefail
connect=${CONNECT:?Set CONNECT to the cluster SSH wrapper}
out=${OUT:-results/full-cloud}
mkdir -p "$out" logs
prefix='set -e; cd /srv/ivf; export SPARK_HOME=/srv/ivf/spark-dist STAGE=Assign'
"$connect" 0 'cd /srv/ivf; test "$(find data/rowcache -name "*.npy"|wc -l)" -eq 270'
for p in local 2 4 8; do
 if [[ -s "$out/assign-$p.json" ]]; then continue; fi
 echo "Starting $p assignment at $(date -u)"
 if [[ $p == local ]]; then
  node=1
  ip=127.0.0.1
  master='local[2]'
  hosts=1
  base=/tmp/fit1/assign-local
  centers=/tmp/fit1/local2.f32
 else
  node=0
  ip=10.83.0.10
  master=spark://10.83.0.10:7077
  hosts=$p
  base=artifacts/fit/assign-$p
  centers=artifacts/fit/spark$p.f32
 fi
 "$connect" "$node" "$prefix; export SPARK_LOCAL_IP=$ip CENTERS=$centers; if [[ ! -s $base.json ]]; then bash scripts/fit.sh '$master' $hosts $base >$base.log 2>&1 || { tail -30 $base.log >&2; exit 1; }; fi; cat $base.json" >"$out/assign-$p.tmp"
 jq -e --argjson hosts "$hosts" '.hosts==$hosts and .rows==8841823 and (.blocks_per_host|add)==270' "$out/assign-$p.tmp"
 mv "$out/assign-$p.tmp" "$out/assign-$p.json"
done
jq -es 'length==4 and (map(.centers_f32_sha256)|unique|length)==1 and (map(.labels_sha256)|unique|length)==1' "$out"/assign-*.json
echo "Freezing index at $(date -u)"
"$connect" 0 'set -e; cd /srv/ivf; if [[ ! -s artifacts/freeze.json ]]; then target/release/distrag freeze data artifacts/fit/spark8.f32 artifacts/fit/assign-8.u16 artifacts/frozen >artifacts/freeze.tmp && mv artifacts/freeze.tmp artifacts/freeze.json; fi; cat artifacts/freeze.json' >"$out/freeze.tmp"
jq -e '.rows==8841823 and (.layouts.lpt8.loads | add)==8841823' "$out/freeze.tmp"
mv "$out/freeze.tmp" "$out/freeze.json"
