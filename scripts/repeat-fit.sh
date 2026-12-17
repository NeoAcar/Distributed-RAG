#!/usr/bin/env bash
# A separate, serial timing pass after ingestion and retrieval finish.
# Start with the master and all eight two-core workers running.
set -euo pipefail
connect=${CONNECT:?Set CONNECT to the cluster SSH wrapper}
out=${OUT:-results/full-cloud}
mkdir -p "$out"
for p in 8 4 2 local; do
  file="$out/fit-$p-repeat.json"
  if [[ -s $file ]]; then continue; fi
  target=0
  driver=10.83.0.10
  master=spark://10.83.0.10:7077
  hosts=$p
  if [[ $p == local ]]; then
    target=1
    driver=127.0.0.1
    master='local[2]'
    hosts=1
  fi
  echo "Repeat $p at $(date -u)"
  "$connect" "$target" "set -e; cd /srv/ivf; export SPARK_HOME=/srv/ivf/spark-dist SPARK_LOCAL_IP=$driver; mkdir -p /tmp/ivf-repeat; base=/tmp/ivf-repeat/run-$p; if [[ ! -s \$base.json ]]; then bash scripts/fit.sh '$master' $hosts \$base >\$base.log 2>&1 || { tail -16 \$base.log >&2; exit 1; }; fi; cat \$base.json" >"$file.tmp"
  jq -es --argjson n "$hosts" 'length==2 and .[1].hosts==$n and .[1].iterations==12 and .[0].sample_sha256==.[1].sample_sha256 and .[0].centers_f32_sha256==.[1].centers_f32_sha256 and .[1].fit_s>0' "$out/fit-$p.json" "$file.tmp"
  mv "$file.tmp" "$file"
done
