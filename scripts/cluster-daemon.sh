#!/usr/bin/env bash
set -eu
cd /srv/ivf
source scripts/cluster-env.sh
case "$1" in
  master) exec "$SPARK_HOME/bin/spark-class" org.apache.spark.deploy.master.Master --host "$SPARK_MASTER_HOST" --port 7077 ;;
  worker) exec "$SPARK_HOME/bin/spark-class" org.apache.spark.deploy.worker.Worker --host "$SPARK_LOCAL_IP" --cores 2 --memory 8g --work-dir /tmp/ivf-spark "spark://$SPARK_MASTER_HOST:7077" ;;
  serve) exec python -m distrag.search "$2" "$3" --host "$SPARK_LOCAL_IP" ;;
  *) exit 2 ;;
esac
