#!/usr/bin/env bash
# Create a Dataproc cluster with N workers. N=0 creates a single-node cluster (the 1-machine reference).
#   scripts/gcp_create_cluster.sh 4      -> cluster "ivf-w4"
#   scripts/gcp_create_cluster.sh 0      -> cluster "ivf-w0" (single node)
# The cluster deletes itself after MAX_IDLE without jobs. Delete it sooner with:
#   gcloud dataproc clusters delete ivf-w4 --region $GCP_REGION
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/gcp_env.sh"

WORKERS="${1:?usage: gcp_create_cluster.sh <num-workers: 0|2|3|4...>}"
NAME="${CLUSTER_PREFIX}-w${WORKERS}"

COMMON=(
  --project "${GCP_PROJECT}" --region "${GCP_REGION}"
  --image-version "${IMAGE_VERSION}"
  --bucket "${GCS_BUCKET}"
  --max-idle "${MAX_IDLE}"
  --master-machine-type "${MASTER_TYPE}" --master-boot-disk-size 100GB
  --properties "spark:spark.sql.execution.arrow.pyspark.enabled=true,spark:spark.sql.execution.arrow.maxRecordsPerBatch=10000,spark:spark.dynamicAllocation.enabled=false"
)

if [ "${WORKERS}" = "0" ]; then
  gcloud dataproc clusters create "${NAME}" "${COMMON[@]}" --single-node
elif [ "${WORKERS}" -lt 2 ]; then
  echo "Dataproc standard clusters need at least 2 workers; use 0 for single-node." >&2; exit 1
else
  gcloud dataproc clusters create "${NAME}" "${COMMON[@]}" \
    --num-workers "${WORKERS}" --worker-machine-type "${WORKER_TYPE}" --worker-boot-disk-size 100GB
fi

echo "Created ${NAME}. It auto-deletes after ${MAX_IDLE} idle."
