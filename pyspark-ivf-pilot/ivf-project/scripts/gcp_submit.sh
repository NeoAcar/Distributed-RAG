#!/usr/bin/env bash
# Submit a PySpark job to a cluster created by gcp_create_cluster.sh.
#   scripts/gcp_submit.sh <num-workers> jobs/audit_job.py [job args...]
# --data-root is added automatically from DATA_ROOT. Dynamic allocation is off, so the executor
# count is fixed and scaling numbers are comparable across runs.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${HERE}/gcp_env.sh"
ROOT="$(dirname "${HERE}")"

WORKERS="${1:?usage: gcp_submit.sh <num-workers> <job.py> [args...]}"
JOB="${2:?usage: gcp_submit.sh <num-workers> <job.py> [args...]}"
shift 2
NAME="${CLUSTER_PREFIX}-w${WORKERS}"

# Package src/ivf as a zip that Spark ships to driver and executors.
mkdir -p "${ROOT}/dist"
rm -f "${ROOT}/dist/ivf.zip"
( cd "${ROOT}/src" && python -m zipfile -c "${ROOT}/dist/ivf.zip" ivf )

gcloud dataproc jobs submit pyspark "${ROOT}/${JOB}" \
  --project "${GCP_PROJECT}" --region "${GCP_REGION}" --cluster "${NAME}" \
  --py-files "${ROOT}/dist/ivf.zip" \
  --files "${ROOT}/conf/config.yaml" \
  -- --data-root "${DATA_ROOT}" --config config.yaml "$@"
