#!/usr/bin/env bash
# Shared settings for the GCP scripts. Copy to gcp_env.local.sh and edit; that file is sourced if present.
# Run these scripts from Git Bash, WSL or Cloud Shell with the gcloud CLI installed and authenticated.

export GCP_PROJECT="${GCP_PROJECT:-CHANGE_ME}"
export GCP_REGION="${GCP_REGION:-europe-west4}"
export GCS_BUCKET="${GCS_BUCKET:-CHANGE_ME}"            # bucket name without gs://
export DATA_ROOT="${DATA_ROOT:-gs://${GCS_BUCKET}/ivf}"
export CLUSTER_PREFIX="${CLUSTER_PREFIX:-ivf}"
export IMAGE_VERSION="${IMAGE_VERSION:-2.2-debian12}"   # Spark 3.5 line; confirm before first use
export MASTER_TYPE="${MASTER_TYPE:-n2-standard-4}"
export WORKER_TYPE="${WORKER_TYPE:-n2-standard-4}"
export MAX_IDLE="${MAX_IDLE:-30m}"                      # cluster deletes itself after this idle time

_here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ -f "${_here}/gcp_env.local.sh" ]; then source "${_here}/gcp_env.local.sh"; fi

if [ "${GCP_PROJECT}" = "CHANGE_ME" ] || [ "${GCS_BUCKET}" = "CHANGE_ME" ]; then
  echo "Set GCP_PROJECT and GCS_BUCKET (env vars or scripts/gcp_env.local.sh)" >&2
  return 1 2>/dev/null || exit 1
fi
