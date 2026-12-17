#!/usr/bin/env bash
# Print the regional CPU, disk and IP quotas. Do this on day 1: increases can take days.
# A 4-worker cluster of 4-vCPU machines plus a 4-vCPU master needs 20 CPUS (N2_CPUS for n2 types).
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/gcp_env.sh"

gcloud compute regions describe "${GCP_REGION}" --project "${GCP_PROJECT}" \
  --flatten="quotas[]" \
  --filter="quotas.metric:(CPUS N2_CPUS E2_CPUS DISKS_TOTAL_GB IN_USE_ADDRESSES)" \
  --format="table(quotas.metric,quotas.limit,quotas.usage)"

echo
echo "Global CPU quota (free-trial projects are capped here):"
gcloud compute project-info describe --project "${GCP_PROJECT}" \
  --flatten="quotas[]" --filter="quotas.metric:CPUS_ALL_REGIONS" \
  --format="table(quotas.metric,quotas.limit,quotas.usage)"
