#!/usr/bin/env bash
set -euo pipefail

: "${HWOPT_GCP_PROJECT:?Set HWOPT_GCP_PROJECT}"
: "${HWOPT_GCP_ZONE:=us-central1-a}"
: "${HWOPT_GPU_VM:=hwopt-t4-validation}"

gcloud compute instances delete "$HWOPT_GPU_VM" \
  --project="$HWOPT_GCP_PROJECT" \
  --zone="$HWOPT_GCP_ZONE" \
  --delete-disks=all \
  --quiet || true

echo "Remaining matching instances:"
gcloud compute instances list \
  --project="$HWOPT_GCP_PROJECT" \
  --filter="name=$HWOPT_GPU_VM" \
  --format='table(name,status,zone)'
