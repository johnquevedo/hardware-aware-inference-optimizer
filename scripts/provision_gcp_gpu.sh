#!/usr/bin/env bash
set -euo pipefail

: "${HWOPT_GCP_PROJECT:?Set HWOPT_GCP_PROJECT after following GPU_VALIDATION_PLAN.md}"
: "${HWOPT_GCP_ZONE:=us-central1-a}"
: "${HWOPT_GPU_VM:=hwopt-t4-validation}"

account="$(gcloud auth list --filter=status:ACTIVE --format='value(account)' | head -1)"
[[ -n "$account" ]] || { echo "No active gcloud account; refusing to provision." >&2; exit 2; }

billing_enabled="$(
  gcloud billing projects describe "$HWOPT_GCP_PROJECT" \
    --format='value(billingEnabled)'
)"
[[ "$billing_enabled" == "True" ]] || {
  echo "Billing is not verified as enabled; refusing to provision." >&2
  exit 2
}

configured_project="$(gcloud config get-value project)"
[[ "$configured_project" == "$HWOPT_GCP_PROJECT" ]] || {
  echo "Configured project does not match HWOPT_GCP_PROJECT; refusing to provision." >&2
  exit 2
}

quota_row="$(
  gcloud compute project-info describe \
    --project="$HWOPT_GCP_PROJECT" \
    --format='csv[no-heading](quotas.metric,quotas.limit,quotas.usage)' |
    grep '^GPUS_ALL_REGIONS,'
)"
IFS=, read -r quota_metric quota_limit quota_usage <<<"$quota_row"
python3 - "$quota_limit" "$quota_usage" <<'PY'
import sys

limit = float(sys.argv[1])
usage = float(sys.argv[2])
if limit - usage < 1:
    raise SystemExit(
        f"GPUS_ALL_REGIONS has no available GPU capacity "
        f"(limit={limit}, usage={usage}); refusing to provision."
    )
PY

# Official 2026-07-25 on-demand prices: T4 $0.35/h + n1-standard-4
# $0.189999/h. Four-hour compute maximum is $2.16. Reserve $1.00 for the
# auto-deleted boot disk and transfer: conservative worst case $3.16 < $5.
python3 - <<'PY'
hourly = 0.35 + 0.189999
worst_case = hourly * 4 + 1.00
assert worst_case < 5.0, worst_case
print(f"verified conservative worst case: ${worst_case:.2f}")
PY

gcloud compute instances create "$HWOPT_GPU_VM" \
  --project="$HWOPT_GCP_PROJECT" \
  --zone="$HWOPT_GCP_ZONE" \
  --machine-type=n1-standard-4 \
  --accelerator=count=1,type=nvidia-tesla-t4 \
  --maintenance-policy=TERMINATE \
  --no-restart-on-failure \
  --boot-disk-size=100GB \
  --boot-disk-type=pd-balanced \
  --boot-disk-auto-delete \
  --image-family=common-cu128-ubuntu-2204-nvidia-570 \
  --image-project=deeplearning-platform-release \
  --max-run-duration=4h \
  --instance-termination-action=DELETE \
  --metadata=startup-script='nohup bash -c "sleep 13500; shutdown -h now" >/var/log/hwopt-shutdown.log 2>&1 &' \
  --labels=purpose=hwopt-validation,cost-cap-usd=5 \
  --format=json

gcloud compute instances describe "$HWOPT_GPU_VM" \
  --project="$HWOPT_GCP_PROJECT" \
  --zone="$HWOPT_GCP_ZONE" \
  --format='yaml(name,status,creationTimestamp,terminationTimestamp,machineType,guestAccelerators,disks.autoDelete)'
