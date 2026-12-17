#!/usr/bin/env bash
# Lists every billable resource the capture run could have left in the project
# and exits 1 if any remain. Run after terraform destroy; its output is the
# record that the project was left clean. Only simcapture resources are checked,
# since the project also runs other services.
set -uo pipefail
PROJECT=${1:?project}
found=0

check() {
  local what=$1; shift
  local out
  out=$("$@" 2>/dev/null)
  if [ -n "$out" ]; then
    echo "LEFT: $what"
    echo "$out" | sed 's/^/  /'
    found=1
  else
    echo "none: $what"
  fi
}

check "simcapture instances"  gcloud compute instances list --project "$PROJECT" --filter="name~^simcapture OR labels.simcapture=true" --format="value(name,zone)"
check "simcapture disks"      gcloud compute disks list --project "$PROJECT" --filter="name~^simcapture OR labels.simcapture=true" --format="value(name,zone)"
check "simcapture snapshots"  gcloud compute snapshots list --project "$PROJECT" --filter="labels.simcapture=true" --format="value(name)"
check "simcapture addresses"  gcloud compute addresses list --project "$PROJECT" --filter="name~^simcapture" --format="value(name,region)"
check "simcapture buckets"    gcloud storage buckets list --project "$PROJECT" --filter="name~simcapture" --format="value(name)"

if [ "$found" = 1 ]; then
  echo "resources remain"
  exit 1
fi
echo "project clean"
