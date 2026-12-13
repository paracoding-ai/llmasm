#!/bin/bash
# [ERGO-LAUNCH-V1] one Spot c4-highmem-192 (1.5 TB) in the test project, no public address, hard stop after MAXRUN.
Z=${1:-us-east4-a}; MAXRUN=${MAXRUN:-60m}; N=ergo-spot-$(date +%H%M)
gcloud compute instances create $N --project YOUR_PROJECT --zone $Z --machine-type ${MT:-c4-highmem-192} \
  --provisioning-model SPOT --instance-termination-action DELETE --max-run-duration $MAXRUN --no-address \
  --image-family debian-12 --image-project debian-cloud --boot-disk-size 50GB --boot-disk-type ${BDT:-hyperdisk-balanced} \
  --scopes cloud-platform --metadata-from-file startup-script=/srv/wave/ergo/eng/agent_ergo.sh --format="value(name,zone,status)" 2>&1 | tail -3
