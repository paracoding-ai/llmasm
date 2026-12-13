#!/bin/bash
# [ERGO-MIRROR-V1] HF amazon-fmr/ergo -> gs://YOUR_BUCKET/ergo/mxfp4 (streamed, nothing on local disk)
B=gs://YOUR_BUCKET/ergo/mxfp4
H=https://huggingface.co/amazon-fmr/ergo/resolve/main
one(){ f=$1; want=$2
  have=$(gcloud storage ls -l $B/$f 2>/dev/null | awk 'NR==1{print $1}')
  [ "$have" = "$want" ] && { echo "skip $f"; return; }
  for try in 1 2 3; do
    curl -sL --retry 5 --retry-delay 3 $H/$f | gcloud storage cp - $B/$f >/dev/null 2>&1
    have=$(gcloud storage ls -l $B/$f 2>/dev/null | awk 'NR==1{print $1}')
    [ "$have" = "$want" ] && { echo "ok $f $(date +%T)"; return; }
    echo "retry $f got=$have want=$want"
  done; echo "FAIL $f"; }
export -f one; export B H
( while sleep 60; do touch /run/fleet/last-activity; done ) & KA=$!
curl -sL https://huggingface.co/api/models/amazon-fmr/ergo/tree/main | python3 -c "
import json,sys
for f in json.load(sys.stdin):
  if f['type']=='file': print(f['path'],f['size'])" | sort -k2 -n -r | xargs -P ${P:-8} -n 2 bash -c 'one "$0" "$1"'
kill $KA; echo MIRROR-DONE $(date)
