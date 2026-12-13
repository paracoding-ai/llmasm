#!/bin/bash
# Glimmer test VM agent [GLIM-AGENT-V1]: load weights into RAM once, then run job scripts dropped into gs://.../ctl/
# (job-NNN.sh, run in order, each once; output to ctl/out-NNN.txt). The VM stays up between jobs; ctl/stop powers it off.
export HOME=/root
B=gs://YOUR_BUCKET
C=$B/ctl
W=/root/w; mkdir -p $W/done; cd $W
exec > >(tee -a $W/agent.log) 2>&1
say() { echo "$(date -u +%T) $*"; gcloud storage cp -q $W/agent.log $C/agent.log >/dev/null 2>&1; }
say "agent up: $(nproc) cpus, $(free -g | awk '/Mem/{print $2}') GB"
echo always > /sys/kernel/mm/transparent_hugepage/enabled
mkdir -p /mnt/w && mount -t tmpfs -o size=100g,huge=always,mpol=interleave tmpfs /mnt/w
T0=$(date +%s); gcloud storage cp -q "$B/glimmer-bf16/*.safetensors" /mnt/w/ >/dev/null 2>&1
say "weights in RAM: $(ls /mnt/w | wc -l) files, $(du -sh /mnt/w | cut -f1), $(( $(date +%s)-T0 )) s"
gcloud storage cp -q $B/bin5/engine_glimmer $B/bin5/tokenizer.json $W/ && chmod +x $W/engine_glimmer
echo ready | gcloud storage cp -q - $C/ready
while true; do
  for j in $(gcloud storage ls "$C/job-*.sh" 2>/dev/null | sort); do
    n=$(basename $j .sh); [ -e done/$n ] && continue; touch done/$n
    say "running $n"; gcloud storage cp -q $j $W/$n.sh
    ( cd $W && timeout 1500 bash $W/$n.sh ) > $W/$n.out 2>&1
    gcloud storage cp -q $W/$n.out $C/out-${n#job-}.txt; say "finished $n"
  done
  gcloud storage ls $C/stop >/dev/null 2>&1 && { say "stop requested"; poweroff; }
  sleep 3
done
