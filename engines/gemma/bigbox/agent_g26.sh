#!/bin/bash
# Gemma 26B big-box test agent [G26-BIG-V1]: weights into RAM, engine + server + tokenizer unpacked, then run ctl/job-*.sh
export HOME=/root
B=gs://YOUR_BUCKET; C=$B/ctl
W=/root/w; mkdir -p $W/done; cd $W
exec > >(tee -a $W/agent.log) 2>&1
say() { echo "$(date -u +%T) $*"; gcloud storage cp -q $W/agent.log $C/agent.log >/dev/null 2>&1; }
say "agent up: $(nproc) cpus, $(free -g | awk '/Mem/{print $2}') GB"
for n in /sys/devices/system/node/node*/cpulist; do echo "$n: $(cat $n)"; done
echo always > /sys/kernel/mm/transparent_hugepage/enabled
mkdir -p /mnt/w && mount -t tmpfs -o size=20g,huge=always,mpol=interleave tmpfs /mnt/w
T0=$(date +%s); gcloud storage cp -q "$B/gemma26/*" /mnt/w/ >/dev/null 2>&1
mkdir -p /root/g /opt/llmasm/llama.cpp/build/bin && gcloud storage cp -q $B/bin6/g26bin.tgz /root/g/ && tar xzf /root/g/g26bin.tgz -C /root/g && mv /root/g/lib*.so* /opt/llmasm/llama.cpp/build/bin/
python3 -c "import jinja2; print('jinja2', jinja2.__version__)"
say "weights in RAM: $(ls /mnt/w | tr '\n' ' ') $(du -sh /mnt/w | cut -f1), $(( $(date +%s)-T0 )) s; bin: $(ls /root/g/build | tr '\n' ' ')"
echo ready | gcloud storage cp -q - $C/ready
while true; do
  for j in $(gcloud storage ls "$C/job-*.sh" 2>/dev/null | sort); do
    n=$(basename $j .sh); [ -e done/$n ] && continue; touch done/$n
    say "running $n"; gcloud storage cp -q $j $W/$n.sh
    ( cd $W && timeout 3000 bash $W/$n.sh ) > $W/$n.out 2>&1
    gcloud storage cp -q $W/$n.out $C/out-${n#job-}.txt; say "finished $n"
  done
  gcloud storage ls $C/stop >/dev/null 2>&1 && { say "stop requested"; poweroff; }
  sleep 3
done
