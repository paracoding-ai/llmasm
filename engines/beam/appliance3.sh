#!/bin/bash
# Beam engine v3 test (per-node split over all 4 NUMA nodes) on one c3-standard-176 Spot VM (no public IP; GCS via Private Google Access; no apt needed).
# Prebuilt binaries arrive in metadata. Weights GCS -> tmpfs (2 MB pages, interleaved over both sockets).
# Measures: memory bandwidth (unpinned vs node-local), then tokens/s for V0 baseline, +per-node, +int8, +asm, at 88 and 176 threads.
export HOME=/root
B=gs://YOUR_BUCKET
RUN=$B/runs/v3-$(date -u +%Y%m%dT%H%M%S)
W=/root/w; mkdir -p $W; cd $W
LOG=$W/run.log
exec > >(tee -a $LOG) 2>&1
md() { curl -sf -H 'Metadata-Flavor: Google' "http://metadata.google.internal/computeMetadata/v1/instance/attributes/$1"; }
push() { gcloud storage cp -q $LOG $RUN/run.log >/dev/null 2>&1; }
step() { echo; echo "=== $(date -u +%T) $*"; push; }
( while sleep 20; do push; done ) &

step "machine"
lscpu | grep -E 'Model name|Socket|Core|Thread|NUMA node|L3' | cut -c1-160
free -g | head -2

step "binaries"
gcloud storage cp -q $B/bin3/engine_beam $B/bin3/bw $B/bin/prompts.txt . && chmod +x engine_beam bw && ls -la engine_beam bw; md5sum engine_beam; wc -w prompts.txt
echo always > /sys/kernel/mm/transparent_hugepage/enabled; cat /sys/kernel/mm/transparent_hugepage/enabled

step "memory bandwidth"
./bw 32 88 1; ./bw 32 176 1

step "weights -> RAM"
mkdir -p /mnt/w && mount -t tmpfs -o size=300g,huge=always,mpol=interleave tmpfs /mnt/w
T0=$(date +%s)
gcloud storage cp -q "$B/beam-nvfp4/*.safetensors" /mnt/w/ 2>&1 | tail -3
T1=$(date +%s); du -sh /mnt/w; ls /mnt/w | wc -l; echo "weights in RAM: $((T1-T0)) s"; free -g | head -2

P="785 6722 315 9625 374"
run() { local name=$1 nt=$2; shift 2; echo "--- $name NT=$nt"; env "$@" timeout 600 ./engine_beam /mnt/w $nt 33 $P > out.txt 2>&1; grep -E 'relocated|TOP|gen |nodes|rror|Killed' out.txt; grep '^T ' out.txt | tr '\n' ' ' | cut -c1-200; echo; push; }
step "V1 + per-node layout (4 nodes)"
run V1 88 BEAM_NUMA=1
run V1 176 BEAM_NUMA=1
step "V2 + per-node + 8-bit attention"
run V2 88 BEAM_NUMA=1 BEAM_Q8=1
run V2 176 BEAM_NUMA=1 BEAM_Q8=1
step "V3 + per-node + 8-bit + hand-written assembly"
run V3 88 BEAM_NUMA=1 BEAM_Q8=1 BEAM_ASM=1
run V3 176 BEAM_NUMA=1 BEAM_Q8=1 BEAM_ASM=1
step "chat answer, 64 tokens: V3"
env BEAM_NUMA=1 BEAM_Q8=1 BEAM_ASM=1 timeout 900 ./engine_beam /mnt/w 88 64 $(cat prompts.txt) > chat_V3.txt 2>&1; tail -2 chat_V3.txt | grep gen; gcloud storage cp -q chat_V3.txt $RUN/chat_V3.txt
step "done"
push; echo DONE | gcloud storage cp -q - $RUN/DONE
sleep 15; poweroff
