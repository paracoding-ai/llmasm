#!/bin/bash
# [ERGO-AGENT-V2] Spot test box for engine_ergo (c4-highmem-192: 2 sockets / 4 SNC nodes, 1.5 TB; test project, no public address).
# Streams the MXFP4 shards from our bucket into tmpfs while the engine repacks them (each shard deleted once repacked: 1.5 TB cannot
# hold the shards and the repacked weights together), then runs gs://.../ctl/job-* in name order:
#   *.txt engine job lines (out-*.txt refreshed while running) | *.sh shell | *.env restart the engine with these settings
#   (NT=192 ERGO_KS=2 ...; shards are fetched again) | *.stop power off.   Progress: ctl/agent.log, ctl/engine.err.
B=${B:-gs://YOUR_BUCKET/ergo}; C=$B/ctl; W=${W:-/root/w}; T=${T:-/mnt/w}; M=$T/m; POWEROFF=${POWEROFF:-poweroff}
rm -rf $W/done $W/engine.out $W/engine.err; mkdir -p $W/done; cd $W
exec > >(tee -a $W/agent.log) 2>&1
up(){ gcloud storage cp -q $W/agent.log $C/agent.log >/dev/null 2>&1; [ -f $W/engine.err ] && gcloud storage cp -q $W/engine.err $C/engine.err >/dev/null 2>&1; }
say(){ echo "$(date -u +%T) $*"; up; }
say "agent up: $(nproc) cpus, $(free -g | awk '/Mem/{print $2}') GB"
lscpu | grep -E "Model name|Socket|NUMA node|Thread"
if [ -z "$TEST" ]; then echo always > /sys/kernel/mm/transparent_hugepage/enabled; echo 0 > /proc/sys/kernel/numa_balancing
  mkdir -p $T && mount -t tmpfs -o size=${TMPFS:-400g} tmpfs $T; fi
mkdir -p $M $T/dl; gcloud storage cp -q $B/bin/engine_ergo $W/ && chmod +x $W/engine_ergo; gcloud storage cp -q $B/hf/config.json $B/hf/model.safetensors.index.json $M/
SHARDS=$(python3 -c "import json;print('\n'.join(sorted(set(json.load(open('$M/model.safetensors.index.json'))['weight_map'].values()))))")
start_dl(){ [ -n "$DLPID" ] && kill $DLPID 2>/dev/null; rm -f $T/dl/*
  ( T0=$(date +%s); echo "$SHARDS" | xargs -P ${DLP:-6} -I{} sh -c "[ -e $M/{} ] && exit 0; while [ \$(ls $M/*.safetensors 2>/dev/null | wc -l) -ge ${AHEAD:-10} ]; do sleep 2; done; gcloud storage cp -q $B/mxfp4/{} $T/dl/{} >/dev/null 2>&1 && mv $T/dl/{} $M/{} && echo \$(date -u +%T) {}"
    echo "download done in $(( $(date +%s)-T0 )) s" ) > $W/dl.log 2>&1 & DLPID=$!; }
rm -f $W/in; mkfifo $W/in
start_engine(){ local nt=$(echo "$1" | grep -o "NT=[0-9]*" | cut -d= -f2); nt=${nt:-$1}; echo "=== engine: $1" >> $W/engine.err; start_dl
  env $(echo "$1" | tr " " "\n" | grep "=") ERGO_CONSUME=1 ERGO_MAXP=${MAXP:-32768} $W/engine_ergo $M $nt < $W/in >> $W/engine.out 2>> $W/engine.err & EP=$!; exec 3>$W/in
  say "engine started: $1 (pid $EP)"; }
start_engine "$(gcloud storage cat $C/nt 2>/dev/null || echo 128)"
ndone(){ local c; c=$(grep -c -E "^(D|E) " $W/engine.out 2>/dev/null); echo ${c:-0}; }
last=0
while true; do
  now=$(date +%s); if [ $((now-last)) -ge 20 ]; then last=$now; echo "$(date -u +%T) $(tail -1 $W/dl.log 2>/dev/null) | $(tail -1 $W/engine.err 2>/dev/null) | mem $(free -g | awk '/Mem/{print $3}') GB used" >> $W/agent.log; up; fi
  for j in $(gcloud storage ls "$C/job-*" 2>/dev/null | sort); do
    n=$(basename $j); n=${n%.*}; [ -e done/$n ] && continue; touch done/$n; f=$W/$(basename $j); o=$C/out-${n#job-}.txt
    gcloud storage cp -q $j $W/ >/dev/null 2>&1 && [ -s $f ] || { say "skipping $n (gone)"; continue; }
    say "running $n"
    case $f in
      *.env) kill $EP 2>/dev/null; wait $EP 2>/dev/null; exec 3>&-; start_engine "$(cat $f)" ;;
      *.stop) say "stop job"; up; $POWEROFF; exit 0 ;;
      *.sh) ( cd $W && timeout 3000 bash $f ) > $W/$n.out 2>&1; gcloud storage cp -q $W/$n.out $o ;;
      *.txt) want=$(( $(ndone) + $(grep -c -E "^[GLB]" $f) )); s0=$(wc -l < $W/engine.out); cat $f >&3
             while [ $(ndone) -lt $want ] && kill -0 $EP 2>/dev/null; do sleep 5; up; tail -n +$((s0+1)) $W/engine.out > $W/$n.out; gcloud storage cp -q $W/$n.out $o >/dev/null 2>&1; done
             kill -0 $EP 2>/dev/null || say "ENGINE DIED: $(tail -2 $W/engine.err | tr '\n' ' ')"
             tail -n +$((s0+1)) $W/engine.out > $W/$n.out; gcloud storage cp -q $W/$n.out $o ;;
    esac
    say "finished $n"
  done
  gcloud storage ls $C/stop >/dev/null 2>&1 && { say "stop requested"; $POWEROFF; exit 0; }
  sleep 3
done
