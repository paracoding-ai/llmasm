# [G26-BIG-V1] start K Gemma 26B servers per memory node: each one's engine threads on its own cores, its memory on its node.
# env: ENGINE, MODEL, DRAFT (files in /mnt/w), MEMPOL=i (interleave over all nodes, for one server using every node), THINK_MAX
# usage: bash start_gemma.sh K THREADS [NODES]   -> ports 18400, 18401, ... (listed in /root/w/ports.txt)
K=$1; T=$2; G=/root/g; pkill -f "gemma/server.py" ; sleep 2; : > /root/w/ports.txt; i=0
for nd in $(ls -d /sys/devices/system/node/node* | head -${3:-8}); do n=${nd##*node}; first=$(cut -d, -f1 $nd/cpulist | cut -d- -f1)
  for k in $(seq 0 $((K-1))); do p=$((18400+i)); c0=$((first+k*T)); mkdir -p /root/kv$i
    env LLMASM_BUILD=$G/build GEMMA_ENGINE=$G/build/${ENGINE:-engine_gemma26} GEMMA_MODEL=/mnt/w/${MODEL:-gemma-4-26B_q4_0-it.gguf} \
      GEMMA_DRAFT=/mnt/w/${DRAFT:-mtp-gemma-4-26B-A4B-it-Q4_0.gguf} GEMMA_THREADS=$T CPU0=$c0 PORT=$p GEMMA_GEN_LOCK=/run/g26-$i.lock \
      GEMMA_KVLIB=1 GEMMA_KVLIB_FIXED_ONLY=1 GEMMA_KVLIB_GB=2 GEMMA_KVLIB_DISK_GB=0 GEMMA_KVLIB_DIR=/root/kv$i GEMMA_RING=8192 \
      GEMMA_THINK_MAX=${THINK_MAX:-8000} GEMMA_MAXGEN=${MAXGEN:-12000} GEMMA_NAME=gemma26 \
      $G/build/membind ${MEMPOL:-$n} python3 $G/gemma/server.py > /root/w/srv$i.log 2>&1 &
    echo "$p node$n cpus $c0-$((c0+T-1))" >> /root/w/ports.txt; i=$((i+1)); done; done
cat /root/w/ports.txt
