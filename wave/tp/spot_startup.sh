#!/bin/bash
# [TP-V1] start-up script of the 8 throwaway Spot machines (test project, no public address): part r of Gemma 4 31B on
# machine 10.150.0.(201+r); part 0 is the hub. Writes 64 tokens from a real 70-token prompt, with 4 then 2 threads.
say() { sed 's/^/TP /' > /dev/ttyS0; }
R=$(( $(hostname -I | tr ' ' '\n' | grep '^10.150.0.2' | head -1 | cut -d. -f4) - 201 ))
mkdir -p /mnt/d; mount -o ro /dev/disk/by-id/google-tp-data /mnt/d; cd /mnt/d; P=$(cat prompt.txt)
echo "part $R starting; $(free -g | grep Mem)" | say
for NT in 4 2; do
  GEMMA_RING=2048 GEMMA_TP_RANK=$R GEMMA_TP_HUB=10.150.0.201:5600 /mnt/d/engine_tp8 /mnt/d/part${R}of8.gguf $NT 64 0 $P 2>&1 | grep -v "^assistant\|^layer" | sed "s/^/threads $NT: /" | say
  sleep 5
done
echo "DONE" | say; sleep 600; poweroff
