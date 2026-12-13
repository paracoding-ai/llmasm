#!/bin/bash
cd /root/asm && gcc -O2 bw.c rd.o -o bw -lpthread || exit 1
O=/root/results/s3/bw2.txt; : > $O
for T in 1 8 16; do ./bw 4096 $T 0 0 1 >> $O; done          # DRAM: 1 thread, 8 physical cores, 16 hw threads
./bw 4096 16 1 2048 1 >> $O
for M in 1024 256 128 64 ; do ./bw $M 8 0 0 1 >> $O; ./bw $M 16 0 0 1 >> $O; done   # L3 region
./bw 12 8 0 0 1 >> $O; ./bw 12 16 0 0 1 >> $O              # 1.5 MB / core, 0.75 MB / thread: L2
./bw 1 8 0 0 1 >> $O                                        # 128 KB per core... L2 (L1 is 48K)
echo BW2-DONE >> $O
