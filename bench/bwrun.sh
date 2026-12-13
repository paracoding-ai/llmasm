#!/bin/bash
cd /root/asm && apt-get install -y -qq nasm >/dev/null 2>&1; nasm -f elf64 rd.asm -o rd.o && gcc -O2 bw.c rd.o -o bw -lpthread || exit 1
lscpu -e=CPU,CORE | head -20 > topo.txt
O=/root/results/s3/bw.txt; : > $O
for H in 0 1; do for T in 8 16; do ./bw 4096 $T 0 0 $H >> $O; done; done
for D in 1024 2048 4096; do ./bw 4096 16 1 $D 1 >> $O; ./bw 4096 16 2 $D 1 >> $O; done
./bw 4096 16 3 2048 1 >> $O
./bw 128 16 0 0 1 >> $O; ./bw 128 8 0 0 1 >> $O       # L3-resident
./bw 16 16 0 0 1 >> $O                                  # L2-resident (1 MB / thread)
echo BW-DONE >> $O
