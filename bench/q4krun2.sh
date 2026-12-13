#!/bin/bash
cd /root/asm; O=/root/results/s3/q4k2.txt; : > $O
nasm -f elf64 q4k.asm -o q4k.o >> $O 2>&1 && gcc -O2 -march=native q4kbench.c q4k.o -o q4kbench -lpthread -lm >> $O 2>&1 || { echo BUILD-FAIL >> $O; exit 1; }
for D in 0 1024 2048 4096 8192; do ./q4kbench 16 $D | grep -E "PASS|FAIL|pf_dist" >> $O; done
for D in 2048 8192; do ./q4kbench 8 $D | grep pf_dist >> $O; done
echo DONE >> $O
