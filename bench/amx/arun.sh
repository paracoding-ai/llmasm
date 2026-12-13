#!/bin/bash
cd /root/asm; O=/root/results/s6.txt; : > $O
gcc -O3 -march=native -mamx-tile -mamx-int8 -c amxq4k.c -o amxq4k.o >> $O 2>&1 && gcc -O2 -march=native amxbench.c amxq4k.o q4k.o -o amxbench -lpthread -lm >> $O 2>&1 || { echo BUILD-FAIL >> $O; exit 1; }
for B in 16 32 64; do ./amxbench 16 $B >> $O 2>&1; done
echo DONE >> $O
