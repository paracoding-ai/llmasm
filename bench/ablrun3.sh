#!/bin/bash
cd /root/asm; O=/root/results/abl3.txt; : > $O
gcc -O3 -march=native -mamx-tile -mamx-int8 -c amxi8.c -o amxi8.o >> $O 2>&1 && gcc -O2 -march=native amxbench2.c amxi8.o amxq4k.o q4kdec.o -o amxbench5 -lpthread -lm >> $O 2>&1 || { echo BUILD-FAIL >> $O; exit 1; }
for T in 16 8; do for A in 0 1; do echo "T=$T $(./amxbench5 $T 512 4 3 $A | grep ONE)" >> $O; done; done
echo "T=16 $(./amxbench5 16 128 4 3 0 | grep ONE)" >> $O
echo DONE >> $O
