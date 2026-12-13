#!/bin/bash
cd /root/asm; O=/root/results/abl.txt; : > $O
gcc -O3 -march=native -mamx-tile -mamx-int8 -c amxi8.c -o amxi8.o >> $O 2>&1 && gcc -O2 -march=native amxbench2.c amxi8.o amxq4k.o q4kdec.o -o amxbench5 -lpthread -lm >> $O 2>&1 || { echo BUILD-FAIL >> $O; exit 1; }
for A in 0 1 2 3; do ./amxbench5 16 512 4 3 $A | grep ONE >> $O; done
for A in 0 3; do ./amxbench5 16 128 4 3 $A | grep ONE >> $O; done
echo DONE >> $O
