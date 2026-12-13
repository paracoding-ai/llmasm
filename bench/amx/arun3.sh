#!/bin/bash
cd /root/asm; O=/root/results/s8.txt; : > $O
nasm -f elf64 q4kdec.asm -o q4kdec.o >> $O 2>&1 && gcc -O3 -march=native -mamx-tile -mamx-int8 -c amxq4k.c -o amxq4k.o >> $O 2>&1 && gcc -O3 -march=native -mamx-tile -mamx-int8 -c amxi8.c -o amxi8.o >> $O 2>&1 && gcc -O2 -march=native amxbench2.c amxi8.o amxq4k.o q4kdec.o -o amxbench3 -lpthread -lm >> $O 2>&1 || { echo BUILD-FAIL >> $O; exit 1; }
./amxbench3 16 >> $O 2>&1
echo DONE >> $O
