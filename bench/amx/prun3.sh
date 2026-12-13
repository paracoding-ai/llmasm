#!/bin/bash
O=/root/results/pmu3.txt; : > $O; cd /root/asm
gcc -O3 -march=native -mamx-tile -mamx-int8 -c amxi8.c -o amxi8.o >> $O 2>&1 && gcc -O2 -march=native amxbench2.c amxi8.o amxq4k.o q4kdec.o -o amxbench4 -lpthread -lm >> $O 2>&1 || { echo BUILD-FAIL >> $O; exit 1; }
./amxbench4 16 2>&1 | grep -E "check|ONE|k4|k5" >> $O
EV=cycles,exe.amx_busy,resource_stalls.sb,cycle_activity.stalls_l1d_miss,l1d_pend_miss.fb_full
for K in 4 5; do echo "=== k$K B=256" >> $O; perf stat -a -e $EV -x, ./amxbench4 16 256 $K 4 >> $O 2>&1; done
echo DONE >> $O
