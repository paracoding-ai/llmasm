#!/bin/bash
O=/root/results/pmu.txt; : > $O
export DEBIAN_FRONTEND=noninteractive; apt-get install -y -qq linux-tools-common linux-tools-$(uname -r) >/dev/null 2>&1 || apt-get install -y -qq linux-tools-generic >/dev/null 2>&1
echo "perf: $(perf --version 2>&1)" >> $O
perf list 2>/dev/null | grep -iE "amx|exe\.|cycle_activity\.stalls|resource_stalls|l1d_pend|topdown" | head -40 >> $O
cd /root/asm && gcc -O2 -march=native amxbench2.c amxi8.o amxq4k.o q4kdec.o -o amxbench4 -lpthread -lm >> $O 2>&1
EV=cycles,instructions,exe.amx_busy,amx_ops_retired.int8,cycle_activity.stalls_total,cycle_activity.stalls_l1d_miss,cycle_activity.stalls_l2_miss,cycle_activity.stalls_l3_miss,resource_stalls.scoreboard,resource_stalls.sb
for K in 4 5; do for B in 64 256; do echo "=== k$K B=$B" >> $O; perf stat -a -e $EV -x, ./amxbench4 16 $B $K 4 >> $O 2>&1; done; done
echo DONE >> $O
