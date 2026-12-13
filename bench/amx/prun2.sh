#!/bin/bash
O=/root/results/pmu2.txt; : > $O; cd /root/asm
EV=cycles,instructions,exe.amx_busy,cycle_activity.stalls_total,cycle_activity.stalls_l1d_miss,cycle_activity.stalls_l2_miss,cycle_activity.stalls_l3_miss,resource_stalls.scoreboard,resource_stalls.sb,l1d_pend_miss.fb_full
for K in 4 5; do for B in 64 256; do echo "=== k$K B=$B" >> $O; perf stat -a -e $EV -x, ./amxbench4 16 $B $K 4 >> $O 2>&1; perf stat -a -M TopdownL1 ./amxbench4 16 $B $K 2 2>&1 | grep -E "tma_|%" | head -8 >> $O; done; done
echo DONE >> $O
