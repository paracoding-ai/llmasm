#!/bin/bash
cd /root/asm; O=/root/results/pmu4.txt; : > $O
EV=cycles,instructions,exe.amx_busy,cycle_activity.stalls_total,cycle_activity.stalls_l1d_miss,cycle_activity.stalls_l2_miss,resource_stalls.sb,l1d_pend_miss.fb_full,l2_rqsts.miss
echo "=== real kernel ABL=1 T=8 B=512" >> $O; perf stat -e $EV -x, ./amxbench5 8 512 4 3 1 >> $O 2>&1
echo "=== real kernel ABL=2 T=8 B=512 (no stores, no rescale)" >> $O; perf stat -e $EV -x, ./amxbench5 8 512 4 3 2 >> $O 2>&1
echo DONE >> $O
