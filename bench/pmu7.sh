#!/bin/bash
cd /root/asm; O=/root/results/pmu7.txt; : > $O
EV=cycles,instructions,exe.amx_busy,cycle_activity.stalls_total,cycle_activity.stalls_l1d_miss,cycle_activity.stalls_l2_miss,l1d_pend_miss.l2_stalls,l1d_pend_miss.fb_full,resource_stalls.sb,resource_stalls.scoreboard
# 8 passes so packing (~0.5 s) is small; counters on CPUs 0-7 only
echo "=== k7 B=512 T=8" >> $O; perf stat -C 0-7 -e $EV -x, ./amxbench7 8 512 7 8 0 >> $O 2>&1
echo "=== microbench-like reference: k7 with B tiles + A tiles fixed (ABL handled in k6 only) skipped" >> $O
perf record -q -C 0-7 -o /tmp/p7.data -F 4000 -- ./amxbench7 8 512 7 4 0 > /dev/null 2>&1
perf annotate -i /tmp/p7.data --stdio -s amx_i8_gemm7_tm 2>/dev/null | grep -E "^ +[0-9]+\.[0-9]+ +:" | sort -rn | head -30 >> $O
perf report -i /tmp/p7.data --no-children --sort symbol --stdio 2>/dev/null | grep -E "%" | head -8 >> $O
echo DONE >> $O
