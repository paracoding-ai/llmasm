#!/bin/bash
cd /root/asm; O=/root/results/abl2.txt; : > $O
for T in 16 8; do for A in 0 1; do echo "T=$T $(./amxbench5 $T 512 4 3 $A | grep ONE)" >> $O; done; done
echo DONE >> $O
