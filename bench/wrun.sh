#!/bin/bash
cd /root/asm; O=/root/results/s4.txt; : > $O
[ -f w6.bin ] || python3 extract2.py /root/models/DeepSeek-R1-Distill-Llama-8B-Q4_K_M.gguf >> $O 2>&1
nasm -f elf64 q4k.asm -o q4k.o && nasm -f elf64 q6k.asm -o q6k.o && gcc -O2 -march=native wbench.c q4k.o q6k.o -o wbench -lpthread -lm >> $O 2>&1 || { echo BUILD-FAIL >> $O; exit 1; }
./wbench 16 >> $O 2>&1
echo DONE >> $O
