#!/bin/bash
cd /root/asm; O=/root/results/s3/q4k.txt; : > $O
[ -f q4k.bin ] || python3 extract.py /root/models/DeepSeek-R1-Distill-Llama-8B-Q4_K_M.gguf >> $O
nasm -f elf64 q4k.asm -o q4k.o >> $O 2>&1 && gcc -O2 -march=native q4kbench.c q4k.o -o q4kbench -lpthread -lm >> $O 2>&1 || { echo BUILD-FAIL >> $O; exit 1; }
./q4kbench 16 >> $O 2>&1; ./q4kbench 8 >> $O 2>&1
echo Q4K-DONE >> $O
