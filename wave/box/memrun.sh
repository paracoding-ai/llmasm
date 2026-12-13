#!/bin/bash
# memrun.sh <model name> [VAR=value ...] : the whole look-up-memory experiment for one trained model, on this machine.
# Prepares the extra text once, fills the memory from the 25 million training words and the 79 million extra words using
# the cores side by side, builds 25-, 50- and 100-million-word tables, and scores continuous text with each.
# Results go to out/<name>.mem.log. Large intermediate files are removed as soon as they are no longer needed, because
# the disk has little room.
set -uo pipefail
cd /srv/wave; name=$1; shift; for v in "$@"; do export "$v"; done
PY=/opt/wave-venv/bin/python3; E=wave/engine/waveengine_asm; M=models/$name; L=out/$name.mem.log; mkdir -p mem
{
while pgrep -u wave -f "evalfile.py" >/dev/null; do sleep 5; done          # an earlier run may still be writing its files
[ -s mem/more0.txt ] || [ -s mem/more0.bin ] || $PY -I wave/code/prep_more.py dl/train-00000-of-00002.parquet dl/train-00001-of-00002.parquet 25 mem/more
cd wave; $PY engine/export.py ../$M.pt ../$M.bin ../data25/codes.json | cut -c1-200; $PY engine/check.py ../$M.pt ../$M.bin ../data25 2>&1 | tail -n 1
[ -s ../models/val100k.bin ] || $PY engine/evalfile.py ../$M.pt ../$M.bin ../data25 100000 ../models/val100k.bin | tail -n 1
[ -s ../mem/train.bin ] || [ -s ../mem/$name.d0 ] || $PY engine/evalfile.py ../$M.pt ../$M.bin ../data25 -1 ../mem/train.bin | tail -n 1
for i in 0 1; do [ -s ../mem/more$i.bin ] || $PY engine/evalfile.py ../$M.pt ../$M.bin ../data25 0 ../mem/more$i.bin ../mem/more$i.txt | tail -n 1 & done; wait
cd ..; rm -f mem/more0.txt mem/more1.txt
( $E $M.bin memdump mem/train.bin mem/$name.d0 24 2>&1 | tail -n 1; rm -f mem/train.bin ) &
( $E $M.bin memdump mem/more0.bin mem/$name.d1 24 2>&1 | tail -n 1; rm -f mem/more0.bin ) &
( $E $M.bin memdump mem/more1.bin mem/$name.d2 24 2>&1 | tail -n 1; rm -f mem/more1.bin ) &
wait
$PY wave/engine/memtable.py mem/$name.d0 mem/$name.t25 24
cat mem/$name.d0 mem/$name.d1 > mem/$name.c; $PY wave/engine/memtable.py mem/$name.c mem/$name.t50 24
cat mem/$name.d2 >> mem/$name.c; rm -f mem/$name.d1 mem/$name.d2; $PY wave/engine/memtable.py mem/$name.c mem/$name.t100 24; rm -f mem/$name.c
for n in 25 50 100; do for lam in 0.3 0.4 0.5; do ( r=$(MEM=mem/$name.t$n MEMLAM=$lam $E $M.bin eval models/val100k.bin 0); echo "$n million words stored, table share $lam: $r" ) & done; wait; done
echo "timing, one run at a time:"; for n in 25 100; do echo -n "$n million words: "; MEM=mem/$name.t$n MEMLAM=0.4 $E $M.bin eval models/val100k.bin 0; done; echo -n "no memory: "; $E $M.bin eval models/val100k.bin 0
ls -la mem | cut -c24-90; echo ALL DONE
} > $L 2>&1
