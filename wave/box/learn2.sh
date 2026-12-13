#!/bin/bash
# learn2.sh <model> <last-words table> : finer settings on the first 20 articles, then the reported score on the other 40
cd /srv/wave; E=wave/engine/waveengine_asm; M=models/$1; G=mem/$2
run() { name=$1; mk=$2; shift 2; r=$(env "$@" MARKS=mem/learn.$mk $E $M.bin eval mem/learn.bin 0 | grep -o "^[0-9]* words.*choices per word"); echo "$name | $r"; }
echo "--- finer settings, first 20 articles"
for nl in "0.1,0.3,0.5" "0.1,0.2,0.4" "0.05,0.2,0.4" "0.1,0.3,0.4"; do for nc in 2 4 8; do run "notes $nl c=$nc" first.tune GRAM=$G GLAM=0.3,0.4,0.5 GC=8 LEARN=1 NLAM=$nl NC=$nc & done; wait; done
