#!/bin/bash
# learn3.sh <model> <last-words table> : the reported learn-by-reading score on the 40 articles not used for choosing settings
cd /srv/wave; E=wave/engine/waveengine_asm; M=models/$1; G=mem/$2
run() { name=$1; mk=$2; shift 2; r=$(env "$@" MARKS=mem/learn.$mk $E $M.bin eval mem/learn.bin 0 | grep -o "^[0-9]* words.*"); echo "$name | $r"; }
run "model alone" first.test X=1
run "model + 104M-word memory, no notes" first.test GRAM=$G GLAM=0.3,0.4,0.5 GC=8
run "+ notes from reading the first half once" first.test GRAM=$G GLAM=0.3,0.4,0.5 GC=8 LEARN=1 NLAM=0.1,0.2,0.4 NC=2
run "+ notes kept up while reading the second half too" online.test GRAM=$G GLAM=0.3,0.4,0.5 GC=8 LEARN=1 NLAM=0.1,0.2,0.4 NC=2
run "notes only, no 104M-word memory" first.test LEARN=1 NLAM=0.1,0.2,0.4 NC=2
echo "--- speed on the usual continuous text, one run at a time"
echo -n "model alone: "; $E $M.bin eval models/val100k.bin 0
echo -n "with 104M-word memory: "; GRAM=$G GLAM=0.3,0.4,0.5 GC=8 $E $M.bin eval models/val100k.bin 0
echo -n "with 104M-word memory, again: "; GRAM=$G GLAM=0.3,0.4,0.5 GC=8 $E $M.bin eval models/val100k.bin 0
