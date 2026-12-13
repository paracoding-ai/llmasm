#!/bin/bash
# gram2.sh <model> <wave table> <word-history table> : finer settings for the last-words tables (chosen on the first half, reported on the second)
cd /srv/wave; E=wave/engine/waveengine_asm; M=models/$1.bin; W=mem/$2; G=mem/$3; V=models/val100k.bin
run() { name=$1; shift; a=$(env "$@" FROM=0 TO=50000 $E $M eval $V 0 | grep -o "[0-9.]* choices"); b=$(env "$@" FROM=50000 $E $M eval $V 0 | grep -o "[0-9.]* choices per word"); echo "$name | first half $a | second half $b"; }
for gl in "0.2,0.4,0.5" "0.3,0.5,0.6" "0.3,0.4,0.5" "0.2,0.3,0.4" "0.4,0.5,0.5"; do
  for gc in 8 16 32; do run "last-words $gl, c=$gc" GRAM=$G GLAM=$gl GC=$gc & done; wait; done
run "both: wave 0.2 + last-words 0.3,0.5,0.6 c=16" MEM=$W MEMLAM=0.2 GRAM=$G GLAM=0.3,0.5,0.6 GC=16
