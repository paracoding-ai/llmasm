#!/bin/bash
# gram.sh <model> <wave table> <word-history table> : try the two kinds of address alone and together.
# Settings are chosen on the first half of the test text; the second half is the reported score.
cd /srv/wave; E=wave/engine/waveengine_asm; M=models/$1.bin; W=mem/$2; G=mem/$3; V=models/val100k.bin
run() { name=$1; shift; a=$(env "$@" FROM=0 TO=50000 $E $M eval $V 0 | grep -o "[0-9.]* choices"); b=$(env "$@" FROM=50000 $E $M eval $V 0 | grep -o "[0-9.]* choices per word, [0-9]* words per second"); echo "$name | first half $a | second half $b"; }
run "model alone" X=1
run "wave fingerprints only, share 0.4" MEM=$W MEMLAM=0.4
for gl in "0.3,0.5,0.6" "0.4,0.6,0.7" "0.5,0.7,0.8" "0.3,0.6,0.9"; do for gc in 1 4; do
  run "last-words only, shares $gl, c=$gc" GRAM=$G GLAM=$gl GC=$gc &
  run "both, wave 0.3, last-words $gl, c=$gc" MEM=$W MEMLAM=0.3 GRAM=$G GLAM=$gl GC=$gc &
  wait; done; done
