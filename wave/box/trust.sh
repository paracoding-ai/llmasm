#!/bin/bash
# trust.sh <model> <table> : score continuous text with the look-up memory at several settings of how much to trust it
cd /srv/wave; E=wave/engine/waveengine_asm; M=models/$1.bin; T=mem/$2
echo -n "fixed share 0.4 (as before): "; MEM=$T MEMLAM=0.4 $E $M eval models/val100k.bin 0
for c in 1 4 16; do for lam in 0.5 0.7 0.9; do echo -n "trust n/(n+$c), top share $lam: "; MEM=$T MEMLAM=$lam MEMC=$c $E $M eval models/val100k.bin 0; done; done
