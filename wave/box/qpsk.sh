#!/bin/bash
# The wave version of 2-bit weights: the mixing matrices as pure turns limited to 4 directions (2 bits), then 8 (3 bits).
# Same model, text and steps as wave96_t256 (full weights) and wave96_phase (free angles). About 55 minutes each.
cd /srv/wave
THREADS=4 wave/box/run.sh wave96_phase2bit INNER=96 SELECT=1 RICH=1 T=256 PHASE=1 PHASEBITS=2
THREADS=4 wave/box/run.sh wave96_phase3bit INNER=96 SELECT=1 RICH=1 T=256 PHASE=1 PHASEBITS=3
echo ALLDONE > out/qpsk.done
