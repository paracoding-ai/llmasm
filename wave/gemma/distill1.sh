#!/bin/bash
# One-layer test on the box: a dense wave layer, then a quiet-channel one. Results in /srv/wave/out/distill1.log
cd /srv/wave/wave/gemma
V=/srv/wave/dl/validation-00000-of-00001.parquet; T=/srv/wave/dl/train-00000-of-00002.parquet
for c in "192 0" "256 64"; do set -- $c
  K=$1 TOPK=$2 /opt/wave-venv/bin/python distill1.py /srv/wave/gemma/g270 $V $T 2>&1 | grep -v "Warning\|Loading weights\|deprecated" >> /srv/wave/out/distill1.log
done
echo ALLDONE >> /srv/wave/out/distill1.log
