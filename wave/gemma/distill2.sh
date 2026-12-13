#!/bin/bash
# One-layer tests on the box, every variant trained on the same recorded text.
# Usage: distill2.sh <log name> [NAME=value ...]     e.g. distill2.sh quick NTRAIN=300 STEPS=600
cd /srv/wave/wave/gemma; LOG=/srv/wave/out/distill2_$1.log; shift
V=/srv/wave/dl/validation-00000-of-00001.parquet; T=/srv/wave/dl/train-00000-of-00002.parquet
env PYTHONUNBUFFERED=1 "$@" /opt/wave-venv/bin/python distill2.py /srv/wave/gemma/g270 $V $T 2>&1 | grep --line-buffered -v "Warning\|Loading weights\|deprecated" >> $LOG
echo ALLDONE >> $LOG
