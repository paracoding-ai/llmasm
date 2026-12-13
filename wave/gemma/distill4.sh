#!/bin/bash
# "One layer played many times" test on the box. 
# Usage: distill4.sh <log name> [NAME=value ...]
cd /srv/wave/wave/gemma; LOG=/srv/wave/out/distill4_$1.log; shift

V=/srv/wave/dl/validation-00000-of-00001.parquet; T=/srv/wave/dl/train-00000-of-00002.parquet
env PYTHONUNBUFFERED=1 "$@" /opt/wave-venv/bin/python distill4.py /srv/wave/gemma/g270 $V $T 2>&1 | grep --line-buffered -v "Warning\|Loading weights\|deprecated" >> $LOG
echo ALLDONE >> $LOG
