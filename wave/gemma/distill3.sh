#!/bin/bash
# "One layer played many times" test on the box. Waits for the long one-layer run to end.
# Usage: distill3.sh <log name> [NAME=value ...]
cd /srv/wave/wave/gemma; LOG=/srv/wave/out/distill3_$1.log; shift
until grep -q ALLDONE /srv/wave/out/distill2_long.log 2>/dev/null; do sleep 20; done
V=/srv/wave/dl/validation-00000-of-00001.parquet; T=/srv/wave/dl/train-00000-of-00002.parquet
env PYTHONUNBUFFERED=1 "$@" /opt/wave-venv/bin/python distill3.py /srv/wave/gemma/g270 $V $T 2>&1 | grep --line-buffered -v "Warning\|Loading weights\|deprecated" >> $LOG
echo ALLDONE >> $LOG
