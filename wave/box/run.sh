#!/bin/bash
# run.sh <name> VAR=value ... : train one model on the 25-million-word set; log to out/<name>.log, model to models/<name>.pt
set -uo pipefail
cd /srv/wave; name=$1; shift
env VOCAB=16000 IN=slot OUT=code STEPS=10000 THREADS=${THREADS:-2} "$@" SAVE=models/$name.pt /opt/wave-venv/bin/python3 wave/code/train.py data25 > out/$name.log 2>&1
