#!/bin/bash
# n-gram neurons test on the box: frozen wave96_t256, memory = the first 25M words of mem/more0.txt (not the training text).
cd /srv/wave
env VOCAB=16000 IN=slot OUT=code INNER=96 SELECT=1 RICH=1 T=256 THREADS=4 PYTHONUNBUFFERED=1 "$@" /opt/wave-venv/bin/python3 wave/code/ngneuron.py data25 models/wave96_t256.pt mem/more0.txt > out/ngneuron.log 2>&1
