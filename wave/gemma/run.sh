#!/bin/bash
# run.sh <experiment> [args] : one conversion experiment on Gemma 3 270M; log in /srv/wave/out/gemma_<experiment>.log
cd /srv/wave/gemma; e=$1; shift
/opt/wave-venv/bin/python3 lab.py g270 ../dl/validation-00000-of-00001.parquet ../dl/train-00000-of-00002.parquet $e "$@" 2>&1 | grep -v "Loading weights\|deprecated\|sequence length" > ../out/gemma_$e.log
