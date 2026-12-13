#!/bin/bash
# Straight-line-rule test on the box (no training). Result in /srv/wave/out/linear.log
cd /srv/wave/wave/gemma
PYTHONUNBUFFERED=1 /opt/wave-venv/bin/python linear.py /srv/wave/gemma/g270 /srv/wave/dl/validation-00000-of-00001.parquet /srv/wave/dl/train-00000-of-00002.parquet 2>&1 | grep --line-buffered "fitted\|Gemma as\|layer\|DONE\|Error\|Traceback" > /srv/wave/out/linear.log
