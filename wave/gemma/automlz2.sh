#!/bin/bash
# AutoML-Zero-style search, several layers at once, long run on the box (no training). Result in /srv/wave/out/automlz2.log
cd /srv/wave/wave/gemma
PYTHONUNBUFFERED=1 /opt/wave-venv/bin/python automlz2.py /srv/wave/gemma/g270 /srv/wave/dl/validation-00000-of-00001.parquet /srv/wave/dl/train-00000-of-00002.parquet 2>&1 | grep --line-buffered "layer\|programs\|RESULT\|DONE\|Error\|Traceback" > /srv/wave/out/automlz2.log
