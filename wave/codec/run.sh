#!/bin/bash
# AutoML-Zero codec search on the box. Result in /srv/wave/out/codec.log
cd /srv/wave/wave/codec; BUDGETS=0,3,2 MINUTES=14 PYTHONUNBUFFERED=1 /opt/wave-venv/bin/python codec_search.py /srv/wave/gemma/g270 /srv/wave/dl/train-00000-of-00002.parquet /srv/wave/dl/validation-00000-of-00001.parquet 2>&1 | grep --line-buffered "sample\|BASE\|same quality\|budget\|BEST\|RESULT\|DONE\|Error\|Trace\|line" > /srv/wave/out/codec.log
