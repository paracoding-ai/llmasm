#!/bin/bash
cd /srv/wave/wave/hashhead; PYTHONUNBUFFERED=1 /opt/wave-venv/bin/python hashhead.py /srv/wave/gemma/g270 /srv/wave/dl/train-00000-of-00002.parquet /srv/wave/dl/validation-00000-of-00001.parquet 2>&1 | grep --line-buffered "vocab\|baseline\|budget\|RESULT\|DONE\|Error\|Trace\|line" > /srv/wave/out/hashhead${TAG}.log
