#!/bin/bash
cd /srv/wave/wave/ourmoe; PYTHONUNBUFFERED=1 /opt/wave-venv/bin/python ourmoe.py /srv/wave/gemma/g270 /srv/wave/dl/train-00000-of-00002.parquet /srv/wave/dl/validation-00000-of-00001.parquet 2>&1 | grep --line-buffered "SEEN\|Gemma\|start\|after\|BEST\|RESULT\|DONE\|Error\|Trace\|line" > /srv/wave/out/ourmoe${TAG}.log
