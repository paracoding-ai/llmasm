#!/bin/bash
cd /srv/wave/wave/gemma; PYTHONUNBUFFERED=1 /opt/wave-venv/bin/python attnsparse.py /srv/wave/gemma/g270 /srv/wave/dl/validation-00000-of-00001.parquet 2>&1 | grep --line-buffered "layer\|Gemma\|each\|DONE\|Error\|Trace" > /srv/wave/out/attnsparse.log
