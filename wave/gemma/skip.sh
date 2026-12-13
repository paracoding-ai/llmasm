#!/bin/bash
# Switch test on the box (no training). Result in /srv/wave/out/skip.log
cd /srv/wave/wave/gemma
PYTHONUNBUFFERED=1 /opt/wave-venv/bin/python skip.py /srv/wave/gemma/g270 /srv/wave/dl/validation-00000-of-00001.parquet 2>&1 | grep --line-buffered "Gemma\|layer\|threshold\|measured\|DONE\|Error" > /srv/wave/out/skip.log
