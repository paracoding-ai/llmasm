#!/bin/bash
# AutoML-Zero attention-picker search on the box. Result in /srv/wave/out/pickevo.log
cd /srv/wave/wave/gemma; NWIN=3 NQ=48 MINUTES=8 BUDGETS=8,16,32,64 PYTHONUNBUFFERED=1 /opt/wave-venv/bin/python pickevo.py /srv/wave/gemma/g270 /srv/wave/dl/train-00000-of-00002.parquet /srv/wave/dl/validation-00000-of-00001.parquet 2>&1 | grep --line-buffered "picker\|baseline\|budget\|BEST\|RESULT\|DONE\|Error\|Trace" > /srv/wave/out/pickevo.log
