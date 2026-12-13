#!/bin/bash
# The attention-picker search on 8,192-word texts. Result in /srv/wave/out/pickevo_long.log
cd /srv/wave/wave/gemma; T=8192 NWIN=2 NQ=32 NVAL=4 MINUTES=7 BUDGETS=16,64 PYTHONUNBUFFERED=1 /opt/wave-venv/bin/python pickevo.py /srv/wave/gemma/g270 /srv/wave/dl/train-00000-of-00002.parquet /srv/wave/dl/validation-00000-of-00001.parquet 2>&1 | grep --line-buffered "picker\|baseline\|budget\|BEST\|RESULT\|DONE\|Error\|Trace" > /srv/wave/out/pickevo_long.log
