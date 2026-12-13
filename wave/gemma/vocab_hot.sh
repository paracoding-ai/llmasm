#!/bin/bash
# Hot-vocabulary measurement on the box. Result in /srv/wave/out/vocab_hot.log; ranking saved to /srv/wave/gemma/vocab_order.npy
cd /srv/wave/wave/gemma
PYTHONUNBUFFERED=1 NROWS=${NROWS:-600000} /opt/wave-venv/bin/python vocab_hot.py /srv/wave/gemma/g270 /srv/wave/dl/validation-00000-of-00001.parquet /srv/wave/dl/train-00001-of-00002.parquet /srv/wave/gemma/vocab_order.npy 2>&1 | grep --line-buffered "million\|cover\|hot set\|Gemma scoring\|DONE\|Error" > /srv/wave/out/vocab_hot.log
