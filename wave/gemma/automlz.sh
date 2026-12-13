#!/bin/bash
# AutoML-Zero-style equation search for Gemma layers on the box (no training). Result in /srv/wave/out/automlz.log
cd /srv/wave/wave/gemma; : > /srv/wave/out/automlz.log
for l in ${LAYERS:-8 12}; do
LAYER=$l PYTHONUNBUFFERED=1 /opt/wave-venv/bin/python automlz.py /srv/wave/gemma/g270 /srv/wave/dl/validation-00000-of-00001.parquet /srv/wave/dl/train-00000-of-00002.parquet 2>&1 | grep --line-buffered "layer\|programs\|RESULT\|DONE\|Error\|Traceback" >> /srv/wave/out/automlz.log
done
