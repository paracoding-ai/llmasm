#!/bin/bash
# download WikiText-103 and prepare two training sets: 25 million words and the full set
set -euo pipefail
cd /srv/wave
B=https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/wikitext-103-raw-v1
for f in train-00000-of-00002 train-00001-of-00002 validation-00000-of-00001; do [ -s dl/$f.parquet ] || curl -sS -L --max-time 900 -o dl/$f.parquet "$B/$f.parquet"; done
ls -la dl
PY=/opt/wave-venv/bin/python3
$PY -I wave/code/prep_wt103.py dl/train-00000-of-00002.parquet dl/validation-00000-of-00001.parquet data25 25
$PY wave/code/codes.py data25 16000 5,5,4 data25/codes.json | head -2
echo PREP25 DONE
