#!/bin/bash
# allgram.sh <model> : last-words tables from 25, 64 and 104 million words of text, built without the engine, then scored
# on the second half of the test text with the settings chosen earlier on the first half. Log: out/allgram.log
cd /srv/wave; PY=/opt/wave-venv/bin/python3; E=wave/engine/waveengine_asm; M=models/$1.bin; V=models/val100k.bin
{
[ -s dl/train-00001-of-00002.parquet ] || curl -sS -L --max-time 900 -o dl/train-00001-of-00002.parquet https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/wikitext-103-raw-v1/train-00001-of-00002.parquet
[ -s mem/more0.txt ] || $PY -I wave/code/prep_more.py dl/train-00000-of-00002.parquet dl/train-00001-of-00002.parquet 25 mem/more
$PY wave/engine/gramtext.py data25/codes.json mem/g64 data25/train.txt mem/more0.txt &
$PY wave/engine/gramtext.py data25/codes.json mem/g104 data25/train.txt mem/more0.txt mem/more1.txt &
wait
run() { name=$1; shift; b=$(env "$@" FROM=50000 $E $M eval $V 0 | grep -o "[0-9.]* choices per word, [0-9]* words per second"); echo "$name | second half: $b"; }
run "model alone" X=1
for g in "25 mem/$1.g25" "64 mem/g64" "104 mem/g104"; do set -- $g
  for gl in "0.2,0.3,0.4" "0.3,0.4,0.5" "0.3,0.5,0.6"; do run "$1 million words, last-words shares $gl, c=8" GRAM=$2 GLAM=$gl GC=8 & done; wait; done
ls -la mem | cut -c24-90; df -h / | tail -1; echo ALL DONE
} > out/allgram.log 2>&1
