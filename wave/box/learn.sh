#!/bin/bash
# learn.sh <model> <last-words table> : the learn-by-reading test. Log: out/learn.log
cd /srv/wave; PY=/opt/wave-venv/bin/python3; E=wave/engine/waveengine_asm; M=models/$1; G=mem/$2
{
[ -s dl/test.parquet ] || curl -sS -L --max-time 300 -o dl/test.parquet https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/wikitext-103-raw-v1/test-00000-of-00001.parquet
$PY -I wave/engine/learnfile.py dl/test.parquet mem/learn
cd wave; $PY engine/evalfile.py ../$M.pt ../$M.bin ../data25 0 ../mem/learn.bin ../mem/learn.txt | tail -n 1; cd ..
run() { name=$1; mk=$2; shift 2; r=$(env "$@" MARKS=mem/learn.$mk $E $M.bin eval mem/learn.bin 0 | grep -o "^[0-9]* words.*choices per word"); echo "$name | $r"; }
echo "--- choosing settings on the first 20 articles"
run "model alone" first.tune X=1
run "model + 104M-word memory, no notes" first.tune GRAM=$G GLAM=0.3,0.4,0.5 GC=8
for nl in "0.2,0.4,0.6" "0.3,0.5,0.7" "0.1,0.3,0.5" "0.4,0.6,0.8"; do for nc in 0.5 1 2; do
  run "notes from first half, shares $nl, c=$nc" first.tune GRAM=$G GLAM=0.3,0.4,0.5 GC=8 LEARN=1 NLAM=$nl NC=$nc & done; wait; done
} > out/learn.log 2>&1
