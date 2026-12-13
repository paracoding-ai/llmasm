#!/bin/bash
# score.sh <name> [eval option] : export a trained model, check the engine against PyTorch, and read 100,000 words of continuous text
cd /srv/wave/wave; PY=/opt/wave-venv/bin/python3; m=../models/$1
[ -x engine/waveengine_asm ] || make -C engine >/dev/null 2>&1
$PY engine/export.py $m.pt $m.bin ../data25/codes.json >/dev/null
$PY engine/check.py $m.pt $m.bin ../data25 2>&1 | tail -n 1 | cut -c1-110
[ -s ../models/val100k.bin ] || $PY engine/evalfile.py $m.pt $m.bin ../data25 100000 ../models/val100k.bin | tail -n 1
shift; for o in "$@"; do echo -n "option $o: "; engine/waveengine_asm $m.bin eval ../models/val100k.bin $o; done
