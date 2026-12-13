#!/bin/bash
# Families and roots tests for the vocabulary step, on the box. Result in /srv/wave/out/vocab_codes.log
cd /srv/wave/gemma
PYTHONUNBUFFERED=1 /opt/wave-venv/bin/python /srv/wave/wave/gemma/vocab_codes.py g270.gw x_val.bin x_cal.bin > /srv/wave/out/vocab_codes.log 2>&1
