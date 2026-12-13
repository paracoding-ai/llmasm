#!/bin/bash
# [MEMKEEP-V1] stored answers: a fresh engine seeded with the logged (not model-written) answers of the same tasks, prompts 0-8
cd /srv/wave/eng; umask 077
GEMMA_MEMSEED=/srv/wave/idx/seed_logged.bin /opt/wave-venv/bin/python gen_answers.py /srv/wave/idx/trace_in.txt /srv/wave/idx/ms_a.txt 600 0 9 > /srv/wave/out/ms_a.log 2>&1
echo DONE >> /srv/wave/out/ms_a.log
