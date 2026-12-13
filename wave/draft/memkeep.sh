#!/bin/bash
# [MEMKEEP-V1] test: does the memory of earlier answers survive a restart?
#  A: fresh engine writes answers to prompts 0-8, keeping its memory in a file
#  B: a NEW engine (restart) with that file writes prompts 9-13      C: a new engine without the file writes prompts 9-13
cd /srv/wave/eng; umask 077; M=/srv/wave/idx/mem_test.bin; rm -f $M
GEMMA_MEMFILE=$M /opt/wave-venv/bin/python gen_answers.py /srv/wave/idx/trace_in.txt /srv/wave/idx/mk_a.txt 600 0 9 > /srv/wave/out/mk_a.log 2>&1
ls -la $M >> /srv/wave/out/mk_a.log
GEMMA_MEMFILE=$M /opt/wave-venv/bin/python gen_answers.py /srv/wave/idx/trace_in.txt /srv/wave/idx/mk_b.txt 600 9 14 > /srv/wave/out/mk_b.log 2>&1
/opt/wave-venv/bin/python gen_answers.py /srv/wave/idx/trace_in.txt /srv/wave/idx/mk_c.txt 600 9 14 > /srv/wave/out/mk_c.log 2>&1
echo DONE >> /srv/wave/out/mk_c.log
