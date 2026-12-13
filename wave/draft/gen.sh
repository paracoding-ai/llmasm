#!/bin/bash
cd /srv/wave/eng; umask 027
/opt/wave-venv/bin/python gen_answers.py /srv/wave/idx/trace_in.txt /srv/wave/idx/trace_in_gen.txt 600 > /srv/wave/out/gen.log 2>&1
TRACE_IN=/srv/wave/idx/trace_in_gen.txt MTP=/var/lib/llmasm/models/mtp-gemma-4-26B-A4B-it-Q4_0.gguf ./engine_gemma26_pick /var/lib/llmasm/models/gemma-4-26B_q4_0-it.gguf 4 0 9 1 > /srv/wave/idx/trace_out.txt 2> /srv/wave/out/trace_err.log
echo DONE >> /srv/wave/out/gen.log
