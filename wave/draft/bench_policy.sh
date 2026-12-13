#!/bin/bash
# real engine, same 14 prompts: today's settings vs the evolved line-only policy (KMAX=3 PMIN=0.5, no copying)
cd /srv/wave/eng; umask 027
/opt/wave-venv/bin/python gen_answers.py /srv/wave/idx/trace_in.txt /srv/wave/idx/bench_default.txt 600 > /srv/wave/out/bench_default.log 2>&1
KMAX=3 PMIN=0.5 NOCOPY=1 NOMEMCOPY=1 /opt/wave-venv/bin/python gen_answers.py /srv/wave/idx/trace_in.txt /srv/wave/idx/bench_evolved.txt 600 > /srv/wave/out/bench_evolved.log 2>&1
echo DONE >> /srv/wave/out/bench_evolved.log
