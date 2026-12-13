#!/bin/bash
# record draft-model guesses on logged conversations (engine MODE 9); output stays in /srv/wave/idx (private)
cd /srv/wave/eng; umask 027
TRACE_IN=/srv/wave/idx/trace_in.txt MTP=/var/lib/llmasm/models/mtp-gemma-4-26B-A4B-it-Q4_0.gguf ./engine_gemma26_pick /var/lib/llmasm/models/gemma-4-26B_q4_0-it.gguf 4 0 9 1 > /srv/wave/idx/trace_out.txt 2> /srv/wave/out/trace_err.log
echo DONE >> /srv/wave/out/trace_err.log
