#!/bin/bash
# dev helper: run oss/bench.py for each "ENV=.. [ENV=..]" argument (use NT=n to set the thread count); log in /root/oss/bench.log
cd /root/llmasm; : > /root/oss/bench.log
for cfg in "$@"; do echo "=== $cfg" >> /root/oss/bench.log; nt=32; for kv in $cfg; do [ "${kv%%=*}" = NT ] && nt=${kv#*=}; done
  env $cfg python3 oss/bench.py build/engine_oss /var/lib/llmasm/models/current.gguf /root/oss/oracle.json $nt >> /root/oss/bench.log 2>&1; done
echo ALLDONE >> /root/oss/bench.log
