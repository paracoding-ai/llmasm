#!/bin/bash
# dev helper: run the oracle check for each env setting given as an argument ("A16=0" "A16=1" ...); log in /root/oss/check.log
cd /root/llmasm; : > /root/oss/check.log
for cfg in "$@"; do echo "=== $cfg" >> /root/oss/check.log
  env $cfg REFDIR=/root/oss python3 oss/check.py build/engine_oss /var/lib/llmasm/models/current.gguf /root/oss/oracle.json >> /root/oss/check.log 2>&1; done
echo ALLDONE >> /root/oss/check.log
