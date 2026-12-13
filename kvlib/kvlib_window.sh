#!/bin/bash
# [KVLIB-V1] gate 1 window: bench lock, production engine stopped for the run, started again (and healthy) before the lock goes
export HOME=/root
OUT=${OUT:-/srv/kv/kvlib-out/gate1}; mkdir -p $OUT; L=$OUT/window.log
exec 9>/run/llmasm-bench.lock
echo "$(date -u +%FT%TZ) waiting for the bench lock" >> $L
flock 9
echo "$(date -u +%FT%TZ) lock held; stopping paracoding-gemma-fast" >> $L
systemctl stop paracoding-gemma-fast; echo "$(date -u +%FT%TZ) stopped paracoding-gemma-fast" >> $L
restart(){ systemctl start paracoding-gemma-fast; echo "$(date -u +%FT%TZ) started paracoding-gemma-fast" >> $L
  for i in $(seq 1 90); do curl -s http://127.0.0.1:18301/health | grep -q '"ok"' && { echo "$(date -u +%FT%TZ) health ok" >> $L; return; }; sleep 5; done
  echo "$(date -u +%FT%TZ) HEALTH NOT OK after 450 s" >> $L; }
trap restart EXIT
free -g >> $L
timeout ${TMO:-1800} python3 ${SCRIPT:-/srv/kv/kvlib/lab/kvlib_gate1.py} /srv/kv/kvlib/build/engine_gemma26 $OUT >> $OUT/run.out 2>&1
echo "$(date -u +%FT%TZ) run exit $?" >> $L
