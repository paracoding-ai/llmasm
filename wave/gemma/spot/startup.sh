#!/bin/bash
# Start-up script of the throwaway Spot machine (test project, no public address): one AutoML-Zero island per 2 vCPUs,
# progress and results to the serial port and to the test bucket, then power off.
B=gs://YOUR_BUCKET/automlz3; MIN=${MIN:-30}
say() { sed 's/^/WAVE /' > /dev/ttyS0; }
mkdir -p /mnt/d /opt/wave-venv /work/isl /work/out; mount -o ro /dev/disk/by-id/google-wave-data /mnt/d; mount --bind /mnt/d/wave-venv /opt/wave-venv
id wave >/dev/null 2>&1 || useradd -m wave; chown -R wave /work
N=$(( $(nproc) / 2 )); echo "starting $N islands for $MIN minutes; $(free -g | grep Mem)" | say
cd /mnt/d; pids=""; S=/mnt/d/automlz3.py
curl -sf -H Metadata-Flavor:Google http://metadata.google.internal/computeMetadata/v1/instance/attributes/automlz3 -o /work/automlz3.py && S=/work/automlz3.py; chmod a+r /work/automlz3.py 2>/dev/null; echo "program: $S" | say
for s in $(seq 1 $N); do
  runuser -u wave -- env SEED=$s NISL=$N ISLAND_DIR=/work/isl THREADS=2 OMP_NUM_THREADS=2 MINUTES=$MIN NFIT=24 NHOLD=8 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 \
    /opt/wave-venv/bin/python $S /mnt/d/gemma/g270 /mnt/d/dl/validation-00000-of-00001.parquet /mnt/d/dl/train-00000-of-00002.parquet > /work/out/$s.log 2>&1 &
  pids="$pids $!"
done
( while sleep 600; do grep -h "island\|programs\|RESULT\|Error\|Traceback" /work/out/1.log | tail -4 | cut -c1-400 | say; free -g | grep Mem | say
    tar czf /work/logs.tgz -C /work out isl; gcloud storage cp -q /work/logs.tgz $B/logs.tgz 2>&1 | tail -1 | say; done ) &
wait $pids
grep -h "RESULT\|all islands\|evolution stopped\|equation leaves\|Error\|Traceback" /work/out/1.log | cut -c1-600 | say
tar czf /work/logs.tgz -C /work out isl; gcloud storage cp -q /work/logs.tgz $B/logs.tgz 2>&1 | tail -1 | say
echo "ALL DONE" | say; sleep 30; poweroff
