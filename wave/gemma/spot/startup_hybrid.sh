#!/bin/bash
# Start-up script of the throwaway Spot machine for the hybrid test (rule + a small piece of the real layer, fitted by least squares).
# One job per (variant, set of layers), N at a time; each RESULT line goes to the serial port as it lands. Then power off.
say() { sed 's/^/WAVE /' > /dev/ttyS0; }
mkdir -p /mnt/d /opt/wave-venv /work/out; mount -o ro /dev/disk/by-id/google-wave-data /mnt/d; mount --bind /mnt/d/wave-venv /opt/wave-venv
id wave >/dev/null 2>&1 || useradd -m wave; chown -R wave /work
curl -sf -H Metadata-Flavor:Google http://metadata.google.internal/computeMetadata/v1/instance/attributes/hybrid -o /work/hybrid.py; chmod a+r /work/hybrid.py
N=$(( $(nproc) / 2 )); : > /work/jobs
for set in 0-17 0-10 0,2,4,6,8,10,12,14,16 0,1,3,5,7,8,10,6 6-9; do for v in rule att0 att256 att512 mlp256 mlp512 mlp1024; do echo "$v $set" >> /work/jobs; done; done
for l in $(seq 0 17); do for v in rule att0 att256 att512 mlp256 mlp512 mlp1024; do echo "$v $l" >> /work/jobs; done; done
echo "base base" >> /work/jobs
echo "starting $(wc -l < /work/jobs) jobs, $N at a time" | say
cat > /work/one.sh <<'F'
#!/bin/bash
cd /mnt/d; o=/work/out/$1_${2//,/.}.log
runuser -u wave -- env VARIANT=$1 SET=$2 THREADS=2 OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 \
  /opt/wave-venv/bin/python /work/hybrid.py /mnt/d/gemma/g270 /mnt/d/dl/validation-00000-of-00001.parquet /mnt/d/dl/train-00000-of-00002.parquet > $o 2>&1
grep -h "RESULT" $o | tee -a /work/results.txt | sed 's/^/WAVE /' > /dev/ttyS0
grep -q Traceback $o && { echo "WAVE FAILED $1 $2: $(grep -v Warn $o | tail -1 | cut -c1-200)" > /dev/ttyS0; }
F
chmod a+rx /work/one.sh
xargs -P $N -L 1 /work/one.sh < /work/jobs
{ echo "ALL RESULTS"; sort /work/results.txt; echo "ALL DONE"; } | say
sleep 900; poweroff
