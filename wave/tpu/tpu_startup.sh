#!/bin/bash
# [TPU-V1] TPU VM startup (runs as root at boot). Data disk = our 31B GGUF + JAX/libtpu wheels + gemma_tpu.py.
# No internet: everything comes from the disk; results go out as guest attributes (namespace "wave").
exec > /var/log/wave-tpu.log 2>&1
put(){ curl -s -m 5 -X PUT --data "$2" -H "Metadata-Flavor: Google" "http://metadata.google.internal/computeMetadata/v1/instance/guest-attributes/wave/$1"; }
put boot "$(date -u +%T) $(python3 --version 2>&1) $(nproc) cpus $(free -g | awk '/Mem/{print $2}') GB"
mkdir -p /mnt/data; ok=0
for d in /dev/nvme0n2 /dev/nvme1n1 /dev/nvme2n1 /dev/sdb /dev/sdc /dev/disk/by-id/google-wavedata; do
  [ -b "$d" ] && mount -o ro "$d" /mnt/data 2>/dev/null && [ -d /mnt/data/tpu ] && ok=1 && break; umount /mnt/data 2>/dev/null; done
put disk "$ok $(lsblk -ndo NAME,SIZE | tr '\n' ' ')"
[ $ok = 1 ] || exit 1
mkdir -p /opt/py /opt/run && cp /mnt/data/tpu/*.py /opt/run/
for w in /mnt/data/tpu/wheels/*.whl; do python3 -c "import zipfile,sys;zipfile.ZipFile(sys.argv[1]).extractall('/opt/py')" "$w"; done
put wheels "$(date -u +%T)"
cat /mnt/data/models/gemma-4-31B_q4_0-it.gguf > /dev/null &   # warm the page cache while JAX starts
cd /opt/run && PYTHONPATH=/opt/py timeout 1500 python3 gemma_tpu.py tpu /mnt/data/models/gemma-4-31B_q4_0-it.gguf > /var/log/wave-run.log 2>&1
put exit "$? $(date -u +%T)"
put tail "$(grep -v '^ *$' /var/log/wave-run.log | tail -c 3500)"
