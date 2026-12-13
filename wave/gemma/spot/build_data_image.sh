#!/bin/bash
# Build the data disk for the island run (as root on the box): the Python environment, Gemma 270M, the two text files and
# automlz3.py, on one ext4 disk.  Output: /srv/wave/spotimg/wave-data.tar.gz (upload to the test bucket, make an image).
set -e
SRC=/opt/llmasm/repo/wave/gemma; W=/srv/wave/spotimg; rm -rf $W; mkdir -p $W/mnt; cd $W
truncate -s 5G disk.raw; mkfs.ext4 -q -L wavedata disk.raw; mount -o loop disk.raw mnt
cp -a /opt/wave-venv mnt/wave-venv; mkdir mnt/gemma mnt/dl; cp -a /srv/wave/gemma/g270 mnt/gemma/
cp /srv/wave/dl/validation-00000-of-00001.parquet /srv/wave/dl/train-00000-of-00002.parquet mnt/dl/; cp $SRC/automlz3.py mnt/
umount mnt; tar --format=oldgnu -Scf - disk.raw | nice gzip -1 > wave-data.tar.gz; rm disk.raw; cp $SRC/spot/startup.sh $W/; chmod -R a+rX $W; ls -la $W | cut -c20-
