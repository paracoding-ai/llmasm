#!/bin/bash
# Bring up the knowledge box on THIS VM: Postgres with its data in RAM (/dev/shm), corpus pulled from the bucket, search API on 127.0.0.1:8700.
# Re-run any time to pick up newly uploaded files (only new files are loaded).
BUCKET=${BUCKET:-YOUR_KB_BUCKET}; K=$(cd "$(dirname "$0")" && pwd); export DEBIAN_FRONTEND=noninteractive
command -v pg_ctlcluster >/dev/null || { apt-get update -qq; apt-get install -y -qq postgresql python3-psycopg2 >/dev/null; }
V=$(ls /usr/lib/postgresql | sort -n | tail -1); PD=${KB_PG:-/dev/shm/kbpg}; SRC=${KB_SRC:-/dev/shm/kbsrc}
# fast path: a prebuilt database (tables + indexes) made by kb/kb_snapshot.sh; only files added to the bucket since then are loaded below
if [ ! -f $PD/PG_VERSION ] && [ -z "$KB_NO_SNAPSHOT" ] && gcloud storage ls gs://$BUCKET/snapshot/kbpg-$V.tar.zst >/dev/null 2>&1; then
  t0=$(date +%s); systemctl disable --now postgresql >/dev/null 2>&1; mkdir -p $PD /var/run/postgresql && chown postgres:postgres /var/run/postgresql
  command -v zstd >/dev/null || apt-get install -y -qq zstd >/dev/null 2>&1
  gcloud storage cat gs://$BUCKET/snapshot/kbpg-$V.tar.zst | zstd -d -T0 | tar -x -p -C $PD && chown -R postgres:postgres $PD && chmod 700 $PD && echo "snapshot restored in $(( $(date +%s)-t0 ))s" || { echo "snapshot restore failed, rebuilding"; rm -rf $PD; }
fi
if [ ! -f $PD/PG_VERSION ]; then
  systemctl disable --now postgresql >/dev/null 2>&1; mkdir -p $PD && chown postgres:postgres $PD
  sudo -u postgres /usr/lib/postgresql/$V/bin/initdb -D $PD >/dev/null
  cat >> $PD/postgresql.conf <<CONF
listen_addresses = ''
port = 5433
unix_socket_directories = '/var/run/postgresql'
shared_buffers = ${KB_SHARED_BUFFERS:-16GB}
work_mem = 256MB
maintenance_work_mem = 8GB
max_parallel_maintenance_workers = 8
fsync = off
synchronous_commit = off
full_page_writes = off
CONF
  mkdir -p /var/run/postgresql && chown postgres:postgres /var/run/postgresql
  sudo -u postgres /usr/lib/postgresql/$V/bin/pg_ctl -D $PD -l $PD/pg.log start >/dev/null && sleep 2
  sudo -u postgres createdb -p 5433 kb
fi
pgrep -f "[p]ostgres -D $PD" >/dev/null || sudo -u postgres /usr/lib/postgresql/$V/bin/pg_ctl -D $PD -l $PD/pg.log start >/dev/null
mkdir -p $SRC && gcloud storage rsync -r -x '^(models|bench|embed|snapshot)/.*' gs://$BUCKET $SRC >/dev/null 2>&1
python3 $K/kb_load.py $SRC
[ -n "$KB_NO_SERVER" ] || pgrep -f "[k]b_server.py" >/dev/null || (nohup python3 $K/kb_server.py > /dev/shm/kb_server.log 2>&1 < /dev/null &)
sleep 1; curl -s 127.0.0.1:8700/health; echo
