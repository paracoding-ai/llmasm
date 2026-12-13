#!/bin/bash
# Save the loaded knowledge base (Postgres data directory: tables + indexes) to gs://$BUCKET/snapshot/ so that the next boot
# restores it in about a minute instead of re-indexing everything. Run on an llmasm VM after a complete load.
BUCKET=${BUCKET:-$(curl -sf -H Metadata-Flavor:Google http://metadata.google.internal/computeMetadata/v1/instance/attributes/llmasm-bucket)}
PD=${KB_PG:-/mnt/llmasm/kbpg}; V=$(ls /usr/lib/postgresql | sort -n | tail -1); command -v zstd >/dev/null || apt-get install -y -qq zstd >/dev/null 2>&1
sudo -u postgres psql -p 5433 -d kb -qAt -c "select count(*)||' docs, '||(select count(*) from load_log)||' files' from docs"
systemctl stop llmasm-kb 2>/dev/null; sudo -u postgres /usr/lib/postgresql/$V/bin/pg_ctl -D $PD stop -m fast >/dev/null
t0=$(date +%s); tar -c -C $PD . | zstd -T0 -3 | gcloud storage cp - gs://$BUCKET/snapshot/kbpg-$V.tar.zst 2>&1 | tail -n 1
echo "snapshot uploaded in $(( $(date +%s)-t0 ))s: $(gcloud storage ls -l gs://$BUCKET/snapshot/kbpg-$V.tar.zst | head -n 1)"
sudo -u postgres /usr/lib/postgresql/$V/bin/pg_ctl -D $PD -l $PD/pg.log start >/dev/null; systemctl start llmasm-kb 2>/dev/null; echo SNAPSHOT-DONE
