#!/bin/bash
# fetch-model.sh HF_REPO FILE  -> /root/models/FILE. Prefers our GCS mirror (gs://$BUCKET/models/, same region: fast), else Hugging Face.
set -e; BUCKET=${BUCKET:-YOUR_KB_BUCKET}; mkdir -p /root/models
if gcloud storage cp gs://$BUCKET/models/$2 /root/models/$2 >/dev/null 2>&1; then echo "from GCS mirror"; ls -la "/root/models/$2"; exit 0; fi
[ -x /root/hfenv/bin/hf ] || { apt-get install -y -qq python3-venv >/dev/null; python3 -m venv /root/hfenv; /root/hfenv/bin/pip install -q -U huggingface_hub hf_transfer; }
export HF_HUB_ENABLE_HF_TRANSFER=1
/root/hfenv/bin/hf download "$1" "$2" --local-dir /root/models 2>&1 | grep -v -E "it/s|Fetching" || true
echo "from Hugging Face"; ls -la "/root/models/$2"
