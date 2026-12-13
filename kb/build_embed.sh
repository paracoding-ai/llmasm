#!/bin/bash
# Build the meaning-based index for the problem racks and upload it (gs://$BUCKET/embed/). Run on an llmasm VM (many cores).
BUCKET=${BUCKET:-YOUR_KB_BUCKET}; K=$(cd "$(dirname "$0")" && pwd); W=/root/embw; mkdir -p $W/src $W/out /var/lib/llmasm/embed-model
python3 -c "import onnxruntime,tokenizers" 2>/dev/null || { apt-get install -y -qq python3-pip python3-numpy >/dev/null 2>&1; pip3 install -q --break-system-packages --ignore-installed --no-deps onnxruntime tokenizers flatbuffers protobuf coloredlogs humanfriendly sympy mpmath packaging; }
M=/var/lib/llmasm/embed-model
if [ ! -s $M/model.onnx ]; then gcloud storage cp "gs://$BUCKET/models/embed/*" $M/ >/dev/null 2>&1 || true; fi
if [ ! -s $M/model.onnx ]; then for f in onnx/model.onnx tokenizer.json; do curl -sfL -o $M/$(basename $f) "https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/main/$f"; done; gcloud storage cp $M/* gs://$BUCKET/models/embed/ >/dev/null 2>&1; fi
gcloud storage rsync -r -x '^(models|bench|embed|gcp|fleet|lang)/.*' gs://$BUCKET $W/src >/dev/null 2>&1
python3 $K/embed.py build $W/src $W/out && gcloud storage cp $W/out/emb.npy $W/out/meta.jsonl gs://$BUCKET/embed/ >/dev/null 2>&1 && echo "uploaded index: $(du -sh $W/out | cut -f1)"; echo EMBED-BUILD-DONE
