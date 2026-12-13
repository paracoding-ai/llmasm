#!/bin/bash
# Mirror the model files we run into gs://$BUCKET/models/ (run on a VM with storage write scope). One file at a time: download, upload, delete.
BUCKET=${BUCKET:-YOUR_KB_BUCKET}; D=/root/mirror; mkdir -p $D
[ -x /root/hfenv/bin/hf ] || { apt-get install -y -qq python3-venv >/dev/null; python3 -m venv /root/hfenv; /root/hfenv/bin/pip install -q -U huggingface_hub hf_transfer; }
export HF_HUB_ENABLE_HF_TRANSFER=1
while read repo file; do
  [ -z "$repo" ] && continue
  gcloud storage ls gs://$BUCKET/models/$file >/dev/null 2>&1 && { echo "have $file"; continue; }
  /root/hfenv/bin/hf download $repo $file --local-dir $D >/dev/null 2>&1 && gcloud storage cp $D/$file gs://$BUCKET/models/$file >/dev/null 2>&1 && echo "mirrored $file $(stat -c %s $D/$file)"; rm -f $D/$file
done <<'LIST'
google/gemma-4-31B-it-qat-q4_0-gguf gemma-4-31B_q4_0-it.gguf
ggml-org/gemma-4-31B-it-GGUF mtp-gemma-4-31B-it-Q4_0.gguf
ggml-org/gpt-oss-120b-GGUF gpt-oss-120b-MXFP4.gguf
ggml-org/gpt-oss-120b-GGUF eagle3-gpt-oss-120b-Q8_0.gguf
ggml-org/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-GGUF NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-Q8_0.gguf
ggml-org/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-GGUF mtp-NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-Q4_0.gguf
LIST
echo MIRROR-DONE
