#!/bin/bash
# download Gemma 3 270M (float weights, safetensors) for the conversion experiments
cd /srv/wave/gemma/g270; B=https://huggingface.co/unsloth/gemma-3-270m/resolve/main
for f in config.json generation_config.json tokenizer.json tokenizer_config.json special_tokens_map.json added_tokens.json tokenizer.model model.safetensors; do [ -s $f ] || curl -sS -L --max-time 900 -o $f "$B/$f"; done; ls -la
