#!/usr/bin/env bash
set -eu
mkdir -p data/generator
base=https://huggingface.co/google/flan-t5-small/resolve/0fc9ddf78a1e988dac52e2dac162b0ede4fd74ab
for f in config.json generation_config.json tokenizer.json tokenizer_config.json special_tokens_map.json spiece.model model.safetensors; do
  if [ ! -s "data/generator/$f" ]; then
    curl -fsSL --retry 5 --retry-all-errors -C - -o "data/generator/$f.part" "$base/$f"
    mv "data/generator/$f.part" "data/generator/$f"
  fi
done
