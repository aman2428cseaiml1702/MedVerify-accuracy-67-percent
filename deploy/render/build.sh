#!/usr/bin/env bash
set -euo pipefail
export HF_HOME="${HF_HOME:-$PWD/.cache/huggingface}"

python -m pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.0.0"
python -m pip install -r requirements.txt
hf download MoritzLaurer/mDeBERTa-v3-base-mnli-xnli \
    config.json model.safetensors tokenizer.json tokenizer_config.json \
    special_tokens_map.json spm.model added_tokens.json
