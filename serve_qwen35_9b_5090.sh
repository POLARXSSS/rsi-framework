#!/usr/bin/env bash
set -euo pipefail
runtime=/data/miaojiangbei/dgm-qwen35-vllm
: "${CUDA_VISIBLE_DEVICES:?Slurm did not assign a GPU}"
export HF_HOME="$runtime/cache/hf" VLLM_CACHE_ROOT="$runtime/cache/vllm" XDG_CACHE_HOME="$runtime/cache/xdg"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
headers="$runtime/tools/python-dev/usr/include"
export CPATH="$headers/python3.12:$headers${CPATH:+:$CPATH}"
exec "$runtime/.venv/bin/vllm" serve "$runtime/models/Qwen3.5-9B" \
  --host 127.0.0.1 --port "$1" --served-model-name Qwen3.5-9B \
  --language-model-only --dtype bfloat16 --max-model-len "${RSI_CONTEXT_WINDOW:-262144}" \
  --max-num-seqs 2 --max-num-batched-tokens 4096 --kv-cache-memory-bytes 10737418240 \
  --enforce-eager --enable-auto-tool-choice --tool-call-parser qwen3_coder --reasoning-parser qwen3
