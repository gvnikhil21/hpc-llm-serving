#!/usr/bin/env bash
# Starts a vLLM OpenAI-compatible server. Override any setting via environment variables.
set -euo pipefail

MODEL="${MODEL:-Qwen/Qwen2.5-1.5B-Instruct-AWQ}"
PORT="${PORT:-8000}"
GPU_UTIL="${GPU_UTIL:-0.85}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-2048}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-32}"
QUANT="${QUANT-awq}"           # unset -> awq; set to "" for an FP16 model
EXTRA_ARGS="${EXTRA_ARGS:-}"   # e.g. "--enforce-eager" if you hit OOM on the 4 GB GPU

QUANT_ARGS=()
if [[ -n "$QUANT" ]]; then
  QUANT_ARGS=(--quantization "$QUANT")
fi

# $EXTRA_ARGS is intentionally unquoted so it splits into separate flags.
# shellcheck disable=SC2086
exec vllm serve "$MODEL" \
  --host 0.0.0.0 \
  --port "$PORT" \
  --gpu-memory-utilization "$GPU_UTIL" \
  --max-model-len "$MAX_MODEL_LEN" \
  --max-num-seqs "$MAX_NUM_SEQS" \
  "${QUANT_ARGS[@]}" \
  $EXTRA_ARGS
