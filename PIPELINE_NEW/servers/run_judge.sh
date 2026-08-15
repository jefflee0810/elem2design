#!/usr/bin/env bash
# Qwen3.5-9B judge on GPU 6, served with vLLM's OpenAI-compatible API (env e2d_junhwan).
# limit-mm-per-prompt must exceed N candidates + 1 previous canvas.
set -euo pipefail
# JUDGE_MODEL is the weights dir, JUDGE_NAME the id the pipeline asks for (--judge-model)
SNAP="${JUDGE_MODEL:-/data/jaeho/huggingface/hub/models--Qwen--Qwen3.5-9B/snapshots/c202236235762e1c871ad0ccb60c8ee5ba337b9a}"
NAME="${JUDGE_NAME:-qwen3.5-9b-judge}"
export CUDA_VISIBLE_DEVICES="${JUDGE_GPU:-6}"
export HF_HOME=/data/jaeho/huggingface
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONNOUSERSITE=1
# flashinfer JIT-compiles its sampling kernels at startup and hardcodes
# `-ccbin .../x86_64-conda-linux-gnu-cc` (conda gcc 14.3). CUDA 12.4's nvcc rejects gcc > 13, and a
# NVCC_PREPEND_FLAGS -ccbin loses because flashinfer's own flag comes later ("the last value of this
# option was used"). Skipping the flashinfer sampler avoids the compile entirely; the append flag is
# a fallback for any other JIT path, since -allow-unsupported-compiler is order-independent.
export VLLM_USE_FLASHINFER_SAMPLER=0
export NVCC_APPEND_FLAGS="-allow-unsupported-compiler"
exec conda run --no-capture-output -n e2d_junhwan \
    vllm serve "$SNAP" \
      --served-model-name "$NAME" \
      --host 127.0.0.1 --port "${JUDGE_PORT:-18011}" \
      --dtype bfloat16 \
      --max-model-len 16384 \
      --gpu-memory-utilization 0.85 \
      --limit-mm-per-prompt '{"image": 10}' \
      --chat-template "$SNAP/chat_template.jinja" \
      "$@"
