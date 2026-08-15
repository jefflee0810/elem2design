#!/usr/bin/env bash
# Qwen3-VL planner on GPU 4 (env e2d_junhwan -- transformers 5.3.0).
# Model load takes a few minutes; poll GET /health until it answers.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export CUDA_VISIBLE_DEVICES="${PLANNER_GPU:-4}"
export HF_HOME=/data/jaeho/huggingface
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONNOUSERSITE=1     # the Qwen env must not pick up ~/.local
export PYTHONPATH="/home/cvlab19/project/junhwan/POSTERGEN/Qwen-VL-Series-Finetune/src:${PYTHONPATH:-}"
# PLANNER_MODEL overrides the checkpoint; anything else can still be passed through as "$@"
MODEL_ARG=()
[ -n "${PLANNER_MODEL:-}" ] && MODEL_ARG=(--model "$PLANNER_MODEL")
exec conda run --no-capture-output -n e2d_junhwan \
    python "$HERE/planner_server.py" --port "${PLANNER_PORT:-18010}" \
    "${MODEL_ARG[@]}" "$@"
