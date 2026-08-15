#!/usr/bin/env bash
# Qwen3-VL planner on GPU 4, env `jaeho_qwen` -- the same env the predictor runs in.
#
# It used to run in `e2d_junhwan`. Both have transformers 5.3.0 and both produce byte-identical
# plans at temperature 0 (checked against the same turn-0 request), so the move just removes an env
# from the setup. The judge stays in `e2d_junhwan`: vllm pins torch==2.11.0 and excludes
# transformers 5.3.*, which is exactly what the Qwen predictor needs, so it cannot join them.
#
# PYTHONPATH still points at the planner's own training repo -- `dataset.data_utils` there is what
# built its prompts. The editable installs in `jaeho_qwen` claim only `common`, `crello`,
# `layoutlib` and `opencole`, so they do not shadow it.
#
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
# the env's python directly, not `conda run` -- conda swallows short flags as its own abbreviations
PY="${PLANNER_PY:-/home/cvlab19/anaconda3/envs/jaeho_qwen/bin/python}"
exec "$PY" "$HERE/planner_server.py" --port "${PLANNER_PORT:-18010}" \
    "${MODEL_ARG[@]}" "$@"
