#!/usr/bin/env bash
# Judge served with vLLM's OpenAI-compatible API (env e2d_junhwan).
#
#   bash run_judge.sh --model /data/jaeho/huggingface/hub/models--Qwen--Qwen3.5-27B --gpus 6,7
#   bash run_judge.sh --gpus 6                       # default model
#   JUDGE_GPU=6 bash run_judge.sh                    # older form still works
#
#   --model  weights dir, or a HF hub dir -- `models--*` is resolved to its snapshot
#   --gpus   comma-separated; tensor-parallel-size follows the count
#   --name   id the pipeline asks for with --judge-model (default: derived from the dir)
#   --util   gpu-memory-utilization (default 0.85)
#   --max-len  max-model-len (default 16384)
# anything after these is passed through to `vllm serve`.
set -euo pipefail

MODEL="${JUDGE_MODEL:-/data/jaeho/huggingface/hub/models--Qwen--Qwen3.5-9B}"
GPUS="${JUDGE_GPU:-6}"
NAME="${JUDGE_NAME:-}"
UTIL=0.85
# 16 of the 27B's 64 layers are full attention (the rest linear), so KV is only 64KB/token and
# the pool at util 0.85 holds ~500k tokens -- 16384 was leaving almost all of it unused. This does
# not allocate: vLLM sizes the pool from --gpu-memory-utilization and only refuses to start if the
# pool cannot hold ONE sequence this long. Raising it is what lets a judge request carry every
# element's artwork (at 768px, ~576 tokens per image).
MAXLEN=65536
PORT="${JUDGE_PORT:-18011}"
MMLIMIT="${JUDGE_MM_LIMIT:-64}"   # images per request, see below
EXTRA=()
while [ $# -gt 0 ]; do
  case "$1" in
    --model)   MODEL="$2";  shift 2 ;;
    --gpus)    GPUS="$2";   shift 2 ;;
    --name)    NAME="$2";   shift 2 ;;
    --util)    UTIL="$2";   shift 2 ;;
    --max-len) MAXLEN="$2"; shift 2 ;;
    --port)    PORT="$2";   shift 2 ;;
    --mm-limit) MMLIMIT="$2"; shift 2 ;;
    *)         EXTRA+=("$1"); shift ;;
  esac
done

# a hub dir holds the weights one level down under snapshots/<hash>
if [ -d "$MODEL/snapshots" ]; then
  SNAP="$(find "$MODEL/snapshots" -mindepth 1 -maxdepth 1 -type d | head -1)"
  [ -n "$SNAP" ] || { echo "no snapshot under $MODEL/snapshots" >&2; exit 1; }
else
  SNAP="$MODEL"
fi
[ -f "$SNAP/config.json" ] || { echo "no config.json in $SNAP" >&2; exit 1; }

# tensor parallelism must equal the number of visible GPUs
TP="$(awk -F, '{print NF}' <<<"$GPUS")"
if [ -z "$NAME" ]; then
  NAME="$(basename "$MODEL" | sed 's/^models--Qwen--//; s/^models--//' | tr 'A-Z' 'a-z')-judge"
fi

export CUDA_VISIBLE_DEVICES="$GPUS"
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

echo "[judge] $SNAP"
echo "[judge] name=$NAME gpus=$GPUS tp=$TP util=$UTIL max_len=$MAXLEN port=$PORT mm_limit=$MMLIMIT"

# limit-mm-per-prompt must cover EVERY picture one request can carry:
#   the group's image-element assets + 1 previous canvas + N candidates
# The assets are the unbounded part -- a decorative group can hold 30+ image elements -- and
# going over is an HTTP 400 the pipeline can only answer by falling back to candidate 0.
# 10 was sized before the assets were sent at all.
exec conda run --no-capture-output -n e2d_junhwan \
    vllm serve "$SNAP" \
      --served-model-name "$NAME" \
      --host 127.0.0.1 --port "$PORT" \
      --dtype bfloat16 \
      --tensor-parallel-size "$TP" \
      --max-model-len "$MAXLEN" \
      --gpu-memory-utilization "$UTIL" \
      --limit-mm-per-prompt "{\"image\": $MMLIMIT}" \
      --chat-template "$SNAP/chat_template.jinja" \
      "${EXTRA[@]}"
