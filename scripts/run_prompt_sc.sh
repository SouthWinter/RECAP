#!/usr/bin/env bash
set -euo pipefail

BACKEND="${BACKEND:-qwen}"
INPUT="${INPUT:?Set INPUT to a canonical RECAP JSONL file}"
WORK_DIR="${WORK_DIR:?Set WORK_DIR for the self-consistency run}"
GPU_ID="${GPU_ID:-0}"
LIMIT="${LIMIT:-}"

MODEL_ROOT="${MODEL_ROOT:-models}"
QWEN_PATH="${QWEN_PATH:-${MODEL_ROOT}/Qwen3-VL-8B-Instruct}"
INTERNVL_PATH="${INTERNVL_PATH:-OpenGVLab/InternVL3_5-8B-HF}"
LLAVA_PATH="${LLAVA_PATH:-llava-hf/llava-1.5-7b-hf}"

PIXELS="${PIXELS:-50176}"
MIN_PATCHES="${MIN_PATCHES:-1}"
MAX_PATCHES="${MAX_PATCHES:-12}"

common_args=(
  --input "${INPUT}"
  --work-dir "${WORK_DIR}"
  --device cuda
  --device-map auto
  --keep-non-left-right
  --probe-mode prompt_sc
)
if [[ -n "${LIMIT}" ]]; then
  common_args+=(--limit "${LIMIT}")
fi

case "${BACKEND}" in
  qwen)
    if [[ ! -d "${QWEN_PATH}" ]]; then
      echo "Qwen3 checkpoint not found: ${QWEN_PATH}" >&2
      exit 2
    fi
    command=(
      python -u -m recap.cli run-qwen-direct
      "${common_args[@]}"
      --pretrained "${QWEN_PATH}"
      --attn-implementation eager
      --min-pixels "${PIXELS}"
      --max-pixels "${PIXELS}"
    )
    ;;
  internvl)
    command=(
      python -u -m recap.cli run-internvl-direct
      "${common_args[@]}"
      --pretrained "${INTERNVL_PATH}"
      --dtype "${INTERNVL_DTYPE:-bfloat16}"
      --min-patches "${MIN_PATCHES}"
      --max-patches "${MAX_PATCHES}"
    )
    if [[ "${TRUST_REMOTE_CODE:-0}" == "1" ]]; then
      command+=(--trust-remote-code)
    fi
    ;;
  llava)
    command=(
      python -u -m recap.cli run-llava-direct
      "${common_args[@]}"
      --pretrained "${LLAVA_PATH}"
      --dtype "${LLAVA_DTYPE:-float16}"
      --trust-remote-code
      --attn-implementation eager
    )
    ;;
  *)
    echo "Unknown BACKEND=${BACKEND}; use qwen, internvl, or llava." >&2
    exit 2
    ;;
esac

mkdir -p "${WORK_DIR}"
CUDA_VISIBLE_DEVICES="${GPU_ID}" TOKENIZERS_PARALLELISM=false "${command[@]}"

python -m recap.cli compact-metrics \
  --input "${WORK_DIR}/metrics.json" \
  --output "${WORK_DIR}/metrics_compact.json" \
  --risks confidence,prompt_sc \
  --include-by-family

echo "Prompt-SC complete: ${WORK_DIR}/metrics_compact.json"
