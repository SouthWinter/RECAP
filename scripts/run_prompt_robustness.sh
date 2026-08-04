#!/usr/bin/env bash
set -euo pipefail

BACKEND="${BACKEND:-qwen}"
INPUT="${INPUT:?Set INPUT to a canonical RECAP JSONL file}"
WORK_DIR_ROOT="${WORK_DIR_ROOT:?Set WORK_DIR_ROOT for the four fixed-template runs}"
GPU_ID="${GPU_ID:-0}"
LIMIT="${LIMIT:-}"
SKIP_EXISTING="${SKIP_EXISTING:-1}"
CANONICAL_RUN_DIR="${CANONICAL_RUN_DIR:-}"

MODEL_ROOT="${MODEL_ROOT:-models}"
QWEN_PATH="${QWEN_PATH:-${MODEL_ROOT}/Qwen3-VL-8B-Instruct}"
INTERNVL_PATH="${INTERNVL_PATH:-OpenGVLab/InternVL3_5-8B-HF}"
LLAVA_PATH="${LLAVA_PATH:-llava-hf/llava-1.5-7b-hf}"
PIXELS="${PIXELS:-50176}"
MIN_PATCHES="${MIN_PATCHES:-1}"
MAX_PATCHES="${MAX_PATCHES:-12}"

templates=(canonical image careful visible_only)
mkdir -p "${WORK_DIR_ROOT}"

for template in "${templates[@]}"; do
  work_dir="${WORK_DIR_ROOT}/${template}"
  if [[ "${SKIP_EXISTING}" == "1" && -s "${work_dir}/metrics.json" && -s "${work_dir}/sample_scores.jsonl" ]]; then
    echo "Skipping completed template: ${template}"
    continue
  fi

  if [[ "${template}" == "canonical" && -n "${CANONICAL_RUN_DIR}" ]]; then
    if [[ ! -s "${CANONICAL_RUN_DIR}/probe_scores.jsonl" ]]; then
      echo "Missing canonical probe cache: ${CANONICAL_RUN_DIR}/probe_scores.jsonl" >&2
      exit 2
    fi
    mkdir -p "${work_dir}"
    python -m recap.cli aggregate \
      --scores "${CANONICAL_RUN_DIR}/probe_scores.jsonl" \
      --output "${work_dir}/metrics.json" \
      --samples-output "${work_dir}/sample_scores.jsonl"
    continue
  fi

  common_args=(
    --input "${INPUT}"
    --work-dir "${work_dir}"
    --device cuda
    --device-map auto
    --keep-non-left-right
    --probe-mode recap
    --question-template "${template}"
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

  mkdir -p "${work_dir}"
  CUDA_VISIBLE_DEVICES="${GPU_ID}" TOKENIZERS_PARALLELISM=false "${command[@]}"
done

summary_args=(
  python -m recap.cli prompt-robustness-summary
  --run "canonical=${WORK_DIR_ROOT}/canonical"
  --run "image=${WORK_DIR_ROOT}/image"
  --run "careful=${WORK_DIR_ROOT}/careful"
  --run "visible_only=${WORK_DIR_ROOT}/visible_only"
  --risks confidence,recap_evidence,recap_answer_conditioned,rice_recap_selector
  --output "${WORK_DIR_ROOT}/prompt_robustness.json"
  --csv-output "${WORK_DIR_ROOT}/prompt_robustness.csv"
  --tex-output "${WORK_DIR_ROOT}/prompt_robustness_table.tex"
)
"${summary_args[@]}"

echo "Prompt robustness complete: ${WORK_DIR_ROOT}/prompt_robustness.json"
