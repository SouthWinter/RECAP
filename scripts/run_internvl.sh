#!/usr/bin/env bash
set -euo pipefail

MODEL_PATH="${MODEL_PATH:-OpenGVLab/InternVL3_5-8B-HF}"
MODEL_TAG="${MODEL_TAG:-internvl3_5_8b_hf}"
INTERNVL_DTYPE="${INTERNVL_DTYPE:-bfloat16}"
COCO_ROOT="${COCO_ROOT:-data/coco2017}"
WHATSUP_ROOT="${WHATSUP_ROOT:-data/whatsup}"
WHATSUP_DATASET="${WHATSUP_DATASET:-all_controlled}"
WHATSUP_TAG="${WHATSUP_TAG:-${WHATSUP_DATASET}}"
if [[ "${WHATSUP_TAG}" == "all_controlled" ]]; then
  WHATSUP_TAG="controlled"
fi
WHATSUP_OUTPUT="data/rice_whatsup_${WHATSUP_TAG}_other_relations.jsonl"
WHATSUP_RUN_DIR="runs/rice_v5/${MODEL_TAG}_whatsup_${WHATSUP_TAG}_other_relations"
GSRBENCH_ROOT="${GSRBENCH_ROOT:-${WHATSUP_ROOT}}"
GSRBENCH_GQA_ROOT="${GSRBENCH_GQA_ROOT:-}"
GPU_ID="${GPU_ID:-0}"

RELATION_FAMILIES="${RELATION_FAMILIES:-left_right,vertical,topology,depth}"
PROBE_MODE="${PROBE_MODE:-recap}"
RUN_VSR="${RUN_VSR:-1}"
RUN_WHATSUP="${RUN_WHATSUP:-1}"
RUN_GSRBENCH="${RUN_GSRBENCH:-0}"
WHATSUP_DOWNLOAD="${WHATSUP_DOWNLOAD:-0}"
GSRBENCH_DOWNLOAD="${GSRBENCH_DOWNLOAD:-0}"
LIMIT="${LIMIT:-}"
MIN_PATCHES="${MIN_PATCHES:-1}"
MAX_PATCHES="${MAX_PATCHES:-12}"
TRUST_REMOTE_CODE="${TRUST_REMOTE_CODE:-0}"
LOW_CPU_MEM_USAGE="${LOW_CPU_MEM_USAGE:-0}"
ATTN_IMPLEMENTATION="${ATTN_IMPLEMENTATION:-}"

run_recap() {
  local input_path="$1"
  local work_dir="$2"
  local -a pilot_args=(
    python -u -m recap.cli run-internvl-direct
    --input "${input_path}"
    --work-dir "${work_dir}"
    --pretrained "${MODEL_PATH}"
    --device cuda
    --device-map auto
    --dtype "${INTERNVL_DTYPE}"
    --min-patches "${MIN_PATCHES}"
    --max-patches "${MAX_PATCHES}"
    --keep-non-left-right
    --probe-mode "${PROBE_MODE}"
  )
  if [[ "${TRUST_REMOTE_CODE}" == "1" ]]; then
    pilot_args+=(--trust-remote-code)
  fi
  if [[ "${LOW_CPU_MEM_USAGE}" == "1" ]]; then
    pilot_args+=(--low-cpu-mem-usage)
  fi
if [[ -n "${ATTN_IMPLEMENTATION}" ]]; then
  pilot_args+=(--attn-implementation "${ATTN_IMPLEMENTATION}")
fi
  if [[ -n "${LIMIT}" ]]; then
    pilot_args+=(--limit "${LIMIT}")
  fi
  CUDA_VISIBLE_DEVICES="${GPU_ID}" TOKENIZERS_PARALLELISM=false "${pilot_args[@]}"
}

run_compact_metrics() {
  local input_path="$1"
  local output_path="$2"
  local -a compact_args=(
    python -m recap.cli compact-metrics
    --input "${input_path}"
    --output "${output_path}"
  )
  if [[ "${INCLUDE_BY_FAMILY:-0}" == "1" ]]; then
    compact_args+=(--include-by-family)
  fi
  if [[ "${INCLUDE_BY_RELATION:-0}" == "1" ]]; then
    compact_args+=(--include-by-relation)
  fi
  local compact_risks="${COMPACT_RISKS:-}"
  if [[ -z "${compact_risks}" && "${PROBE_MODE}" == "recap_vcd" ]]; then
    compact_risks="confidence,vcd_visual_contrast,vcd_selector,recap_evidence,rice_recap_selector"
  fi
  if [[ -z "${compact_risks}" && "${PROBE_MODE}" == "constraint_aware" ]]; then
    compact_risks="confidence,constraint_bidirectional,constraint_bidirectional_flip,constraint_combined,constraint_combined_flip"
  fi
  if [[ -n "${compact_risks}" ]]; then
    compact_args+=(--risks "${compact_risks}")
  fi
  "${compact_args[@]}"
}

mkdir -p data runs/rice_v5

if [[ "${RUN_VSR}" == "1" ]]; then
  python -m recap.cli prepare-vsr \
    --dataset-path random \
    --split test \
    --coco-root "${COCO_ROOT}" \
    --image-dir data/vsr_random_images \
    --relation-families "${RELATION_FAMILIES}" \
    --output data/rice_vsr_random_test_other_relations.jsonl

  python -m recap.cli validate-images \
    --input data/rice_vsr_random_test_other_relations.jsonl \
    --keep-non-left-right \
    --probe-mode "${PROBE_MODE}"

  python -m recap.cli audit-data \
    --input data/rice_vsr_random_test_other_relations.jsonl \
    --output data/rice_vsr_random_test_other_relations_audit.json

  run_recap \
    data/rice_vsr_random_test_other_relations.jsonl \
    "runs/rice_v5/${MODEL_TAG}_vsr_other_relations"

  run_compact_metrics \
    "runs/rice_v5/${MODEL_TAG}_vsr_other_relations/metrics.json" \
    "runs/rice_v5/${MODEL_TAG}_vsr_other_relations/metrics_compact.json"
fi

if [[ "${RUN_WHATSUP}" == "1" ]]; then
  if [[ "${WHATSUP_DOWNLOAD}" == "1" ]]; then
    python -m recap.cli prepare-whatsup \
      --dataset "${WHATSUP_DATASET}" \
      --root-dir "${WHATSUP_ROOT}" \
      --relation-families "${RELATION_FAMILIES}" \
      --output "${WHATSUP_OUTPUT}" \
      --download
  else
    python -m recap.cli prepare-whatsup \
      --dataset "${WHATSUP_DATASET}" \
      --root-dir "${WHATSUP_ROOT}" \
      --relation-families "${RELATION_FAMILIES}" \
      --output "${WHATSUP_OUTPUT}"
  fi

  python -m recap.cli validate-images \
    --input "${WHATSUP_OUTPUT}" \
    --keep-non-left-right \
    --probe-mode "${PROBE_MODE}"

  python -m recap.cli audit-data \
    --input "${WHATSUP_OUTPUT}" \
    --output "data/rice_whatsup_${WHATSUP_TAG}_other_relations_audit.json"

  run_recap \
    "${WHATSUP_OUTPUT}" \
    "${WHATSUP_RUN_DIR}"

  run_compact_metrics \
    "${WHATSUP_RUN_DIR}/metrics.json" \
    "${WHATSUP_RUN_DIR}/metrics_compact.json"

fi

if [[ "${RUN_GSRBENCH}" == "1" ]]; then
  gsr_args=(
    python -m recap.cli prepare-gsrbench
    --dataset external_two_object
    --root-dir "${GSRBENCH_ROOT}"
    --coco-root "${COCO_ROOT}"
    --relation-families "${RELATION_FAMILIES}"
    --output data/recap_gsrbench_external_two_object.jsonl
  )
  if [[ "${GSRBENCH_DOWNLOAD}" == "1" ]]; then
    gsr_args+=(--download)
  fi
  if [[ -n "${GSRBENCH_GQA_ROOT}" ]]; then
    gsr_args+=(--gqa-root "${GSRBENCH_GQA_ROOT}")
  fi
  "${gsr_args[@]}"

  python -m recap.cli validate-images \
    --input data/recap_gsrbench_external_two_object.jsonl \
    --keep-non-left-right \
    --probe-mode "${PROBE_MODE}"

  python -m recap.cli audit-data \
    --input data/recap_gsrbench_external_two_object.jsonl \
    --output data/recap_gsrbench_external_two_object_audit.json

  run_recap \
    data/recap_gsrbench_external_two_object.jsonl \
    "runs/rice_v5/${MODEL_TAG}_gsrbench_external_two_object"

  run_compact_metrics \
    "runs/rice_v5/${MODEL_TAG}_gsrbench_external_two_object/metrics.json" \
    "runs/rice_v5/${MODEL_TAG}_gsrbench_external_two_object/metrics_compact.json"
fi
