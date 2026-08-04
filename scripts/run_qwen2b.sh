#!/usr/bin/env bash
set -euo pipefail

export QWEN_MODEL_SIZE="${QWEN_MODEL_SIZE:-2B}"
export MODEL_TAG="${MODEL_TAG:-qwen3_2b_recap}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec bash "${SCRIPT_DIR}/run_qwen.sh"
