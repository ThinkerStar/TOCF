#!/usr/bin/env bash
# Launch Open-Vocabulary RGB Perception Microservice (Grounding DINO Tiny)
# Usage: bash scripts/start_perception_server.sh [port=8090] [gpu_id=0] [model_id]
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PORT="${1:-8090}"
GPU_ID="${2:-0}"
MODEL_ID="${3:-IDEA-Research/grounding-dino-tiny}"

PY_BIN="${ROBODOJO_PYTHON:-}"
if [[ -z "${PY_BIN}" ]]; then
  for cand in "${HOME}/miniconda3/envs/RoboDojo/bin/python" "${HOME}/anaconda3/envs/RoboDojo/bin/python" "$(command -v python3 || true)"; do
    if [[ -n "${cand}" && -x "${cand}" ]]; then
      PY_BIN="${cand}"
      break
    fi
  done
fi
if [[ -z "${PY_BIN}" || ! -x "${PY_BIN}" ]]; then
  echo "[ERROR] Python interpreter not found. Set ROBODOJO_PYTHON or activate your environment."
  exit 1
fi

export CUDA_VISIBLE_DEVICES="${GPU_ID}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-0}"
export PYTHONPATH="${ROOT_DIR}:${PYTHONPATH:-}"

exec "${PY_BIN}" -m algosim.perception.server \
  --host 127.0.0.1 \
  --port "${PORT}" \
  --model "${MODEL_ID}" \
  --device cuda:0
