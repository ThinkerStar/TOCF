#!/usr/bin/env bash
# Launch live RoboDojo Isaac Sim 5.1 RPC server (one episode per server process for zero VRAM leaks)
# Usage: bash scripts/start_robodojo_server.sh [task] [port=19113] [eval_seed=0] [gpu_id=0] [output_dir]
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TASK="${1:-put_bottles_into_dustbin}"
PORT="${2:-19113}"
EVAL_SEED="${3:-0}"
GPU_ID="${4:-0}"
OUT_DIR="${5:-${ROOT_DIR}/logs/robodojo_server/${TASK}_p${PORT}}"

CONDA_PY="${ROBODOJO_PYTHON:-}"
if [[ -z "${CONDA_PY}" ]]; then
  for cand in "${HOME}/miniconda3/envs/RoboDojo/bin/python" "${HOME}/anaconda3/envs/RoboDojo/bin/python"; do
    if [[ -x "${cand}" ]]; then
      CONDA_PY="${cand}"
      break
    fi
  done
fi
if [[ -z "${CONDA_PY}" || ! -x "${CONDA_PY}" ]]; then
  echo "[ERROR] RoboDojo conda python not found. Run scripts/setup_robodojo.sh or set ROBODOJO_PYTHON."
  exit 1
fi

mkdir -p "${OUT_DIR}"
export CUDA_VISIBLE_DEVICES="${GPU_ID}"
export OMNI_KIT_ACCEPT_EULA=YES
export ACCEPT_EULA=Y
export PYTHONUNBUFFERED=1
export PYTHONPATH="${ROOT_DIR}/third_party/RoboDojo:${ROOT_DIR}/third_party/RoboDojo/XPolicyLab:${ROOT_DIR}/third_party/GPT-as-Policy:${PYTHONPATH:-}"

cd "${ROOT_DIR}/third_party/RoboDojo"
exec "${CONDA_PY}" -m hybrid_rollout.robodojo.robodojo_server.server \
  --task "${TASK}" \
  --output "${OUT_DIR}" \
  --port "${PORT}" \
  --eval-seed "${EVAL_SEED}"
