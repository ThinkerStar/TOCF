#!/usr/bin/env bash
# Launch OpenPI pi0.5 policy server for RoboDojo on GPU 2 (port 8000)
# Usage: bash scripts/start_pi05_server.sh [checkpoint_dir] [port=8000] [gpu_id=2] [config_name]
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OPENPI_DIR="${ROOT_DIR}/third_party/RoboDojo/XPolicyLab/policy/Pi_05/openpi"
DEFAULT_CKPT="${ROOT_DIR}/third_party/RoboDojo/XPolicyLab/policy/Pi_05/checkpoints/RoboDojo-sim-arx_x5-joint-0/59999"

CKPT_DIR="${1:-${DEFAULT_CKPT}}"
PORT="${2:-8000}"
GPU_ID="${3:-2}"
CONFIG_NAME="${4:-pi05_base_aloha_full_sim_arx-x5_seed_0}"

if [[ -z "${CKPT_DIR}" || ! -d "${CKPT_DIR}" ]]; then
  echo "Usage: bash scripts/start_pi05_server.sh <checkpoint_dir> [port=8000] [gpu_id=2] [config_name]"
  echo "[ERROR] Default checkpoint 59999 not found under XPolicyLab/policy/Pi_05/checkpoints yet."
  exit 1
fi

export CUDA_VISIBLE_DEVICES="${GPU_ID}"
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.80
cd "${OPENPI_DIR}"
exec .venv/bin/python scripts/serve_policy.py \
  --port "${PORT}" \
  policy:checkpoint \
  --policy.config="${CONFIG_NAME}" \
  --policy.dir="${CKPT_DIR}"
