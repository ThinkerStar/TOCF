#!/usr/bin/env bash
# One-command setup for live RoboDojo (Isaac Sim 5.1 + Assets + Checkpoint) and GPT-as-Policy RPC server.
# Run only when you are ready to download ~40-60 GB of Isaac Sim + RoboDojo USD assets.
# Usage: bash scripts/setup_robodojo.sh [huggingface|modelscope] [Pi_05|Pi_0|...]
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
THIRD_PARTY="${ROOT_DIR}/third_party"
ROBODOJO_DIR="${THIRD_PARTY}/RoboDojo"
GAP_DIR="${THIRD_PARTY}/GPT-as-Policy"
CKPT_SOURCE="${1:-huggingface}"
CKPT_POLICY="${2:-Pi_05}"

for conda_sh in "${HOME}/miniconda3/etc/profile.d/conda.sh" "${HOME}/anaconda3/etc/profile.d/conda.sh"; do
  if [[ -f "${conda_sh}" ]]; then
    # shellcheck disable=SC1090
    source "${conda_sh}"
    break
  fi
done

echo "=== [1/5] Checking git, git-lfs & conda ==="
command -v git >/dev/null 2>&1 || { echo "Please install git first."; exit 1; }
command -v git-lfs >/dev/null 2>&1 || { echo "Please install git-lfs first: sudo apt-get install -y git-lfs && git lfs install"; exit 1; }
command -v conda >/dev/null 2>&1 || { echo "conda not found in PATH (try: source ~/miniconda3/etc/profile.d/conda.sh)"; exit 1; }

echo "=== [2/5] Cloning upstream RoboDojo & GPT-as-Policy into third_party/ ==="
mkdir -p "${THIRD_PARTY}"
if [[ ! -d "${ROBODOJO_DIR}/.git" ]]; then
  git clone --depth 1 https://github.com/RoboDojo-Benchmark/RoboDojo.git "${ROBODOJO_DIR}"
fi
if [[ ! -d "${GAP_DIR}/.git" ]]; then
  git clone --depth 1 https://github.com/anonymous-report-421/GPT-as-Policy.git "${GAP_DIR}"
fi

PATCH_FILE="${ROOT_DIR}/patches/gpt_as_policy_session.patch"
if [[ -f "${PATCH_FILE}" ]]; then
  if git -C "${GAP_DIR}" apply --check "${PATCH_FILE}" 2>/dev/null; then
    echo "Applying patches/gpt_as_policy_session.patch..."
    git -C "${GAP_DIR}" apply "${PATCH_FILE}"
  else
    echo "patches/gpt_as_policy_session.patch already applied (or skipped)."
  fi
fi

echo "=== [3/5] Installing RoboDojo + Isaac Sim 5.1 conda environment ==="
cd "${ROBODOJO_DIR}"
bash scripts/install.sh -i

echo "=== [4/5] Downloading RoboDojo Assets (Robots, Object, Material, Eval_Layout) ==="
bash scripts/init_assets.sh

echo "=== [5/5] Downloading RoboDojo policy checkpoint (${CKPT_SOURCE} / ${CKPT_POLICY}) ==="
bash scripts/RoboDojo/download_ckpt.sh "${CKPT_SOURCE}" "${CKPT_POLICY}"

echo "=== Setup complete! Verify with: tocf check-env ==="
