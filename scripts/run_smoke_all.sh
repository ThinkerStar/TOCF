#!/usr/bin/env bash
# End-to-end offline verification of all 9 groups, Shadow Teacher, 5-round Continual Write-Back,
# Ungated Pollution Ablation, Statistical Tests, LaTeX Tables, Plots, and HTML Viewer (zero GPU/API cost).
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_ROOT="${ROOT_DIR}/logs/smoke_$(date +%Y%m%d_%H%M%S)"

if [[ -x "${ROOT_DIR}/.venv/bin/tocf" ]]; then
  CLI=("${ROOT_DIR}/.venv/bin/tocf")
elif [[ -x "${ROOT_DIR}/.venv/bin/algosim" ]]; then
  CLI=("${ROOT_DIR}/.venv/bin/algosim")
elif command -v tocf >/dev/null 2>&1; then
  CLI=(tocf)
elif command -v algosim >/dev/null 2>&1; then
  CLI=(algosim)
else
  export PYTHONPATH="${ROOT_DIR}:${PYTHONPATH:-}"
  CLI=(python3 -m algosim.cli)
fi

echo "=== [1/4] Environment Check ==="
"${CLI[@]}" check-env

echo "=== [2/4] Running 9-Group Paired Eval Matrix (Mock RoboDojo, Shadow Teacher ON) ==="
"${CLI[@]}" eval-matrix \
  --tasks put_bottles_into_dustbin,classify_objects,cover_blocks,general_pickup \
  --groups A,B,Bprime,C,D,E,F,G,Gplus \
  --split eval \
  --seeds 6 \
  --backend mock \
  --teacher mock \
  --out "${OUT_ROOT}/matrix"

echo "=== [3/4] Running 5-Round Continual Write-Back + Ungated Pollution Ablation ==="
"${CLI[@]}" continual \
  --tasks put_bottles_into_dustbin,classify_objects,cover_blocks,general_pickup \
  --rounds 5 \
  --explore-per-round 4 \
  --eval-seeds 6 \
  --backend mock \
  --teacher mock \
  --no-images \
  --out "${OUT_ROOT}/continual"

echo "=== [4/4] Generating HTML Dashboard, Figures, and LaTeX Tables ==="
"${CLI[@]}" report \
  --manifest "${OUT_ROOT}/matrix/run_manifest.json" \
  --continual "${OUT_ROOT}/continual/continual_results.json" \
  --out "${OUT_ROOT}/report"

echo "=== DONE! Inspect: ${OUT_ROOT}/report/index.html ==="
