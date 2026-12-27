<h1 align="center">TOCF: Teach Once, Compile Forever</h1>

<p align="center">
  <b>English</b> | <a href="./README_zh.md">简体中文</a>
</p>

<p align="center">
  <a href="https://thinkerstar.github.io/TOCF-page/"><img src="https://img.shields.io/badge/Project-Page-blue" alt="Project Page"></a>
  <a href="./LICENSE"><img src="https://img.shields.io/badge/License-MIT-green.svg" alt="License: MIT"></a>
</p>

Official simulation framework for **TOCF** (*Teach Once, Compile Forever: Compiling LLM Supervision of VLA Policies into Guards and Skills*).

> **Scope of this repository:** This repository releases the core **TOCF simulation algorithmic framework** (starting from the hand-written cold-start baseline `lib.v0`), including the three-tier online execution runtime (System 0), sensor-only perception microservice, `dr.v1` decision logging, offline failure clustering, Codex CLI compilation pipeline, 5-Gate Write-Back verifier, 9-group evaluation suite, statistical tests, and report generators.

---

## Overview

Supervising a frozen Vision-Language-Action (VLA) policy with a frontier VLM at every action chunk achieves high recovery accuracy but incurs severe latency and API cost. **TOCF** turns repeated online VLM supervision into deterministic, sub-millisecond local Python **Outcome/Intent Guards** and **Bounded Correction Skills** (1–5 steps, $\le 5\text{ cm}$, $\le 0.35\text{ rad}$), verified through a **5-Gate Write-Back** pipeline before entering a versioned `SkillLibrary`:

1. **Tier 1 (Student VLA):** Frozen $\pi_{0.5}$ proposes action chunks and robot-only FK previews.
2. **Tier 2 (System 0 Local Guards & Skills):** Compiled sensor-only Python Outcome/Intent Guards audit each segment boundary in milliseconds; matched failures trigger bounded local Correction Skills without calling an LLM.
3. **Tier 3 (Sparse Stateful VLM Teacher):** Invoked only on unresolved escalations, persistent uncertainty, or periodic heartbeat intervals, logging structured `dr.v1` decision records for offline compilation.
4. **Offline Compiler & 5-Gate Write-Back:** Clusters teacher-recovered failures from exploration splits, synthesizes candidate guards/skills + unit tests under a strict path whitelist, and enforces five verification gates (Provenance, Unit Tests, Offline Replay FAR/Recall, Online Mini-Val Non-Regression, and Manifest Audit) before promoting a new library version.

---

## Repository Structure

```text
TOCF/
├── algosim/
│   ├── core/              # Three-tier System 0 episode runner (9 groups) & dr.v1 logger
│   ├── guards/            # OutcomeGuard / IntentGuard base classes, aggregator, lib.v0 baseline
│   ├── skills/            # CorrectionSkill base class, versioned SkillLibrary, dynamic loader
│   ├── compiler/          # Failure clustering, offline replay eval, Codex CLI compiler, 5-Gate verifier
│   ├── safety.py          # Unified physical safety & bounded-action filter
│   ├── perception/        # Sensor-only RGB-D perception + Grounding DINO microservice (zero GT)
│   ├── envs/              # Live RoboDojo Isaac Sim RPC adapter, Mock RoboDojo, depth noise model
│   ├── policies/          # OpenPI pi0.5 WebSocket client & deterministic Mock student policy
│   ├── teachers/          # Stateful/stateless OpenAI-compatible VLM teacher, Mock teacher, probe
│   ├── baselines/         # VLA-Corrector latent visual monitor wrapper (Groups G / G+)
│   ├── eval/              # Paired eval matrix, continual write-back, ablations, stats, HTML/LaTeX
│   └── cli.py             # Unified CLI (`tocf` / `algosim`)
├── configs/
│   ├── groups/            # Group definitions (A, B, Bprime, C, D, E, F, G, Gplus)
│   ├── tasks/             # RoboDojo task registry & SHA256-frozen disjoint seed splits
│   ├── teacher/           # Stateful & stateless teacher templates
│   └── compiler/          # Offline Codex CLI compiler & 5-Gate threshold config
├── skill_library/
│   ├── versions/lib.v0/   # Cold-start hand-written baseline (freeze guard + retreat skill)
│   └── candidates/        # Target directory for newly compiled candidate modules
├── scripts/
│   ├── setup_robodojo.sh          # Clone RoboDojo & GPT-as-Policy, apply patch, install env & assets
│   ├── start_robodojo_server.sh   # Launch per-episode RoboDojo Isaac Sim 5.1 RPC server
│   ├── start_pi05_server.sh       # Launch OpenPI pi0.5 policy server
│   ├── start_perception_server.sh # Launch Grounding DINO open-vocabulary perception server
│   └── run_smoke_all.sh           # Zero-GPU / zero-API end-to-end offline verification
├── patches/
│   └── gpt_as_policy_session.patch # Optional step-NPZ/video skip flags for RoboDojo RPC server
├── tests/                 # Core unit & end-to-end framework tests
├── .env.example           # Environment variable template for VLM API credentials
└── pyproject.toml
```

---

## Quick Start: Offline Verification (Zero GPU / Zero API Cost)

You can verify the complete TOCF runtime, 9 experimental groups, Shadow Teacher fidelity evaluation, 5-Gate Write-Back anti-pollution checks, continual learning loop, and HTML/LaTeX reporting on CPU using the built-in Mock RoboDojo simulator:

```bash
git clone https://github.com/ThinkerStar/TOCF.git
cd TOCF

python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# 1. Check environment status
tocf check-env

# 2. Run core unit & end-to-end tests
pytest

# 3. Run full offline smoke pipeline (9 groups + 5-round continual write-back + HTML/LaTeX report)
bash scripts/run_smoke_all.sh
```

Open the generated `logs/smoke_*/report/index.html` to inspect the paired comparison tables, Pareto plot, continual write-back curve, and LaTeX exports.

---

## Full Reproduction on Live RoboDojo (Isaac Sim 5.1)

To reproduce the full TOCF pipeline from `lib.v0` in live **RoboDojo** simulation with a frozen **OpenPI $\pi_{0.5}$** student and an OpenAI-compatible multimodal VLM teacher:

### 1. Install RoboDojo, Assets, and $\pi_{0.5}$ Checkpoint

```bash
# Clones RoboDojo & GPT-as-Policy into third_party/, applies patches/gpt_as_policy_session.patch,
# installs the Isaac Sim 5.1 conda environment, and downloads assets + Pi_05 checkpoint.
# Use `modelscope` instead of `huggingface` if needed.
bash scripts/setup_robodojo.sh huggingface Pi_05
```

### 2. Configure Teacher API Credentials & Offline Compiler

```bash
cp .env.example .env
# Edit .env with your OPENAI_BASE_URL, OPENAI_API_KEY, and OPENAI_MODEL
```

For autonomous offline code compilation (`--codex-cli`), ensure the `codex` CLI is installed and available on your `PATH`.

### 3. Start Local Policy & Perception Microservices

Open two terminals (assign GPU IDs according to your machine):

```bash
# Terminal 1: OpenPI pi0.5 policy server (port 8000)
bash scripts/start_pi05_server.sh "" 8000 1

# Terminal 2: Open-vocabulary Grounding DINO RGB perception server (port 8090)
bash scripts/start_perception_server.sh 8090 2
```

Export the perception endpoint in your experiment terminal:

```bash
export ALGOSIM_PERCEPTION_URL="http://127.0.0.1:8090/detect"
```

### 4. Run Exploration, Offline Compilation, and Held-Out Evaluation

All splits in `configs/tasks/seeds.json` are strictly disjoint (`exp_train`, `exp_val`, `eval`, `canonical_5`). Never touch `eval` during exploration or compilation.

```bash
TASKS="put_bottles_into_dustbin,classify_objects,cover_blocks,general_pickup"

# Step 1: Explore on exp_train and exp_val with Teacher B to collect dr.v1 logs
tocf eval-matrix \
  --tasks "$TASKS" --groups B --split exp_train --seeds 15 \
  --backend robodojo --teacher relay --spawn-server --gpu 0 --no-shadow --resume \
  --out logs/explore_train

tocf eval-matrix \
  --tasks "$TASKS" --groups B --split exp_val --seeds 6 \
  --backend robodojo --teacher relay --spawn-server --gpu 0 --no-shadow --resume \
  --out logs/explore_val

# Step 2: Offline compile dr.v1 failures into executable guards/skills via 5-Gate Write-Back (lib.v0 -> lib.v1)
tocf compile \
  --records logs/explore_train \
  --val-records logs/explore_val \
  --prev-lib lib.v0 --target-lib lib.v1 \
  --codex-cli

# (Optional) Multi-round continual write-back + ungated pollution ablation
tocf continual \
  --tasks "$TASKS" --rounds 4 --explore-per-round 4 --eval-seeds 15 \
  --val-records logs/explore_val \
  --backend robodojo --teacher relay --codex-cli --spawn-server --gpu 0 --resume \
  --out logs/continual

# Step 3: Evaluate all groups on frozen held-out `eval` seeds
tocf eval-matrix \
  --tasks "$TASKS" --groups A,C,D,E,F,G,Gplus,B --split eval --seeds 15 \
  --lib lib.v1 --backend robodojo --teacher relay --spawn-server --gpu 0 --resume \
  --out logs/eval_main

# Step 4: Generate HTML viewer, figures, and LaTeX tables
tocf report \
  --manifest logs/eval_main/run_manifest.json \
  --continual logs/continual/continual_results.json \
  --out logs/report
```

---

## Key Fairness & Safety Invariants

- **Zero Simulator Ground-Truth Leakage:** `SimObservation` and `GuardInput` expose only multi-view RGB, RealSense-noised depth, 14-DoF proprioception, robot-only FK preview, and sensor perception outputs. Native `success`/`score` are backfilled strictly post-episode via `DecisionRecordWriter.finalize()`.
- **Unified Bounded Action Filter:** All corrective edits (both local skills and VLM teacher edits) pass through `algosim/safety.py` enforcing $1\text{–}5$ steps, $\le 5\text{ cm}$ translation, $\le 0.35\text{ rad}$ rotation, and dual-arm separation.
- **Channel Fault Isolation:** API timeouts/rate limits after retries are logged as `channel_fault` (`valid_for_success_rate=false`) and excluded from robot policy failure rates.
- **Compiler Write Whitelist:** Offline `codex exec` runs are audited against a strict write whitelist (`skill_library/candidates/` and `tests/generated/` only).

---

## Acknowledgements

This framework builds on and interfaces with the following open-source projects:
- [RoboDojo](https://github.com/RoboDojo-Benchmark/RoboDojo) (MIT License) — Isaac Sim 5.1 bimanual manipulation benchmark.
- [GPT-as-Policy](https://github.com/anonymous-report-421/GPT-as-Policy) (MIT License) — RoboDojo RPC server and hybrid rollout protocol.
- [OpenPI](https://github.com/Physical-Intelligence/openpi) — $\pi_{0.5}$ student VLA policy server.
- [Grounding DINO](https://github.com/IDEA-Research/GroundingDINO) — open-vocabulary RGB detector.

---

## Citation

```bibtex
@article{tocf2026,
  title   = {Teach Once, Compile Forever: Compiling LLM Supervision of VLA Policies into Guards and Skills},
  author  = {TOCF Authors},
  journal = {IEEE Robotics and Automation Letters (RA-L)},
  year    = {2026}
}
```

## License

Released under the [MIT License](LICENSE).
