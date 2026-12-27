<h1 align="center">TOCF：一次教导，永久编译（Teach Once, Compile Forever）</h1>

<p align="center">
  <a href="./README.md">English</a> | <b>简体中文</b>
</p>

<p align="center">
  <a href="https://thinkerstar.github.io/TOCF-page/"><img src="https://img.shields.io/badge/Project-Page-blue" alt="Project Page"></a>
  <a href="./LICENSE"><img src="https://img.shields.io/badge/License-MIT-green.svg" alt="License: MIT"></a>
</p>

**TOCF**（*Teach Once, Compile Forever: Compiling LLM Supervision of VLA Policies into Guards and Skills*）官方仿真算法框架。

> **开源范围说明：** 本仓库发布 **TOCF 核心仿真算法框架**（从冷启动手写基线 `lib.v0` 出发），包含三层在线执行闭环（System 0）、纯传感器开放词表感知微服务、`dr.v1` 决策日志、离线失败聚类、Codex CLI 离线编译流水线、五重门控写回验证（5-Gate Write-Back）、9 组对照评测、统计检验与报告生成工具。

---

## 算法概览

使用前沿视觉语言模型（VLM）对冻结的 VLA 策略逐动作块监督虽然恢复率高，但会带来极高的延迟与 API 成本。**TOCF** 将重复的在线 VLM 监督离线“编译”为确定性、毫秒级的本地 Python **结果/意图守卫（Outcome/Intent Guards）**与**有界修正技能（Bounded Correction Skills**，1–5 步、平移 $\le 5\text{ cm}$、旋转 $\le 0.35\text{ rad}$），并经由**五重门控写回（5-Gate Write-Back）**验证后合入版本化技能库 `SkillLibrary`：

1. **Tier 1（学生 VLA 策略）：** 冻结的 $\pi_{0.5}$ 提出动作块及仅基于机器人本体的正向运动学（FK）预览轨迹。
2. **Tier 2（System 0 本地守卫与技能）：** 编译后的纯传感器 Python Outcome/Intent 守卫在毫秒内审计每个执行段边界；命中已知失败模式时直接触发本地有界修正技能，无需调用大模型。
3. **Tier 3（稀疏有状态 VLM 老师）：** 仅在未解决异常升级、持续不确定或周期性心跳检查时调用，并记录结构化 `dr.v1` 决策日志供离线编译。
4. **离线编译与五门控写回：** 对探索集上老师成功挽救的失败案例聚类，在严格路径白名单约束下自动合成候选守卫/技能与单元测试，依次通过五道关卡（溯源门、单元测试门、离线回放误报/召回门、在线小验证无退化门、Manifest 审计门）后才升级技能库版本。

---

## 目录结构

```text
TOCF/
├── algosim/
│   ├── core/              # 三层 System 0 执行主循环（支持 9 组对照）与 dr.v1 日志记录器
│   ├── guards/            # OutcomeGuard / IntentGuard 基类、聚合器、lib.v0 基线守卫
│   ├── skills/            # CorrectionSkill 基类、版本化技能库 SkillLibrary、动态加载器
│   ├── compiler/          # 失败聚类、离线回放评测、Codex CLI 编译器、五门控写回验证
│   ├── safety.py          # 统一物理有界安全过滤器
│   ├── perception/        # 纯传感器 RGB-D 感知 + Grounding DINO 微服务（零仿真真值）
│   ├── envs/              # 真实 RoboDojo Isaac Sim RPC 适配器、Mock RoboDojo、深度噪声模型
│   ├── policies/          # OpenPI pi0.5 WebSocket 客户端与离线 Mock 学生策略
│   ├── teachers/          # 有状态/无状态 OpenAI 兼容 VLM 老师、Mock 老师、模型一致性探针
│   ├── baselines/         # VLA-Corrector 隐视觉监控基线（G / G+ 组）
│   ├── eval/              # 批量配对评测矩阵、持续学习、消融实验、统计检验与 HTML/LaTeX 导出
│   └── cli.py             # 统一命令行入口（`tocf` / `algosim`）
├── configs/
│   ├── groups/            # 9 个实验组配置（A, B, Bprime, C, D, E, F, G, Gplus）
│   ├── tasks/             # RoboDojo 任务注册表与带 SHA256 校验的严格不相交种子划分
│   ├── teacher/           # 有状态与无状态老师配置模板
│   └── compiler/          # 离线 Codex CLI 编译器与五门控阈值配置
├── skill_library/
│   ├── versions/lib.v0/   # 冷启动手写基线（卡死检测守卫 + 后退重观察技能）
│   └── candidates/        # 离线编译候选模块隔离输出目录
├── scripts/
│   ├── setup_robodojo.sh          # 一键克隆 RoboDojo 与 GPT-as-Policy、应用补丁、安装环境与资产
│   ├── start_robodojo_server.sh   # 启动单回合隔离的 RoboDojo Isaac Sim 5.1 RPC 服务
│   ├── start_pi05_server.sh       # 启动 OpenPI pi0.5 策略推理服务
│   ├── start_perception_server.sh # 启动 Grounding DINO 开放词表 RGB 感知服务
│   └── run_smoke_all.sh           # 零 GPU / 零 API 费用的全流程离线验证脚本
├── patches/
│   └── gpt_as_policy_session.patch # RoboDojo RPC 服务可选跳过每步 npz/视频写盘补丁
├── tests/                 # 核心算法单元测试与端到端回归测试
├── .env.example           # VLM API 环境变量配置模板
└── pyproject.toml
```

---

## 快速上手：离线全流程验证（零 GPU / 零 API 费用）

使用内置的 Mock RoboDojo 仿真器，在普通 CPU 上即可完整验证 TOCF 执行闭环、9 组对照、影子老师保真度评测、五门控防污染写回、持续学习曲线以及 HTML/LaTeX 报告生成：

```bash
git clone https://github.com/ThinkerStar/TOCF.git
cd TOCF

python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# 1. 检查当前环境就绪状态
tocf check-env

# 2. 运行全部核心单元测试与端到端测试
pytest

# 3. 一键跑通 9 组对照 + 5 轮持续学习（含无门控污染对照）+ HTML/LaTeX 报告
bash scripts/run_smoke_all.sh
```

运行结束后打开 `logs/smoke_*/report/index.html`，即可查看配对主表、帕累托前沿图、持续学习对比曲线与 LaTeX 表格。

---

## 真实仿真复现：RoboDojo（Isaac Sim 5.1）从零复现

在真实 **RoboDojo** 仿真环境中，接入冻结的 **OpenPI $\pi_{0.5}$** 学生策略与任意 OpenAI 兼容多模态 VLM 老师，从 `lib.v0` 完整复现 TOCF 流程：

### 1. 安装 RoboDojo 仿真环境、资产与 $\pi_{0.5}$ 权重

```bash
# 自动克隆 RoboDojo 与 GPT-as-Policy 到 third_party/，应用 patches/gpt_as_policy_session.patch，
# 安装 Isaac Sim 5.1 conda 环境并下载仿真资产与 Pi_05 检查点。
# 国内网络可将 huggingface 替换为 modelscope。
bash scripts/setup_robodojo.sh huggingface Pi_05
```

### 2. 配置大模型 API 与离线编译器

```bash
cp .env.example .env
# 编辑 .env，填入 OPENAI_BASE_URL、OPENAI_API_KEY 与 OPENAI_MODEL
```

如需运行自主离线代码编译（`--codex-cli`），请确保已安装 `codex` CLI 并加入 `PATH`。

### 3. 启动本地策略服务与感知微服务

在两个终端中分别启动常驻服务（请根据机器情况调整 GPU 编号）：

```bash
# 终端 1：启动 OpenPI pi0.5 策略服务（端口 8000）
bash scripts/start_pi05_server.sh "" 8000 1

# 终端 2：启动 Grounding DINO 开放词表 RGB 感知服务（端口 8090）
bash scripts/start_perception_server.sh 8090 2
```

在执行实验的终端中配置感知服务地址：

```bash
export ALGOSIM_PERCEPTION_URL="http://127.0.0.1:8090/detect"
```

### 4. 探索采集、离线编译与留出集评测

`configs/tasks/seeds.json` 中的数据划分严格不相交（`exp_train`、`exp_val`、`eval`、`canonical_5`），探索与编译阶段严禁触碰 `eval`。

```bash
TASKS="put_bottles_into_dustbin,classify_objects,cover_blocks,general_pickup"

# 第 1 步：用 Teacher B 在 exp_train 与 exp_val 上探索并采集 dr.v1 决策日志
tocf eval-matrix \
  --tasks "$TASKS" --groups B --split exp_train --seeds 15 \
  --backend robodojo --teacher relay --spawn-server --gpu 0 --no-shadow --resume \
  --out logs/explore_train

tocf eval-matrix \
  --tasks "$TASKS" --groups B --split exp_val --seeds 6 \
  --backend robodojo --teacher relay --spawn-server --gpu 0 --no-shadow --resume \
  --out logs/explore_val

# 第 2 步：离线编译 dr.v1 失败簇并通过五门控写回生成新版技能库（lib.v0 -> lib.v1）
tocf compile \
  --records logs/explore_train \
  --val-records logs/explore_val \
  --prev-lib lib.v0 --target-lib lib.v1 \
  --codex-cli

# （可选）多轮持续写回与无门控污染消融
tocf continual \
  --tasks "$TASKS" --rounds 4 --explore-per-round 4 --eval-seeds 15 \
  --val-records logs/explore_val \
  --backend robodojo --teacher relay --codex-cli --spawn-server --gpu 0 --resume \
  --out logs/continual

# 第 3 步：在冻结的留出测试集 `eval` 上配对评测各实验组
tocf eval-matrix \
  --tasks "$TASKS" --groups A,C,D,E,F,G,Gplus,B --split eval --seeds 15 \
  --lib lib.v1 --backend robodojo --teacher relay --spawn-server --gpu 0 --resume \
  --out logs/eval_main

# 第 4 步：一键生成 HTML 复盘面板、论文图表与 LaTeX 表格
tocf report \
  --manifest logs/eval_main/run_manifest.json \
  --continual logs/continual/continual_results.json \
  --out logs/report
```

---

## 核心公平性与安全约束

- **严格零仿真真值泄漏：** `SimObservation` 与 `GuardInput` 仅包含多视角 RGB、加 RealSense 噪声/空洞的深度、14 维本体状态、仅机器人正向运动学预览及传感器感知结果；任务原生 `success`/`score` 仅在回合结束后通过 `DecisionRecordWriter.finalize()` 离线回填。
- **统一物理有界安全过滤：** 所有修正动作（无论是本地技能还是 VLM 老师纠偏）均经过 `algosim/safety.py` 统一裁剪，强制满足 $1\text{–}5$ 步、单步平移 $\le 5\text{ cm}$、旋转 $\le 0.35\text{ rad}$ 与双臂防碰撞间距约束。
- **通道故障隔离：** 接口重试后仍超时或限流的回合记为 `channel_fault`（`valid_for_success_rate=false`），绝不混入机器人策略失败率统计。
- **编译器路径白名单：** 离线 `codex exec` 编译结束后强制执行修改路径白名单审计（仅允许写入 `skill_library/candidates/` 与 `tests/generated/`）。

---

## 致谢

本框架基于并适配了以下开源项目：
- [RoboDojo](https://github.com/RoboDojo-Benchmark/RoboDojo)（MIT 协议）—— Isaac Sim 5.1 双臂操作仿真基准。
- [GPT-as-Policy](https://github.com/anonymous-report-421/GPT-as-Policy)（MIT 协议）—— RoboDojo RPC 服务端与混合执行协议。
- [OpenPI](https://github.com/Physical-Intelligence/openpi) —— $\pi_{0.5}$ 学生 VLA 策略推理服务。
- [Grounding DINO](https://github.com/IDEA-Research/GroundingDINO) —— 开放词表 RGB 目标检测模型。

---

## 引用

```bibtex
@article{tocf2026,
  title   = {Teach Once, Compile Forever: Compiling LLM Supervision of VLA Policies into Guards and Skills},
  author  = {TOCF Authors},
  journal = {IEEE Robotics and Automation Letters (RA-L)},
  year    = {2026}
}
```

## 开源协议

本项目基于 [MIT License](LICENSE) 开源。
