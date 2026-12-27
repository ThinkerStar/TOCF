"""Core dataclasses shared across envs, policies, guards, skills, teachers, and dr.v1 records.

Designed for 100% semantic compatibility across simulation and real-robot embodiments.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Optional, Sequence
import numpy as np


ARMS = ("left", "right")
CAMERAS = ("cam_high", "cam_left_wrist", "cam_right_wrist")


@dataclass
class SimObservation:
    """Sensor-only observation at a segment boundary (ZERO simulator ground truth)."""

    step_id: int
    remaining_steps: int
    instruction: str
    states: np.ndarray                                # (14,) float32 [L6, Lg, R6, Rg]
    eef_positions: np.ndarray                         # (2, 3) float32 [left, right]
    eef_quaternions_wxyz: np.ndarray                  # (2, 4) float32 [left, right]
    images: dict[str, np.ndarray]                     # key -> (H, W, 3) uint8 RGB
    depths: dict[str, np.ndarray] = field(default_factory=dict)  # optional noisy depth (H, W) float32 meters
    depth_missing_ratio: dict[str, float] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def eef_dict(self) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for i, arm in enumerate(ARMS):
            out[arm] = {
                "position": self.eef_positions[i].astype(float).tolist(),
                "quaternion_wxyz": self.eef_quaternions_wxyz[i].astype(float).tolist(),
                "gripper_opening": float(self.states[i * 7 + 6]),
                "frame": "environment_origin",
                "eef_link": "link6",
            }
        return out

    def gripper_dict(self) -> dict[str, float]:
        return {
            "left": float(self.states[6]),
            "right": float(self.states[13]),
        }


@dataclass
class ActionProposal:
    """Student pi0.5 50x14 chunk proposal + robot-only FK preview."""

    proposal_id: str
    actions: np.ndarray                               # (50, 14) float32
    fk_trajectory: dict[str, np.ndarray]              # {"left": (50, 7), "right": (50, 7)} [x,y,z,qw,qx,qy,qz]
    inference_s: float = 0.0
    uncertainty_std_m: float = 0.0                    # populated when N>1 stochastic rollouts (Group D)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class NativeOutcome:
    """Simulator-only episode outcome retrieved strictly AFTER episode termination."""

    complete: bool
    valid_for_success_rate: bool
    native_success: Optional[bool]
    native_score: Optional[float]                     # [0.0, 1.0] (or 0..100 normalized to 0..1)
    status: str                                       # native_completed | budget_censored | invalid_native_layout | channel_fault | incomplete
    steps_executed: int
    max_episode_steps: int
    failure_stage: Optional[str] = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class GuardInput:
    """Pure sensor-only input for OutcomeGuard and IntentGuard (100% replayable from dr.v1)."""

    task_id: str
    task_instruction: str
    progress: dict[str, Any] = field(default_factory=dict)
    obs_before: dict[str, Any] = field(default_factory=dict)
    obs_after: dict[str, Any] = field(default_factory=dict)
    executed_actions: Optional[np.ndarray] = None     # (T, 14)
    gripper_cmds: Optional[np.ndarray] = None         # (T, 2)
    proposal: Optional[np.ndarray] = None             # (50, 14)
    proposal_fk: dict[str, Any] = field(default_factory=dict)
    perception: dict[str, Any] = field(default_factory=dict)
    history: Sequence[dict[str, Any]] = field(default_factory=tuple)


@dataclass(frozen=True)
class GuardOutput:
    label: str                                        # outcome: ok|failed|uncertain; intent: aligned|misaligned|uncertain
    confidence: float                                 # [0.0, 1.0]
    failure_type: Optional[str]
    evidence: str
    guard_id: str


@dataclass(frozen=True)
class CorrectionContext:
    guard_result: dict[str, Any]
    obs: dict[str, Any]
    eef_pose: dict[str, Any]
    proposal: np.ndarray
    perception: dict[str, Any]
    progress: dict[str, Any]
    task_id: str = ""
    history: Sequence[dict[str, Any]] = field(default_factory=tuple)


@dataclass(frozen=True)
class CorrectionAction:
    mode: Literal["edit", "eef"]
    steps: int                                        # 1..5
    edit: Optional[dict[str, Any]] = None
    target: Optional[dict[str, Any]] = None
    expected_effect: str = ""


@dataclass
class TeacherResponse:
    """Validated structured response matching GPT-as-Policy skill/schema.py."""

    request_id: str
    mode: Literal["student", "edit", "eef", "stop"]
    steps: int
    reason: str
    edit: dict[str, Any]
    target: dict[str, Any]
    assessment: dict[str, Any]
    model: str
    reasoning_effort: str
    stateless: bool
    tokens: dict[str, int]                            # input, cached_input, output, reasoning
    latency_s: float
    cost_usd: float
    raw_response_path: Optional[str] = None
    response_model: Optional[str] = None              # actual model field returned by relay


@dataclass
class SegmentDecision:
    mode: Literal["student", "edit", "eef", "skill", "stop"]
    source: Literal["student", "guard_skill", "teacher", "vla_corrector"]
    steps: int
    skill_id: Optional[str] = None
    skill_params: dict[str, Any] = field(default_factory=dict)
    edit: Optional[dict[str, Any]] = None
    target: Optional[dict[str, Any]] = None
    reason: str = ""
