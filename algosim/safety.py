"""Unified safety & physical action-bound filter (shared across all 9 groups).

Enforces GPT-as-Policy exact correction bounds (1..5 steps, <=5cm delta pos,
<=0.35rad delta rot, continuous gripper in [0, 1]) and dual-arm workspace/clearance.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import numpy as np

from .types import ARMS, CorrectionAction


@dataclass(frozen=True)
class SafetyBounds:
    max_student_steps: int = 15
    max_correction_steps: int = 5
    max_delta_pos_m: float = 0.05
    max_delta_rot_rad: float = 0.35
    max_joint_step_rad: float = 0.35
    min_dual_arm_tcp_sep_m: float = 0.06
    joint_low: float = -3.14159
    joint_high: float = 3.14159
    workspace_low: tuple[float, float, float] = (-1.0, -1.0, 0.0)
    workspace_high: tuple[float, float, float] = (1.0, 1.0, 1.55)


class SafetyViolation(ValueError):
    """Raised when an action or correction violates hard physical constraints."""


class SafetyFilter:
    def __init__(self, bounds: SafetyBounds | None = None) -> None:
        self.bounds = bounds or SafetyBounds()

    def clip_edit(self, edit: dict[str, Any]) -> dict[str, Any]:
        """Clip per-arm edit deltas into GPT-as-Policy bounds without mutating input."""
        out: dict[str, Any] = {}
        for arm in ARMS:
            raw = edit.get(arm) or {}
            dp = np.asarray(raw.get("delta_position", [0.0, 0.0, 0.0]), dtype=np.float64)
            dr = np.asarray(raw.get("delta_rotation_vector", [0.0, 0.0, 0.0]), dtype=np.float64)
            if dp.shape != (3,) or dr.shape != (3,) or not (np.isfinite(dp).all() and np.isfinite(dr).all()):
                raise SafetyViolation(f"Non-finite or invalid edit vector for arm={arm}")
            dp_norm = float(np.linalg.norm(dp))
            if dp_norm > self.bounds.max_delta_pos_m:
                dp = dp * (self.bounds.max_delta_pos_m / dp_norm)
            dr_norm = float(np.linalg.norm(dr))
            if dr_norm > self.bounds.max_delta_rot_rad:
                dr = dr * (self.bounds.max_delta_rot_rad / dr_norm)
            gripper = str(raw.get("gripper", "keep"))
            if gripper not in ("keep", "open", "closed"):
                raise SafetyViolation(f"Invalid gripper directive {gripper!r} for arm={arm}")
            out[arm] = {
                "delta_position": dp.tolist(),
                "delta_rotation_vector": dr.tolist(),
                "gripper": gripper,
            }
        return out

    def clip_eef_target(
        self, target: dict[str, Any], current_eef: dict[str, dict[str, Any]]
    ) -> dict[str, Any]:
        """Ensure EEF target lies within 5cm of current measured pose and workspace box."""
        out: dict[str, Any] = {}
        w_low = np.asarray(self.bounds.workspace_low, dtype=np.float64)
        w_high = np.asarray(self.bounds.workspace_high, dtype=np.float64)
        for arm in ARMS:
            raw = target.get(arm) or {}
            cur_pos = np.asarray(current_eef[arm]["position"], dtype=np.float64)
            pos = np.asarray(raw.get("position", cur_pos), dtype=np.float64)
            quat = np.asarray(raw.get("quaternion_wxyz", current_eef[arm]["quaternion_wxyz"]), dtype=np.float64)
            if pos.shape != (3,) or quat.shape != (4,) or not (np.isfinite(pos).all() and np.isfinite(quat).all()):
                raise SafetyViolation(f"Invalid EEF target for arm={arm}")
            delta = pos - cur_pos
            norm = float(np.linalg.norm(delta))
            if norm > self.bounds.max_delta_pos_m:
                pos = cur_pos + delta * (self.bounds.max_delta_pos_m / norm)
            pos = np.clip(pos, w_low, w_high)
            q_norm = float(np.linalg.norm(quat))
            quat = quat / q_norm if q_norm > 1e-8 else np.array([1.0, 0.0, 0.0, 0.0])
            out[arm] = {
                "position": pos.tolist(),
                "quaternion_wxyz": quat.tolist(),
                "gripper_closed": bool(raw.get("gripper_closed", False)),
            }
        sep = float(np.linalg.norm(np.asarray(out["left"]["position"]) - np.asarray(out["right"]["position"])))
        if sep < self.bounds.min_dual_arm_tcp_sep_m:
            # Push arms apart symmetrically along left-right vector to avoid inter-arm collision
            l_pos = np.asarray(out["left"]["position"])
            r_pos = np.asarray(out["right"]["position"])
            direction = l_pos - r_pos
            d_norm = float(np.linalg.norm(direction))
            unit = direction / d_norm if d_norm > 1e-6 else np.array([0.0, 1.0, 0.0])
            need = 0.5 * (self.bounds.min_dual_arm_tcp_sep_m - sep) + 1e-3
            out["left"]["position"] = np.clip(l_pos + unit * need, w_low, w_high).tolist()
            out["right"]["position"] = np.clip(r_pos - unit * need, w_low, w_high).tolist()
        return out

    def validate_correction(self, action: CorrectionAction) -> None:
        if action.mode not in ("edit", "eef"):
            raise SafetyViolation(f"Invalid correction mode: {action.mode}")
        if not (1 <= int(action.steps) <= self.bounds.max_correction_steps):
            raise SafetyViolation(
                f"Correction steps {action.steps} outside [1, {self.bounds.max_correction_steps}]"
            )
        if action.mode == "edit":
            if not action.edit:
                raise SafetyViolation("edit correction missing edit payload")
            self.clip_edit(action.edit)
        if action.mode == "eef" and not action.target:
            raise SafetyViolation("eef correction missing target payload")

    def filter_joint_chunk(self, actions: np.ndarray, current_state: np.ndarray) -> np.ndarray:
        """Apply joint limits, per-step delta slew-rate clamp, and continuous [0,1] gripper bounds."""
        arr = np.asarray(actions, dtype=np.float32).copy()
        if arr.ndim != 2 or arr.shape[1] != 14 or not np.isfinite(arr).all():
            raise SafetyViolation(f"Invalid 14D joint chunk shape={arr.shape}")
        if len(arr) == 0 or len(arr) > self.bounds.max_student_steps:
            raise SafetyViolation(f"Action chunk length {len(arr)} outside [1, {self.bounds.max_student_steps}]")
        prev = np.asarray(current_state, dtype=np.float32).copy()
        joint_idx = [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]
        grip_idx = [6, 13]
        for i in range(len(arr)):
            delta = arr[i, joint_idx] - prev[joint_idx]
            delta = np.clip(delta, -self.bounds.max_joint_step_rad, self.bounds.max_joint_step_rad)
            arr[i, joint_idx] = np.clip(prev[joint_idx] + delta, self.bounds.joint_low, self.bounds.joint_high)
            arr[i, grip_idx] = np.clip(arr[i, grip_idx], 0.0, 1.0)
            prev = arr[i]
        return arr
