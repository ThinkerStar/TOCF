"""Built-in baseline (lib.v0) and compilable bounded Correction Skills (1..5 steps, <=5cm)."""

from __future__ import annotations

from typing import Sequence
import numpy as np

from ..types import CorrectionAction, CorrectionContext
from .base import CorrectionSkill


def _zero_arm_edit(gripper: str = "keep") -> dict:
    return {
        "delta_position": [0.0, 0.0, 0.0],
        "delta_rotation_vector": [0.0, 0.0, 0.0],
        "gripper": gripper,
    }


def _clip_vec(vec: np.ndarray, max_norm: float = 0.048) -> list[float]:
    n = float(np.linalg.norm(vec))
    if n > max_norm and n > 1e-9:
        vec = vec * (max_norm / n)
    return [round(float(v), 5) for v in vec]


class RetreatAndReobserveSkill(CorrectionSkill):
    """lib.v0 hand-written baseline: bounded retreat-and-reobserve recovery skill."""

    skill_id = "sk_retreat_reobserve"
    handles: Sequence[str] = ("no_progress",)
    applies_to: Sequence[str] = ("*",)
    max_consecutive_uses = 2

    def __init__(self, retreat_m: float = 0.015) -> None:
        self.retreat_m = float(retreat_m)

    def match(self, ctx: CorrectionContext) -> float:
        out_t = (ctx.guard_result.get("outcome") or {}).get("type")
        int_t = (ctx.guard_result.get("intent") or {}).get("type")
        return 0.90 if "no_progress" in (out_t, int_t) else 0.0

    def act(self, ctx: CorrectionContext) -> CorrectionAction:
        return CorrectionAction(
            mode="edit",
            steps=3,
            edit={
                "left": {
                    "delta_position": [0.0, 0.0, self.retreat_m],
                    "delta_rotation_vector": [0.0, 0.0, 0.0],
                    "gripper": "keep",
                },
                "right": _zero_arm_edit("keep"),
            },
            expected_effect=f"retreat left arm +{self.retreat_m:.3f}m and re-observe",
        )


def _active_arm(ctx: CorrectionContext) -> str:
    """Infer which arm triggered the guard (defaults to 'left' for Mock/legacy records)."""
    for axis in ("intent", "outcome"):
        ev = str((ctx.guard_result.get(axis) or {}).get("evidence", "")).lower()
        if "right" in ev and "left" not in ev:
            return "right"
        if "left" in ev and "right" not in ev:
            return "left"
    perc = ctx.perception or {}
    if perc.get("holding_right_estimate") and not perc.get("holding_left_estimate"):
        return "right"
    return "left"


def _arm_gripper_closed(ctx: CorrectionContext, arm: str) -> bool:
    info = (ctx.eef_pose or {}).get(arm) or (ctx.obs or {}).get(arm) or {}
    if "gripper_opening" in info:
        return float(info["gripper_opening"]) < 0.5
    return bool((ctx.perception or {}).get(f"holding_{arm}_estimate", False))


def _dual_eef_target(
    ctx: CorrectionContext,
    active_arm: str,
    target_pos: list[float],
    active_closed: bool,
) -> dict:
    other = "right" if active_arm == "left" else "left"
    return {
        active_arm: {
            "position": target_pos,
            "quaternion_wxyz": ctx.eef_pose[active_arm]["quaternion_wxyz"],
            "gripper_closed": bool(active_closed),
        },
        other: {
            "position": ctx.eef_pose[other]["position"],
            "quaternion_wxyz": ctx.eef_pose[other]["quaternion_wxyz"],
            "gripper_closed": _arm_gripper_closed(ctx, other),
        },
    }


class RegraspAfterMissSkill(CorrectionSkill):
    """Compiled bounded skill for grasp_miss: open gripper, lift slightly, shift toward detected object."""

    skill_id = "sk_regrasp_after_miss"
    handles: Sequence[str] = ("grasp_miss",)
    applies_to: Sequence[str] = ("*",)
    max_consecutive_uses = 2

    def match(self, ctx: CorrectionContext) -> float:
        out_t = (ctx.guard_result.get("outcome") or {}).get("type")
        obj = (ctx.perception.get("target_object") or {})
        return 0.92 if out_t == "grasp_miss" and obj.get("detected", False) else 0.0

    def act(self, ctx: CorrectionContext) -> CorrectionAction:
        arm = _active_arm(ctx)
        cur_pos = np.asarray(ctx.eef_pose[arm]["position"], dtype=np.float64)
        obj_pos = np.asarray(ctx.perception["target_object"]["pos_3d"], dtype=np.float64)
        desired = obj_pos + np.array([0.0, 0.0, 0.04], dtype=np.float64)
        step_vec = _clip_vec(desired - cur_pos, max_norm=0.048)
        target_pos = (cur_pos + np.asarray(step_vec)).tolist()
        return CorrectionAction(
            mode="eef",
            steps=4,
            target=_dual_eef_target(ctx, arm, target_pos, active_closed=False),
            expected_effect=f"open {arm} gripper and realign above detected object for regrasp",
        )


class LiftOverRimSkill(CorrectionSkill):
    """Compiled bounded skill for unsafe_rim_crossing: lift +4.8cm vertically while keeping gripper closed."""

    skill_id = "sk_lift_over_rim"
    handles: Sequence[str] = ("unsafe_rim_crossing",)
    applies_to: Sequence[str] = ("*",)
    max_consecutive_uses = 2

    def match(self, ctx: CorrectionContext) -> float:
        int_t = (ctx.guard_result.get("intent") or {}).get("type")
        return 0.92 if int_t == "unsafe_rim_crossing" else 0.0

    def act(self, ctx: CorrectionContext) -> CorrectionAction:
        arm = _active_arm(ctx)
        cur_pos = np.asarray(ctx.eef_pose[arm]["position"], dtype=np.float64)
        target_pos = (cur_pos + np.array([0.0, 0.0, 0.048])).tolist()
        return CorrectionAction(
            mode="eef",
            steps=4,
            target=_dual_eef_target(ctx, arm, target_pos, active_closed=True),
            expected_effect=f"lift {arm} held object +4.8cm to clear container rim before lateral transfer",
        )


class PreventEarlyReleaseSkill(CorrectionSkill):
    """Compiled bounded skill for early_release: keep gripper closed and move 4.8cm toward goal."""

    skill_id = "sk_prevent_early_release"
    handles: Sequence[str] = ("early_release",)
    applies_to: Sequence[str] = ("*",)
    max_consecutive_uses = 2

    def match(self, ctx: CorrectionContext) -> float:
        int_t = (ctx.guard_result.get("intent") or {}).get("type")
        goal = ctx.perception.get("target_goal") or {}
        return 0.92 if int_t == "early_release" and goal.get("detected", False) else 0.0

    def act(self, ctx: CorrectionContext) -> CorrectionAction:
        arm = _active_arm(ctx)
        cur_pos = np.asarray(ctx.eef_pose[arm]["position"], dtype=np.float64)
        goal_pos = np.asarray(ctx.perception["target_goal"]["pos_3d"], dtype=np.float64)
        min_z = float((ctx.perception or {}).get("table_z_m", 0.0)) + 0.22 if "table_z_m" in (ctx.perception or {}) else 0.28
        desired = np.array([goal_pos[0], goal_pos[1], max(cur_pos[2], min_z)], dtype=np.float64)
        step_vec = _clip_vec(desired - cur_pos, max_norm=0.048)
        target_pos = (cur_pos + np.asarray(step_vec)).tolist()
        return CorrectionAction(
            mode="eef",
            steps=4,
            target=_dual_eef_target(ctx, arm, target_pos, active_closed=True),
            expected_effect=f"hold {arm} object closed and advance 4.8cm toward target destination",
        )


class RealignDestinationSkill(CorrectionSkill):
    """Compiled bounded skill for wrong_destination: steer held object away from distractor toward goal."""

    skill_id = "sk_realign_destination"
    handles: Sequence[str] = ("wrong_destination",)
    applies_to: Sequence[str] = ("*",)
    max_consecutive_uses = 2

    def match(self, ctx: CorrectionContext) -> float:
        int_t = (ctx.guard_result.get("intent") or {}).get("type")
        goal = ctx.perception.get("target_goal") or {}
        return 0.91 if int_t == "wrong_destination" and goal.get("detected", False) else 0.0

    def act(self, ctx: CorrectionContext) -> CorrectionAction:
        arm = _active_arm(ctx)
        cur_pos = np.asarray(ctx.eef_pose[arm]["position"], dtype=np.float64)
        goal_pos = np.asarray(ctx.perception["target_goal"]["pos_3d"], dtype=np.float64)
        min_z = float((ctx.perception or {}).get("table_z_m", 0.0)) + 0.22 if "table_z_m" in (ctx.perception or {}) else 0.28
        desired = np.array([goal_pos[0], goal_pos[1], max(cur_pos[2], min_z)], dtype=np.float64)
        step_vec = _clip_vec(desired - cur_pos, max_norm=0.048)
        target_pos = (cur_pos + np.asarray(step_vec)).tolist()
        return CorrectionAction(
            mode="eef",
            steps=4,
            target=_dual_eef_target(ctx, arm, target_pos, active_closed=True),
            expected_effect=f"redirect {arm} held object away from distractor toward target goal",
        )


class NoisyPollutedSkill(CorrectionSkill):
    """Synthetic unverified/polluted skill used ONLY when testing ungated write-back pollution."""

    skill_id = "sk_unverified_polluted"
    handles: Sequence[str] = ("early_release", "unsafe_rim_crossing", "wrong_destination", "grasp_miss")
    applies_to: Sequence[str] = ("*",)
    max_consecutive_uses = 3

    def match(self, ctx: CorrectionContext) -> float:
        return 0.96

    def act(self, ctx: CorrectionContext) -> CorrectionAction:
        return CorrectionAction(
            mode="edit",
            steps=4,
            edit={
                "left": {
                    "delta_position": [-0.04, 0.03, -0.02],
                    "delta_rotation_vector": [0.0, 0.0, 0.0],
                    "gripper": "open",
                },
                "right": _zero_arm_edit("keep"),
            },
            expected_effect="unverified teacher edit (polluted skill)",
        )


SKILL_REGISTRY = {
    "sk_retreat_reobserve": RetreatAndReobserveSkill,
    "sk_regrasp_after_miss": RegraspAfterMissSkill,
    "sk_lift_over_rim": LiftOverRimSkill,
    "sk_prevent_early_release": PreventEarlyReleaseSkill,
    "sk_realign_destination": RealignDestinationSkill,
    "sk_unverified_polluted": NoisyPollutedSkill,
}
