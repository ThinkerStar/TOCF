"""Built-in baseline (lib.v0) and compilable sensor-only Outcome & Intent Guards.

All guards are strictly deterministic, < 50 ms, replayable on dr.v1 records,
and consume ONLY sensor-available fields (no simulator ground truth).
"""

from __future__ import annotations

from typing import Sequence
import numpy as np

from ..types import GuardInput, GuardOutput
from .base import IntentGuard, OutcomeGuard


def _fk_xyz(fk: dict, side: str) -> np.ndarray | None:
    traj = fk.get(side)
    if traj is None:
        return None
    arr = np.asarray(traj, dtype=np.float64)
    if arr.ndim == 2 and arr.shape[0] > 0 and arr.shape[1] >= 3:
        return arr[:, :3]
    return None


class ProposalFreezeGuard(IntentGuard):
    """lib.v0 baseline: detects frozen student proposals with negligible EEF displacement."""

    guard_id = "g_proposal_freeze"
    applies_to: Sequence[str] = ("*",)

    def __init__(self, min_displacement_m: float = 0.005) -> None:
        self.min_displacement_m = float(min_displacement_m)

    def check(self, x: GuardInput) -> GuardOutput:
        max_disp = 0.0
        for side in ("left", "right"):
            pts = _fk_xyz(x.proposal_fk, side)
            if pts is not None and len(pts) >= 2:
                disp = float(np.linalg.norm(pts[-1] - pts[0]))
                max_disp = max(max_disp, disp)
        if x.proposal is not None and len(x.proposal) >= 2:
            grip_delta = float(
                max(
                    np.max(np.abs(x.proposal[:, 6] - x.proposal[0, 6])),
                    np.max(np.abs(x.proposal[:, 13] - x.proposal[0, 13])),
                )
            )
            if grip_delta > 0.15:
                return GuardOutput("aligned", 0.9, None, "active gripper transition", self.guard_id)
        if max_disp < self.min_displacement_m:
            # Do not flag arms parked cleanly at open home/settle pose (e.g. post-task arm return in RoboDojo)
            table_z = float((x.perception or {}).get("table_z_m", 0.0))
            if table_z >= 0.5:
                obs_cur = x.obs_before if isinstance(x.obs_before, dict) and "eef_pose" in x.obs_before else x.obs_after
                eef_map = (obs_cur.get("eef_pose") if isinstance(obs_cur, dict) and "eef_pose" in obs_cur else obs_cur) or {}
                l_info = eef_map.get("left") or {}
                r_info = eef_map.get("right") or {}
                l_pos = l_info.get("position")
                r_pos = r_info.get("position")
                l_g = l_info.get("gripper_opening")
                r_g = r_info.get("gripper_opening")
                if (
                    l_pos is not None
                    and r_pos is not None
                    and l_g is not None
                    and r_g is not None
                    and float(l_g) >= 0.90
                    and float(r_g) >= 0.90
                    and float(l_pos[2]) >= table_z + 0.14
                    and float(r_pos[2]) >= table_z + 0.14
                ):
                    return GuardOutput(
                        "aligned",
                        0.88,
                        None,
                        f"arms parked open at home/settle height (zL={float(l_pos[2]):.3f}m, zR={float(r_pos[2]):.3f}m)",
                        self.guard_id,
                    )
            return GuardOutput(
                "misaligned",
                0.92,
                "no_progress",
                f"proposal EEF displacement {max_disp:.4f}m < {self.min_displacement_m:.4f}m",
                self.guard_id,
            )
        return GuardOutput("aligned", 0.9, None, f"moving proposal ({max_disp:.3f}m)", self.guard_id)


class GraspMissOutcomeGuard(OutcomeGuard):
    """Detects empty grasp: gripper closed on last segment yet object did not follow jaws."""

    guard_id = "g_grasp_miss"
    applies_to: Sequence[str] = ("*",)

    def check(self, x: GuardInput) -> GuardOutput:
        perc = x.perception or {}
        if float(perc.get("head_depth_missing_ratio", 0.0)) > 0.65:
            return GuardOutput("uncertain", 0.55, "grasp_miss", "high depth missing ratio", self.guard_id)
        if x.gripper_cmds is None or len(x.gripper_cmds) == 0:
            return GuardOutput("ok", 0.85, None, "no prior segment", self.guard_id)
        for col, arm in ((0, "left"), (1, "right")):
            if col >= x.gripper_cmds.shape[1]:
                continue
            if arm == "right" and "holding_right_estimate" not in perc:
                continue
            last_grip = float(x.gripper_cmds[-1, col])
            holding_est = bool(perc.get(f"holding_{arm}_estimate", False))
            dist_xy = float(perc.get(f"dist_{arm}_to_obj_xy_m", 0.0))
            wrist_vis = bool((perc.get(f"wrist_{arm}") or {}).get("object_visible", False))
            if last_grip < 0.25 and (not holding_est) and (dist_xy > 0.075) and (not wrist_vis):
                return GuardOutput(
                    "failed",
                    0.91,
                    "grasp_miss",
                    f"{arm} gripper closed ({last_grip:.2f}) but object {dist_xy:.3f}m away & absent in wrist cam",
                    self.guard_id,
                )
        return GuardOutput("ok", 0.88, None, "grasp state consistent", self.guard_id)


class StructureCollapseOutcomeGuard(OutcomeGuard):
    """Detects sudden visual collapse / area shrink on stacking tasks (e.g., build_tower)."""

    guard_id = "g_structure_collapse"
    applies_to: Sequence[str] = ("build_tower",)

    def check(self, x: GuardInput) -> GuardOutput:
        perc = x.perception or {}
        obj = perc.get("target_object") or {}
        cur_pixels = int(obj.get("pixel_count", 0))
        if not x.history:
            return GuardOutput("ok", 0.85, None, "initial segment", self.guard_id)
        prev_pixels = int((((x.history[-1].get("perception") or {}).get("target_object")) or {}).get("pixel_count", cur_pixels))
        if prev_pixels >= 80 and cur_pixels < int(prev_pixels * 0.55):
            return GuardOutput(
                "failed",
                0.88,
                "structure_collapse",
                f"tower visual area dropped {prev_pixels} -> {cur_pixels} px",
                self.guard_id,
            )
        return GuardOutput("ok", 0.85, None, "structure intact", self.guard_id)


class EarlyReleaseIntentGuard(IntentGuard):
    """Detects premature gripper opening in next proposal while holding object far from goal."""

    guard_id = "g_early_release"
    applies_to: Sequence[str] = ("*",)

    def check(self, x: GuardInput) -> GuardOutput:
        perc = x.perception or {}
        held_arms = [
            (arm, 6 if arm == "left" else 13)
            for arm in ("left", "right")
            if perc.get(f"holding_{arm}_estimate", False)
        ]
        if not held_arms:
            return GuardOutput("aligned", 0.88, None, "not holding object", self.guard_id)
        if x.proposal is None or len(x.proposal) < 15:
            return GuardOutput("aligned", 0.8, None, "short proposal", self.guard_id)
        goal = (perc.get("target_goal") or {}).get("pos_3d")
        if goal is None:
            return GuardOutput("uncertain", 0.5, "early_release", "missing goal perception", self.guard_id)
        goal_xy = np.asarray(goal[:2], dtype=np.float64)
        for arm, grip_col in held_arms:
            pts = _fk_xyz(x.proposal_fk, arm)
            if pts is None:
                return GuardOutput("uncertain", 0.5, "early_release", f"missing {arm} FK", self.guard_id)
            g_seq = x.proposal[:15, grip_col]
            open_idx = np.where(g_seq > 0.65)[0]
            if len(open_idx) > 0:
                k = int(open_idx[0])
                dist_at_open = float(np.linalg.norm(pts[k, :2] - goal_xy))
                if dist_at_open > 0.11:
                    return GuardOutput(
                        "misaligned",
                        0.93,
                        "early_release",
                        f"proposal opens {arm} gripper at step {k} while {dist_at_open:.3f}m away from goal",
                        self.guard_id,
                    )
        return GuardOutput("aligned", 0.9, None, "release timing aligned with goal", self.guard_id)


class RimCrossingIntentGuard(IntentGuard):
    """Detects container rim collision risk (SKILL.md rule: cross above rim before horizontal move)."""

    guard_id = "g_unsafe_rim_crossing"
    applies_to: Sequence[str] = ("put_bottles_into_dustbin", "pack_objects_into_box", "*")

    def check(self, x: GuardInput) -> GuardOutput:
        perc = x.perception or {}
        held_arms = [arm for arm in ("left", "right") if perc.get(f"holding_{arm}_estimate", False)]
        if not held_arms:
            return GuardOutput("aligned", 0.88, None, "not holding object", self.guard_id)
        goal = (perc.get("target_goal") or {}).get("pos_3d")
        if goal is None:
            return GuardOutput("aligned", 0.8, None, "missing goal", self.guard_id)
        default_rim = float(perc.get("table_z_m", 0.0)) + 0.21 if "table_z_m" in perc else 0.23
        rim_z = float(perc.get("rim_z_estimate_m", default_rim))
        goal_xy = np.asarray(goal[:2], dtype=np.float64)
        for arm in held_arms:
            pts = _fk_xyz(x.proposal_fk, arm)
            if pts is None:
                continue
            seg = pts[:15]
            horiz_move = float(np.linalg.norm(seg[-1, :2] - seg[0, :2]))
            end_dist = float(np.linalg.norm(seg[-1, :2] - goal_xy))
            crossing_z = float(np.min(seg[min(8, len(seg) - 1) :, 2]))
            if horiz_move > 0.04 and end_dist < 0.24 and crossing_z < (rim_z - 0.025):
                return GuardOutput(
                    "misaligned",
                    0.90,
                    "unsafe_rim_crossing",
                    f"{arm} horizontal crossing toward container at z={crossing_z:.3f}m < rim {rim_z:.3f}m",
                    self.guard_id,
                )
        return GuardOutput("aligned", 0.88, None, "rim clearance ok", self.guard_id)


class WrongDestinationIntentGuard(IntentGuard):
    """Semantic intent guard: detects proposal steering held object toward distractor instead of goal."""

    guard_id = "g_wrong_destination"
    applies_to: Sequence[str] = (
        "classify_objects",
        "classify_objects_by_language",
        "arrange_largest_number",
        "imitate_sorting_sequence",
        "*",
    )

    def check(self, x: GuardInput) -> GuardOutput:
        perc = x.perception or {}
        held_arms = [arm for arm in ("left", "right") if perc.get(f"holding_{arm}_estimate", False)]
        if not held_arms:
            return GuardOutput("aligned", 0.88, None, "not holding object", self.guard_id)
        goal = (perc.get("target_goal") or {}).get("pos_3d")
        dist = (perc.get("distractor") or {}).get("pos_3d")
        if goal is None or dist is None:
            return GuardOutput("aligned", 0.8, None, "insufficient destination cues", self.guard_id)
        goal_xy = np.asarray(goal[:2], dtype=np.float64)
        dist_xy = np.asarray(dist[:2], dtype=np.float64)
        for arm in held_arms:
            pts = _fk_xyz(x.proposal_fk, arm)
            if pts is None:
                continue
            end_xy = pts[min(14, len(pts) - 1), :2]
            start_xy = pts[0, :2]
            d_goal_end = float(np.linalg.norm(end_xy - goal_xy))
            d_dist_end = float(np.linalg.norm(end_xy - dist_xy))
            d_dist_start = float(np.linalg.norm(start_xy - dist_xy))
            if d_dist_end < 0.09 and (d_dist_end + 0.05 < d_goal_end) and (d_dist_end < d_dist_start - 0.02):
                return GuardOutput(
                    "misaligned",
                    0.91,
                    "wrong_destination",
                    f"{arm} proposal heads toward distractor ({d_dist_end:.3f}m) instead of goal ({d_goal_end:.3f}m)",
                    self.guard_id,
                )
        return GuardOutput("aligned", 0.88, None, "destination trajectory aligned", self.guard_id)


GUARD_REGISTRY = {
    "g_proposal_freeze": ProposalFreezeGuard,
    "g_grasp_miss": GraspMissOutcomeGuard,
    "g_structure_collapse": StructureCollapseOutcomeGuard,
    "g_early_release": EarlyReleaseIntentGuard,
    "g_unsafe_rim_crossing": RimCrossingIntentGuard,
    "g_wrong_destination": WrongDestinationIntentGuard,
}
