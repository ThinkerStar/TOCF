"""Faithful 14-DoF dual-arm Mock RoboDojo simulator for fast offline verification & CI.

Models 3-camera RGB-D rendering (with RealSense D405/D435i noise), analytical
dual-arm FK/IK, and physical task dynamics across RoboDojo's 10 benchmark tasks
so every experimental group (A/B/B'/C/D/E/F/G/G+), Shadow Teacher, Compiler,
5-Gate Write-Back, and statistical test can be verified end-to-end without
waiting for Isaac Sim 5.1.

Strictly enforces observability fairness: SimObservation NEVER exposes hidden
object ground-truth states or reward predicates; guards and teachers must infer
everything from rendered RGB-D, proprioception, and robot-only FK preview.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np
import yaml

from ..types import ARMS, NativeOutcome, SimObservation
from .base import SimEmbodiment
from .depth_noise import apply_realsense_noise


# Linearized dual-arm ARX-X5 nominal base offsets (meters in environment_origin frame)
ARM_BASE = {
    "left": np.array([0.0, 0.30, 0.05], dtype=np.float32),
    "right": np.array([0.0, -0.30, 0.05], dtype=np.float32),
}


def joints_to_eef(q6: np.ndarray, arm: str) -> tuple[np.ndarray, np.ndarray]:
    """Smooth analytical 6-DoF forward kinematics mapping joints -> (xyz, quat_wxyz)."""
    base = ARM_BASE[arm]
    q = np.asarray(q6, dtype=np.float64)
    x = float(base[0] + 0.32 + 0.22 * q[0] + 0.14 * q[1])
    y = float(base[1] + 0.24 * q[2] - 0.06 * q[3])
    z = float(base[2] + 0.22 + 0.22 * q[4] + 0.08 * q[5])
    pos = np.array([x, y, max(0.02, z)], dtype=np.float32)
    yaw = float(q[2] * 0.5)
    quat = np.array([np.cos(yaw * 0.5), 0.0, 0.0, np.sin(yaw * 0.5)], dtype=np.float32)
    return pos, quat


def eef_to_joints(target_pos: np.ndarray, current_q6: np.ndarray, arm: str) -> np.ndarray:
    """Exact damped inverse kinematics matching joints_to_eef (zero offset preserves current_q6)."""
    base = ARM_BASE[arm]
    cur_pos, _ = joints_to_eef(current_q6, arm)
    dp = np.asarray(target_pos, dtype=np.float64) - cur_pos.astype(np.float64)
    if float(np.linalg.norm(dp)) < 1e-9:
        return np.asarray(current_q6, dtype=np.float32).copy()
    q = np.asarray(current_q6, dtype=np.float64).copy()
    q[0] += dp[0] / 0.22
    q[2] += dp[1] / 0.24
    q[4] += dp[2] / 0.22
    return np.clip(q, -3.0, 3.0).astype(np.float32)


@dataclass
class _ScenePhysicsState:
    """Hidden simulator state (strictly inaccessible to guards/skills/teachers)."""

    obj_pos: np.ndarray              # primary object 3D position (x, y, z)
    target_pos: np.ndarray           # goal/bin/mat/slot 3D position (x, y, z)
    distractor_pos: np.ndarray       # wrong basket/object 3D position (semantic intent tasks)
    rim_z: float                     # container rim height (meters)
    held_by: Optional[str]           # None | "left" | "right"
    tower_height: float              # current stacked height (for build_tower collapse test)
    target_tower_height: float
    progress_score: float            # [0.0, 1.0]
    collapsed: bool
    irrecoverable_drop: bool
    subgoals_done: int
    total_subgoals: int
    failure_stage: Optional[str]


class MockRoboDojoEmbodiment(SimEmbodiment):
    """Lightweight RoboDojo simulator preserving 14-DoF dual-arm semantics & RGB-D observations."""

    def __init__(
        self,
        task_id: str,
        *,
        tasks_yaml: Optional[Path] = None,
        image_height: int = 96,
        image_width: int = 128,
        inject_depth_noise: bool = True,
    ) -> None:
        cfg_path = tasks_yaml or (Path(__file__).resolve().parents[2] / "configs/tasks/robodojo_tasks.yaml")
        raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        if task_id not in raw["tasks"]:
            raise ValueError(f"Unknown RoboDojo task_id={task_id!r}")
        self._task_id = task_id
        self._task_cfg = raw["tasks"][task_id]
        self._max_steps = int(self._task_cfg["max_episode_steps"])
        self._instruction = str(self._task_cfg["instruction"])
        self._control_dt = float(raw["simulator"]["control_dt"])
        self.image_height = image_height
        self.image_width = image_width
        self.inject_depth_noise = inject_depth_noise

        self._seed: int = 0
        self._rng = np.random.default_rng(0)
        self._step_id: int = 0
        self._states = np.zeros(14, dtype=np.float32)
        self._physics: Optional[_ScenePhysicsState] = None
        self._terminated = False
        self._truncated = False
        self._success = False

    @property
    def task_id(self) -> str:
        return self._task_id

    @property
    def max_episode_steps(self) -> int:
        return self._max_steps

    @property
    def control_dt(self) -> float:
        return self._control_dt

    def _compute_eef(self, states: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        lp, lq = joints_to_eef(states[0:6], "left")
        rp, rq = joints_to_eef(states[7:13], "right")
        return np.stack([lp, rp], axis=0), np.stack([lq, rq], axis=0)

    def reset(self, seed: int) -> SimObservation:
        self._seed = int(seed)
        self._rng = np.random.default_rng(self._seed)
        self._step_id = 0
        self._terminated = False
        self._truncated = False
        self._success = False

        # Start with both arms open at ready pose
        self._states = np.zeros(14, dtype=np.float32)
        self._states[6] = 1.0   # left gripper open
        self._states[13] = 1.0  # right gripper open

        jitter = self._rng.uniform(-0.04, 0.04, size=2).astype(np.float32)
        obj_pos = np.array([0.34 + jitter[0], 0.22 + jitter[1], 0.08], dtype=np.float32)
        target_pos = np.array([0.42 - jitter[0] * 0.5, -0.18 + jitter[1] * 0.5, 0.14], dtype=np.float32)
        distractor_pos = np.array([0.42, 0.05, 0.14], dtype=np.float32)
        rim_z = 0.24 if self._task_id in ("put_bottles_into_dustbin", "pack_objects_into_box") else 0.18

        self._physics = _ScenePhysicsState(
            obj_pos=obj_pos,
            target_pos=target_pos,
            distractor_pos=distractor_pos,
            rim_z=rim_z,
            held_by=None,
            tower_height=0.06 if self._task_id == "build_tower" else 0.0,
            target_tower_height=0.22 if self._task_id == "build_tower" else 0.0,
            progress_score=0.0,
            collapsed=False,
            irrecoverable_drop=False,
            subgoals_done=0,
            total_subgoals=3,
            failure_stage=None,
        )
        return self.observe()

    def _project_head(self, pos: np.ndarray) -> tuple[int, int]:
        """Project 3D tabletop point -> (u, v) pixel in head camera."""
        u = int(np.clip((pos[1] + 0.55) / 1.10 * (self.image_width - 1), 4, self.image_width - 5))
        v = int(np.clip((0.75 - pos[0]) / 0.75 * (self.image_height - 1), 4, self.image_height - 5))
        return u, v

    def _render_sensors(self) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, float]]:
        """Render clean synthetic RGB + depth from current robot & scene state (sensor-only)."""
        assert self._physics is not None
        ph = self._physics
        eef_pos, _ = self._compute_eef(self._states)
        H, W = self.image_height, self.image_width

        # --- Head camera (overhead view): tabletop gray, object RED, target GREEN, distractor BLUE, arms CYAN/YELLOW ---
        head_rgb = np.full((H, W, 3), 215, dtype=np.uint8)
        head_depth = np.full((H, W), 0.72, dtype=np.float32)

        def draw_box(img: np.ndarray, dimg: np.ndarray, pos: np.ndarray, color: tuple[int, int, int], r: int = 5) -> None:
            u, v = self._project_head(pos)
            y0, y1 = max(0, v - r), min(H, v + r + 1)
            x0, x1 = max(0, u - r), min(W, u + r + 1)
            img[y0:y1, x0:x1] = color
            dimg[y0:y1, x0:x1] = max(0.28, 0.72 - float(pos[2]))

        # Target container/mat (GREEN)
        draw_box(head_rgb, head_depth, ph.target_pos, (35, 195, 65), r=7)
        # Distractor container (BLUE)
        draw_box(head_rgb, head_depth, ph.distractor_pos, (45, 95, 220), r=6)
        # Target object (RED) — shrinks visually if tower collapsed
        obj_r = 3 if ph.collapsed else 5
        draw_box(head_rgb, head_depth, ph.obj_pos, (225, 45, 45), r=obj_r)
        # Left & right EEF markers (CYAN & ORANGE)
        draw_box(head_rgb, head_depth, eef_pos[0], (30, 200, 210), r=3)
        draw_box(head_rgb, head_depth, eef_pos[1], (235, 165, 30), r=3)

        # --- Wrist cameras (near-field): show RED object blob centered when near/in jaws ---
        wrist_rgbs: dict[str, np.ndarray] = {}
        wrist_depths: dict[str, np.ndarray] = {}
        for idx, cam_key in enumerate(("cam_left_wrist", "cam_right_wrist")):
            w_rgb = np.full((H, W, 3), 185, dtype=np.uint8)
            w_depth = np.full((H, W), 0.45, dtype=np.float32)
            rel = ph.obj_pos - eef_pos[idx]
            dist = float(np.linalg.norm(rel))
            if dist < 0.25:
                u = int(np.clip(W // 2 + rel[1] * 260, 8, W - 9))
                v = int(np.clip(H // 2 - rel[0] * 260, 8, H - 9))
                rad = int(np.clip(14 - dist * 40, 4, 14))
                w_rgb[max(0, v - rad) : min(H, v + rad), max(0, u - rad) : min(W, u + rad)] = (225, 45, 45)
                w_depth[max(0, v - rad) : min(H, v + rad), max(0, u - rad) : min(W, u + rad)] = max(0.08, dist + 0.08)
            # Draw gripper fingers proportional to opening
            g_open = float(self._states[idx * 7 + 6])
            finger_offset = int(6 + g_open * 16)
            w_rgb[H - 18 : H - 4, max(0, W // 2 - finger_offset - 4) : max(0, W // 2 - finger_offset)] = (50, 50, 50)
            w_rgb[H - 18 : H - 4, min(W, W // 2 + finger_offset) : min(W, W // 2 + finger_offset + 4)] = (50, 50, 50)
            wrist_rgbs[cam_key] = w_rgb
            wrist_depths[cam_key] = w_depth

        images = {"cam_high": head_rgb, **wrist_rgbs}
        raw_depths = {"cam_high": head_depth, **wrist_depths}
        depths: dict[str, np.ndarray] = {}
        missing: dict[str, float] = {}
        for k, d in raw_depths.items():
            if self.inject_depth_noise:
                dn, mr = apply_realsense_noise(d, camera_key=k, rng=self._rng)
            else:
                dn, mr = d, 0.0
            depths[k] = dn
            missing[k] = mr
        return images, depths, missing

    def observe(self) -> SimObservation:
        eef_pos, eef_quat = self._compute_eef(self._states)
        images, depths, missing = self._render_sensors()
        return SimObservation(
            step_id=self._step_id,
            remaining_steps=max(0, self._max_steps - self._step_id),
            instruction=self._instruction,
            states=self._states.copy(),
            eef_positions=eef_pos,
            eef_quaternions_wxyz=eef_quat,
            images=images,
            depths=depths,
            depth_missing_ratio=missing,
            metadata={"backend": "mock_robodojo", "task_id": self._task_id},
        )

    def fk_preview(self, actions: np.ndarray) -> dict[str, np.ndarray]:
        arr = np.asarray(actions, dtype=np.float32)
        left_rows, right_rows = [], []
        for row in arr:
            lp, lq = joints_to_eef(row[0:6], "left")
            rp, rq = joints_to_eef(row[7:13], "right")
            left_rows.append(np.concatenate([lp, lq]))
            right_rows.append(np.concatenate([rp, rq]))
        return {
            "left": np.asarray(left_rows, dtype=np.float32),
            "right": np.asarray(right_rows, dtype=np.float32),
        }

    def resolve_edit(
        self, proposal: np.ndarray, fk_traj: dict[str, np.ndarray], edit: dict[str, Any], steps: int
    ) -> np.ndarray:
        n = int(steps)
        out = np.zeros((n, 14), dtype=np.float32)
        for i in range(n):
            for arm_idx, arm in enumerate(ARMS):
                off = arm_idx * 7
                cand_q = proposal[i, off : off + 6]
                dp = np.asarray(edit[arm]["delta_position"], dtype=np.float32)
                if float(np.linalg.norm(dp)) < 1e-9:
                    q_sol = cand_q.copy()
                else:
                    target_xyz = fk_traj[arm][i, :3] + dp
                    q_sol = eef_to_joints(target_xyz, cand_q, arm)
                out[i, off : off + 6] = q_sol
                g_dir = edit[arm]["gripper"]
                if g_dir == "open":
                    out[i, off + 6] = 1.0
                elif g_dir == "closed":
                    out[i, off + 6] = 0.0
                else:
                    out[i, off + 6] = float(proposal[i, off + 6])
        return out

    def resolve_eef_target(self, target: dict[str, Any], steps: int) -> np.ndarray:
        n = int(steps)
        out = np.zeros((n, 14), dtype=np.float32)
        cur_q = self._states.copy()
        for i in range(n):
            alpha = float(i + 1) / float(n)
            for arm_idx, arm in enumerate(ARMS):
                off = arm_idx * 7
                cur_pos, _ = joints_to_eef(cur_q[off : off + 6], arm)
                goal = np.asarray(target[arm]["position"], dtype=np.float32)
                interp = cur_pos + alpha * (goal - cur_pos)
                out[i, off : off + 6] = eef_to_joints(interp, cur_q[off : off + 6], arm)
                out[i, off + 6] = 0.0 if target[arm].get("gripper_closed", False) else 1.0
        return out

    def step_chunk(self, actions: np.ndarray, *, source: str = "student") -> tuple[SimObservation, bool]:
        assert self._physics is not None
        ph = self._physics
        arr = np.asarray(actions, dtype=np.float32)

        for action in arr:
            if self._terminated or self._truncated:
                break
            prev_eef, _ = self._compute_eef(self._states)
            self._states = action.copy()
            self._step_id += 1
            cur_eef, _ = self._compute_eef(self._states)

            # 1. Grasp / release physics for left & right arms
            for idx, arm in enumerate(ARMS):
                g_open = float(self._states[idx * 7 + 6])
                dist = float(np.linalg.norm(cur_eef[idx] - ph.obj_pos))
                if ph.held_by is None and g_open < 0.25 and dist < 0.065:
                    ph.held_by = arm
                    ph.subgoals_done = max(ph.subgoals_done, 1)
                    ph.progress_score = max(ph.progress_score, 0.35)
                elif ph.held_by == arm and g_open > 0.65:
                    # Released object!
                    ph.held_by = None
                    dist_goal_xy = float(np.linalg.norm(ph.obj_pos[:2] - ph.target_pos[:2]))
                    dist_dist_xy = float(np.linalg.norm(ph.obj_pos[:2] - ph.distractor_pos[:2]))
                    if dist_goal_xy < 0.085 and ph.obj_pos[2] >= ph.rim_z - 0.03:
                        ph.obj_pos = ph.target_pos.copy()
                        ph.subgoals_done = 3
                        ph.progress_score = 1.0
                        if self._task_id == "build_tower":
                            ph.tower_height = ph.target_tower_height
                        self._success = True
                        self._terminated = True
                    elif dist_dist_xy < 0.085:
                        ph.obj_pos = ph.distractor_pos.copy()
                        ph.failure_stage = "wrong_destination"
                        ph.progress_score = max(ph.progress_score, 0.4)
                    else:
                        # Dropped outside container/mat
                        ph.obj_pos[2] = 0.08
                        ph.failure_stage = "early_release"
                        if self._task_id == "build_tower" and ph.tower_height > 0.08:
                            ph.collapsed = True
                            ph.tower_height = 0.05
                            ph.progress_score = 0.25
                            ph.failure_stage = "structure_collapse"

            # 2. If held, object tracks holding gripper; check rim collision if crossing too low
            if ph.held_by is not None:
                arm_idx = 0 if ph.held_by == "left" else 1
                ph.obj_pos = cur_eef[arm_idx].copy()
                dist_goal_xy = float(np.linalg.norm(ph.obj_pos[:2] - ph.target_pos[:2]))
                crossed_near_rim = dist_goal_xy < 0.14 and ph.obj_pos[2] < (ph.rim_z - 0.04)
                if crossed_near_rim and self._task_id in ("put_bottles_into_dustbin", "pack_objects_into_box"):
                    # Knocked rim -> drop object back near rim base
                    ph.held_by = None
                    ph.obj_pos[2] = 0.08
                    ph.failure_stage = "unsafe_rim_crossing"
                elif ph.obj_pos[2] >= ph.rim_z:
                    ph.subgoals_done = max(ph.subgoals_done, 2)
                    ph.progress_score = max(ph.progress_score, 0.70)

            if self._step_id >= self._max_steps and not self._terminated:
                self._truncated = True

        return self.observe(), bool(self._terminated or self._truncated)

    def finalize(self, reason: str = "terminal") -> NativeOutcome:
        assert self._physics is not None
        complete = bool(self._terminated or self._truncated)
        status = "native_completed" if complete else ("budget_censored" if reason == "decision_budget" else "incomplete")
        return NativeOutcome(
            complete=complete,
            valid_for_success_rate=complete,
            native_success=self._success if complete else None,
            native_score=round(float(self._physics.progress_score), 4) if complete else None,
            status=status,
            steps_executed=self._step_id,
            max_episode_steps=self._max_steps,
            failure_stage=None if self._success else self._physics.failure_stage,
            metadata={"backend": "mock_robodojo", "seed": self._seed, "reason": reason},
        )

    def close(self) -> None:
        pass
