"""Deterministic sensor-driven Mock pi0.5 student policy with natural RoboDojo failure modes.

Generates 50x14 joint chunks using only visual blobs from obs.images (NEVER reads
simulator physics state!), and exhibits realistic seeded VLA failure patterns:
  - grasp_miss (misaligned grasp offset / empty lift)
  - unsafe_rim_crossing (moving horizontally below container rim)
  - early_release (opening gripper before reaching target)
  - wrong_destination (heading toward distractor basket on semantic tasks)
  - no_progress (frozen proposal stall)
"""

from __future__ import annotations

import uuid
import numpy as np

from ..envs.base import SimEmbodiment
from ..envs.mock_robodojo import eef_to_joints, joints_to_eef
from ..perception.detector import detect_scene_objects
from ..types import ActionProposal, SimObservation
from .base import StudentPolicy


class MockPi05StudentPolicy(StudentPolicy):
    def __init__(self, *, seed: int = 0, failure_rate: float = 0.55) -> None:
        self.base_seed = int(seed)
        self.failure_rate = float(failure_rate)
        self._call_idx = 0
        self._active_failure_seed: dict[int, str] = {}

    def reset_for_episode(self, episode_seed: int, task_id: str) -> None:
        self._call_idx = 0
        rng = np.random.default_rng(int(episode_seed) * 131 + self.base_seed)
        if rng.random() < self.failure_rate:
            if task_id in ("put_bottles_into_dustbin", "pack_objects_into_box"):
                modes = ["grasp_miss", "unsafe_rim_crossing", "early_release", "no_progress"]
            elif task_id in ("classify_objects", "classify_objects_by_language", "arrange_largest_number"):
                modes = ["wrong_destination", "grasp_miss", "early_release", "no_progress"]
            elif task_id == "build_tower":
                modes = ["grasp_miss", "early_release", "no_progress"]
            else:
                modes = ["grasp_miss", "early_release", "no_progress"]
            chosen = str(rng.choice(modes))
            self._active_failure_seed[episode_seed] = chosen
        else:
            self._active_failure_seed[episode_seed] = "none"
        self._current_ep_seed = int(episode_seed)

    def _plan_chunk(
        self,
        obs: SimObservation,
        env: SimEmbodiment,
        *,
        injected_fault: str,
        noise_scale: float = 0.0,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        perc = detect_scene_objects(obs)
        cur_q = obs.states.copy()
        left_pos, _ = joints_to_eef(cur_q[0:6], "left")
        left_grip = float(cur_q[6])

        obj_xyz = np.asarray(perc["target_object"]["pos_3d"], dtype=np.float32)
        goal_xyz = np.asarray(perc["target_goal"]["pos_3d"], dtype=np.float32)
        dist_xyz = np.asarray(perc["distractor"]["pos_3d"], dtype=np.float32)
        holding_visual = bool(perc["holding_left_estimate"])

        # Natural freeze failure
        if injected_fault == "no_progress":
            return np.tile(cur_q[None, :], (50, 1)).astype(np.float32)

        # Stage-based nominal trajectory
        if not holding_visual and left_grip > 0.45:
            # Stage 1: approach and close on object
            aim = obj_xyz.copy()
            if injected_fault == "grasp_miss":
                # Off-by-9cm grasp miss that still closes jaw and lifts empty!
                aim = obj_xyz + np.array([0.085, 0.065, 0.01], dtype=np.float32)
            target_pos = aim
            target_grip = 0.0
        else:
            # Stage 2: transport toward goal (or distractor if semantic failure) and release
            dest = dist_xyz if injected_fault == "wrong_destination" else goal_xyz
            dist_xy = float(np.linalg.norm(left_pos[:2] - dest[:2]))
            if dist_xy > 0.065:
                if injected_fault == "unsafe_rim_crossing":
                    # Stay dangerously low (z=0.14 < rim 0.24) while crossing horizontally
                    cruise_z = 0.14
                else:
                    cruise_z = 0.29
                target_pos = np.array([dest[0], dest[1], cruise_z], dtype=np.float32)
                # Early release failure opens gripper mid-flight!
                target_grip = 1.0 if injected_fault == "early_release" else 0.0
            else:
                # Over destination -> open to release
                target_pos = np.array([dest[0], dest[1], 0.27], dtype=np.float32)
                target_grip = 1.0

        if noise_scale > 0.0 and rng is not None:
            target_pos = target_pos + rng.normal(0.0, noise_scale, size=3).astype(np.float32)

        # Interpolate smoothly over 50 steps (reach waypoint around step 14)
        chunk = np.zeros((50, 14), dtype=np.float32)
        goal_q = eef_to_joints(target_pos, cur_q[0:6], "left")
        for i in range(50):
            alpha = min(1.0, float(i + 1) / 14.0)
            chunk[i, 0:6] = cur_q[0:6] + alpha * (goal_q - cur_q[0:6])
            if target_grip < 0.5:
                # Close near end of approach
                chunk[i, 6] = 0.0 if i >= 10 else left_grip
            else:
                chunk[i, 6] = 1.0 if i >= 6 else left_grip
            # Right arm stays steady open
            chunk[i, 7:13] = cur_q[7:13]
            chunk[i, 13] = 1.0
        return chunk

    def infer(
        self,
        obs: SimObservation,
        env: SimEmbodiment,
        *,
        num_samples: int = 1,
        replan_hint: str | None = None,
    ) -> ActionProposal:
        self._call_idx += 1
        ep_seed = getattr(self, "_current_ep_seed", 0)
        ep_fault = self._active_failure_seed.get(ep_seed, "none")

        # Physically grounded OOD failure basins: student stays stuck/failing in Group A,
        # and cleanly exits the failure basin once a compiled skill or Teacher moves it out!
        perc = detect_scene_objects(obs)
        left_pos, _ = joints_to_eef(obs.states[0:6], "left")
        obj_xyz = np.asarray(perc["target_object"]["pos_3d"], dtype=np.float32)
        goal_xyz = np.asarray(perc["target_goal"]["pos_3d"], dtype=np.float32)
        holding = bool(perc["holding_left_estimate"])

        active_fault = "none"
        if ep_fault == "grasp_miss" and (not holding) and float(np.linalg.norm(left_pos[:2] - obj_xyz[:2])) > 0.055:
            active_fault = "grasp_miss"
        elif ep_fault == "no_progress" and self._call_idx >= 2 and left_pos[2] < 0.095:
            active_fault = "no_progress"
        elif ep_fault == "unsafe_rim_crossing" and holding and left_pos[2] < 0.125:
            active_fault = "unsafe_rim_crossing"
        elif ep_fault == "early_release" and holding and float(np.linalg.norm(left_pos[:2] - goal_xyz[:2])) > 0.34:
            active_fault = "early_release"
        elif ep_fault == "wrong_destination" and holding and left_pos[1] > 0.15:
            active_fault = "wrong_destination"

        # VLA-Corrector OGG replan can stochastically clear low-level visual drift, but not pure semantic wrong_destination
        if replan_hint == "ogg_replan" and active_fault in ("grasp_miss", "no_progress"):
            active_fault = "none"

        rng = np.random.default_rng(ep_seed * 997 + self._call_idx * 17)
        primary = self._plan_chunk(obs, env, injected_fault=active_fault)
        fk = env.fk_preview(primary)

        # Multi-sample stochastic dispersion (for Group D uncertainty trigger)
        uncertainty_std_m = 0.0
        if int(num_samples) > 1:
            # Physical ambiguity induces higher rollout spread; semantic wrong_destination stays overconfident!
            spread = 0.055 if active_fault in ("grasp_miss", "no_progress") else 0.015
            sample_fks = [fk]
            for _ in range(int(num_samples) - 1):
                s = self._plan_chunk(obs, env, injected_fault=active_fault, noise_scale=spread, rng=rng)
                sample_fks.append(env.fk_preview(s))
            stack = np.stack([f["left"][:15, :3] for f in sample_fks], axis=0)
            uncertainty_std_m = float(np.mean(np.std(stack, axis=0)))

        return ActionProposal(
            proposal_id=uuid.uuid4().hex[:12],
            actions=primary,
            fk_trajectory=fk,
            inference_s=0.004,
            uncertainty_std_m=uncertainty_std_m,
            metadata={"backend": "mock_pi05", "call_idx": self._call_idx},
        )
