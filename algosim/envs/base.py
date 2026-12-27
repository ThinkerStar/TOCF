"""Abstract SimEmbodiment protocol shared by RoboDojo RPC and Mock RoboDojo."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any
import numpy as np

from ..types import NativeOutcome, SimObservation


class SimEmbodiment(ABC):
    """Unified simulation environment interface (strictly sensor-only during rollout)."""

    @property
    @abstractmethod
    def task_id(self) -> str: ...

    @property
    @abstractmethod
    def max_episode_steps(self) -> int: ...

    @property
    @abstractmethod
    def control_dt(self) -> float: ...

    @abstractmethod
    def reset(self, seed: int) -> SimObservation:
        """Reset to a fresh seeded layout (no rollback allowed once started)."""

    @abstractmethod
    def observe(self) -> SimObservation:
        """Return latest post-ACK sensor-only observation (RGB + optional noisy depth + proprio + EEF)."""

    @abstractmethod
    def fk_preview(self, actions: np.ndarray) -> dict[str, np.ndarray]:
        """Robot-only forward kinematics preview for a (50, 14) candidate chunk.

        Returns {"left": (50, 7), "right": (50, 7)} with [x, y, z, qw, qx, qy, qz].
        Never simulates object contact, grasping, or future rewards.
        """

    @abstractmethod
    def resolve_edit(self, proposal: np.ndarray, fk_traj: dict[str, np.ndarray], edit: dict[str, Any], steps: int) -> np.ndarray:
        """Apply bounded per-arm edit deltas to candidate trajectory and solve local damped IK -> (steps, 14)."""

    @abstractmethod
    def resolve_eef_target(self, target: dict[str, Any], steps: int) -> np.ndarray:
        """Solve local bounded IK for an EEF target pose -> (steps, 14)."""

    @abstractmethod
    def step_chunk(self, actions: np.ndarray, *, source: str = "student") -> tuple[SimObservation, bool]:
        """Execute (1..15, 14) filtered joint actions. Returns (next_obs, done)."""

    def step_correction(
        self,
        *,
        mode: str,
        proposal: np.ndarray,
        fk_traj: dict[str, np.ndarray],
        edit: dict[str, Any] | None,
        target: dict[str, Any] | None,
        steps: int,
        current_state: np.ndarray,
        safety: Any,
        source: str = "teacher",
    ) -> tuple[SimObservation, bool, np.ndarray]:
        """Execute a bounded 1..5 step edit/eef correction.

        Default implementation resolves a joint chunk once and steps; live RoboDojo overrides
        this to recompute local damped IK after every single control ACK (matching GPT-as-Policy).
        """
        if mode == "edit":
            raw_seq = self.resolve_edit(proposal, fk_traj, edit or {}, steps)
        elif mode == "eef":
            raw_seq = self.resolve_eef_target(target or {}, steps)
        else:
            raise ValueError(f"Unsupported correction mode: {mode}")
        filtered_seq = safety.filter_joint_chunk(raw_seq, current_state)
        obs_next, done = self.step_chunk(filtered_seq, source=source)
        return obs_next, done, filtered_seq

    @abstractmethod
    def finalize(self, reason: str = "terminal") -> NativeOutcome:
        """Finalize episode and retrieve native binary success & partial Score (NEVER called mid-episode)."""

    @abstractmethod
    def close(self) -> None:
        """Cleanly release simulator resources (and subprocess/GPU memory if owned)."""
