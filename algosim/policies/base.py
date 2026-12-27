"""Student policy protocol."""

from __future__ import annotations

from abc import ABC, abstractmethod
from ..envs.base import SimEmbodiment
from ..types import ActionProposal, SimObservation


class StudentPolicy(ABC):
    @abstractmethod
    def infer(
        self,
        obs: SimObservation,
        env: SimEmbodiment,
        *,
        num_samples: int = 1,
        replan_hint: str | None = None,
    ) -> ActionProposal:
        """Return a 50x14 action proposal + robot-only FK preview (and optional N-sample uncertainty)."""

    def close(self) -> None:
        pass
