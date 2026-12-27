"""Base CorrectionSkill interface for bounded local recovery actions."""

from __future__ import annotations

from typing import Sequence
from ..types import CorrectionAction, CorrectionContext


class CorrectionSkill:
    skill_id: str = "skill_base"
    handles: Sequence[str] = ()
    applies_to: Sequence[str] = ("*",)
    max_consecutive_uses: int = 2

    def matches_task(self, task_id: str) -> bool:
        return "*" in self.applies_to or task_id in self.applies_to

    def match(self, ctx: CorrectionContext) -> float:
        raise NotImplementedError

    def act(self, ctx: CorrectionContext) -> CorrectionAction:
        raise NotImplementedError
