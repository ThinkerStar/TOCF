"""Base classes for pure, deterministic, replayable Outcome and Intent Guards."""

from __future__ import annotations

from typing import Sequence
from ..types import GuardInput, GuardOutput


class OutcomeGuard:
    guard_id: str = "outcome_base"
    applies_to: Sequence[str] = ("*",)

    def matches_task(self, task_id: str) -> bool:
        return "*" in self.applies_to or task_id in self.applies_to

    def check(self, x: GuardInput) -> GuardOutput:
        raise NotImplementedError


class IntentGuard:
    guard_id: str = "intent_base"
    applies_to: Sequence[str] = ("*",)

    def matches_task(self, task_id: str) -> bool:
        return "*" in self.applies_to or task_id in self.applies_to

    def check(self, x: GuardInput) -> GuardOutput:
        raise NotImplementedError
