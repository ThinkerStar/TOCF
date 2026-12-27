"""Stateful Teacher supervisor wrapper (Group B & Group F default)."""

from __future__ import annotations

from typing import Optional
from .relay_stateless import RelayTeacherSupervisor


class StatefulRelayTeacherSupervisor(RelayTeacherSupervisor):
    """Stateful GPT-6 Astra teacher maintaining NOTES.md and rolling episode context."""

    def __init__(self, **kwargs) -> None:
        kwargs["stateless"] = False
        super().__init__(**kwargs)
