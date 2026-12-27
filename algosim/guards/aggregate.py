"""Guard aggregation rules combining Outcome and Intent guards into segment verdicts."""

from __future__ import annotations

import time
from typing import Any, Sequence

from ..types import GuardInput, GuardOutput
from .base import IntentGuard, OutcomeGuard


def _pick(outputs: Sequence[GuardOutput], label: str) -> GuardOutput | None:
    cands = [o for o in outputs if o.label == label]
    return max(cands, key=lambda o: o.confidence, default=None)


def aggregate_guards(
    x: GuardInput,
    *,
    outcome_guards: Sequence[OutcomeGuard] = (),
    intent_guards: Sequence[IntentGuard] = (),
    tau_fail: float = 0.6,
    tau_mis: float = 0.6,
    tau_low: float = 0.3,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    active_out = [g for g in outcome_guards if g.matches_task(x.task_id)]
    active_int = [g for g in intent_guards if g.matches_task(x.task_id)]

    outcome_outputs = [g.check(x) for g in active_out]
    intent_outputs = [g.check(x) for g in active_int]

    def resolve(
        outputs: Sequence[GuardOutput], alarm_label: str, tau: float, normal_label: str
    ) -> dict[str, Any]:
        alarm = _pick(outputs, alarm_label)
        uncertain = _pick(outputs, "uncertain")
        # High-confidence alarm wins
        if alarm is not None and alarm.confidence >= tau:
            return {
                "label": alarm.label,
                "confidence": round(float(alarm.confidence), 4),
                "type": alarm.failure_type,
                "guard_ids": [alarm.guard_id],
                "evidence": alarm.evidence,
            }
        # Mid-confidence alarm or explicit uncertain -> uncertain (escalates to Teacher)
        if alarm is not None and alarm.confidence >= tau_low:
            return {
                "label": "uncertain",
                "confidence": round(float(alarm.confidence), 4),
                "type": alarm.failure_type,
                "guard_ids": [alarm.guard_id],
                "evidence": f"low-conf alarm ({alarm.confidence:.2f}): {alarm.evidence}",
            }
        if uncertain is not None and uncertain.confidence >= tau_low:
            return {
                "label": "uncertain",
                "confidence": round(float(uncertain.confidence), 4),
                "type": uncertain.failure_type,
                "guard_ids": [uncertain.guard_id],
                "evidence": uncertain.evidence,
            }
        return {
            "label": normal_label,
            "confidence": round(float(max((o.confidence for o in outputs), default=1.0)), 4),
            "type": None,
            "guard_ids": [o.guard_id for o in outputs],
            "evidence": "",
        }

    latency_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "outcome": resolve(outcome_outputs, "failed", tau_fail, "ok"),
        "intent": resolve(intent_outputs, "misaligned", tau_mis, "aligned"),
        "latency_ms": round(latency_ms, 3),
    }
