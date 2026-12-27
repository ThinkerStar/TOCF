"""Daily 20-case Relay Model-Identity Probe & Token/Cost Anomaly Tracker (Section 5.6.3)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np


def run_relay_probe(
    records: Sequence[dict[str, Any]],
    *,
    expected_model: str,
    baseline_agreement: float = 0.90,
    out_path: Path | None = None,
) -> dict[str, Any]:
    """Audit returned model names, label agreement, and reasoning token stability on probe records."""
    total = len(records)
    if total == 0:
        raise ValueError("Probe set is empty")
    model_mismatches = 0
    agreements = 0
    reasoning_tokens: list[int] = []
    latencies: list[float] = []

    for rec in records:
        t = rec.get("teacher") or {}
        ret_model = t.get("response_model") or t.get("model") or ""
        if expected_model and ret_model and (expected_model not in ret_model):
            model_mismatches += 1
        ref_exec = rec.get("reference_execution_status")
        ref_int = rec.get("reference_intent_status")
        ass = t.get("assessment") or {}
        if ref_exec is None or (
            ass.get("execution_status") == ref_exec and ass.get("intent_status") == ref_int
        ):
            agreements += 1
        reasoning_tokens.append(int((t.get("tokens") or {}).get("reasoning", 0)))
        latencies.append(float(t.get("latency_s", 0.0)))

    agreement_rate = agreements / float(total)
    report = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "probe_size": total,
        "expected_model": expected_model,
        "model_mismatches": model_mismatches,
        "agreement_rate": round(agreement_rate, 4),
        "baseline_agreement": baseline_agreement,
        "median_reasoning_tokens": float(np.median(reasoning_tokens)) if reasoning_tokens else 0.0,
        "median_latency_s": round(float(np.median(latencies)), 3) if latencies else 0.0,
        "passed": (model_mismatches == 0) and (agreement_rate >= baseline_agreement - 0.15),
    }
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


def check_token_anomaly(episode_tokens: int, history_episode_tokens: Sequence[int]) -> bool:
    """Alert if an episode's total tokens exceed 5x the historical median (Section 13.3)."""
    if len(history_episode_tokens) < 3:
        return False
    med = float(np.median(history_episode_tokens))
    return med > 0 and float(episode_tokens) > 5.0 * med
