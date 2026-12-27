"""Offline replay evaluator for RQ1 (Guard Fidelity vs Teacher / Shadow Teacher).

Computes Outcome, Intent, and Combined Recall, Precision, False-Alarm Rate (FAR),
Interception Delay (in segments), Pre-Irrecoverable Interception Rate, Confusion
Matrix, and per-call Guard Latency (ms) strictly from saved dr.v1 records.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from ..guards.aggregate import aggregate_guards
from ..skills.library import SkillLibrary
from ..types import GuardInput


def _load_npz_if_exists(path_str: str | None) -> dict[str, np.ndarray]:
    if not path_str:
        return {}
    p = Path(path_str)
    if not p.exists():
        return {}
    with np.load(p) as data:
        return {k: data[k].copy() for k in data.files}


def _reconstruct_guard_input(rec: dict[str, Any], ep_history: list[dict[str, Any]]) -> GuardInput:
    prop_npz = _load_npz_if_exists((rec.get("proposal") or {}).get("proposal_path"))
    fk_npz = _load_npz_if_exists((rec.get("proposal") or {}).get("fk_traj_path"))
    exec_npz = _load_npz_if_exists((rec.get("last_segment") or {}).get("executed_actions_path"))

    proposal = prop_npz.get("actions")
    proposal_fk = {k: fk_npz[k] for k in ("left", "right") if k in fk_npz}
    executed = exec_npz.get("actions")
    gripper_cmds = executed[:, [6, 13]] if (executed is not None and len(executed) > 0) else None
    perception = (rec.get("perception") or {}).get("summary") or {}

    return GuardInput(
        task_id=str(rec.get("task_id", "")),
        task_instruction=str(rec.get("task_instruction", "")),
        progress={},
        obs_before=rec.get("obs_before") or {},
        obs_after=rec.get("obs_after") or {},
        executed_actions=executed,
        gripper_cmds=gripper_cmds,
        proposal=proposal,
        proposal_fk=proposal_fk,
        perception=perception,
        history=tuple(ep_history),
    )


def _binary_metrics(tp: int, fp: int, tn: int, fn: int) -> dict[str, float]:
    recall = tp / float(tp + fn) if (tp + fn) > 0 else 1.0
    precision = tp / float(tp + fp) if (tp + fp) > 0 else 1.0
    far = fp / float(fp + tn) if (fp + tn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "recall": round(recall, 4),
        "precision": round(precision, 4),
        "far": round(far, 4),
        "f1": round(f1, 4),
    }


def evaluate_guards_offline(
    library: SkillLibrary,
    records: Sequence[dict[str, Any]],
    *,
    tau_fail: float = 0.6,
    tau_mis: float = 0.6,
    tau_low: float = 0.3,
    use_cached_guards: bool = False,
) -> dict[str, Any]:
    """Replay a SkillLibrary's guards against Teacher or Shadow-Teacher labels."""
    by_run: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        by_run[str(r.get("run_id", "default"))].append(r)

    o_counts = {"tp": 0, "fp": 0, "tn": 0, "fn": 0}
    o_hard_counts = {"tp": 0, "fp": 0, "tn": 0, "fn": 0}
    i_counts = {"tp": 0, "fp": 0, "tn": 0, "fn": 0}
    i_hard_counts = {"tp": 0, "fp": 0, "tn": 0, "fn": 0}
    c_counts = {"tp": 0, "fp": 0, "tn": 0, "fn": 0}
    hard_counts = {"tp": 0, "fp": 0, "tn": 0, "fn": 0}
    uncertain_count = 0
    conf_outcome: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    conf_intent: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))

    latencies_ms: list[float] = []
    delays_segs: list[int] = []
    failed_eps_with_alarm = 0
    intercepted_eps = 0

    for run_id, run_recs in by_run.items():
        run_recs = sorted(run_recs, key=lambda r: int(r.get("segment_index", 0)))
        ep_hist: list[dict[str, Any]] = []
        first_teacher_alarm_seg: int | None = None
        first_guard_alarm_seg: int | None = None

        for rec in run_recs:
            ref_teacher = rec.get("shadow_teacher") or rec.get("teacher")
            if not ref_teacher:
                ep_hist.append(rec)
                continue
            ass = ref_teacher.get("assessment") or {}
            t_exec = str(ass.get("execution_status", "progressing"))
            t_int = str(ass.get("intent_status", "aligned"))

            if use_cached_guards and rec.get("guards"):
                g_res = rec["guards"]
            else:
                g_in = _reconstruct_guard_input(rec, ep_hist)
                g_res = aggregate_guards(
                    g_in,
                    outcome_guards=library.outcome_guards,
                    intent_guards=library.intent_guards,
                    tau_fail=tau_fail,
                    tau_mis=tau_mis,
                    tau_low=tau_low,
                )

            g_out = str((g_res.get("outcome") or {}).get("label", "ok"))
            g_int = str((g_res.get("intent") or {}).get("label", "aligned"))
            latencies_ms.append(float(g_res.get("latency_ms", 0.0)))

            conf_outcome[t_exec][g_out] += 1
            conf_intent[t_int][g_int] += 1

            # Outcome binary scoring (positive = failed)
            t_o_pos = t_exec == "failed"
            g_o_pos = g_out in ("failed", "uncertain")
            g_o_hard = g_out == "failed"
            o_counts["tp" if (t_o_pos and g_o_pos) else "fp" if ((not t_o_pos) and g_o_pos) else "fn" if (t_o_pos and not g_o_pos) else "tn"] += 1
            o_hard_counts["tp" if (t_o_pos and g_o_hard) else "fp" if ((not t_o_pos) and g_o_hard) else "fn" if (t_o_pos and not g_o_hard) else "tn"] += 1

            # Intent binary scoring (positive = misaligned)
            t_i_pos = t_int == "misaligned"
            g_i_pos = g_int in ("misaligned", "uncertain")
            g_i_hard = g_int == "misaligned"
            i_counts["tp" if (t_i_pos and g_i_pos) else "fp" if ((not t_i_pos) and g_i_pos) else "fn" if (t_i_pos and not g_i_pos) else "tn"] += 1
            i_hard_counts["tp" if (t_i_pos and g_i_hard) else "fp" if ((not t_i_pos) and g_i_hard) else "fn" if (t_i_pos and not g_i_hard) else "tn"] += 1

            # Combined alarm scoring (escalation-inclusive: failed/misaligned/uncertain)
            t_c_pos = t_o_pos or t_i_pos
            g_c_pos = g_o_pos or g_i_pos
            c_counts["tp" if (t_c_pos and g_c_pos) else "fp" if ((not t_c_pos) and g_c_pos) else "fn" if (t_c_pos and not g_c_pos) else "tn"] += 1

            # Strict hard-alarm scoring (ONLY failed/misaligned; excludes conservative uncertain escalations)
            g_hard_pos = (g_out == "failed") or (g_int == "misaligned")
            hard_counts["tp" if (t_c_pos and g_hard_pos) else "fp" if ((not t_c_pos) and g_hard_pos) else "fn" if (t_c_pos and not g_hard_pos) else "tn"] += 1
            if (not g_hard_pos) and g_c_pos:
                uncertain_count += 1

            seg_idx = int(rec.get("segment_index", 0))
            if t_c_pos and first_teacher_alarm_seg is None:
                first_teacher_alarm_seg = seg_idx
            if g_c_pos and first_guard_alarm_seg is None:
                first_guard_alarm_seg = seg_idx

            ep_hist.append(rec)

        if first_teacher_alarm_seg is not None:
            failed_eps_with_alarm += 1
            if first_guard_alarm_seg is not None:
                intercepted_eps += 1
                delays_segs.append(max(0, first_guard_alarm_seg - first_teacher_alarm_seg))

    total_eval = sum(c_counts.values())
    return {
        "library_version": library.version,
        "records_evaluated": total_eval,
        "outcome": _binary_metrics(**o_counts),
        "outcome_hard": _binary_metrics(**o_hard_counts),
        "intent": _binary_metrics(**i_counts),
        "intent_hard": _binary_metrics(**i_hard_counts),
        "combined": _binary_metrics(**c_counts),
        "hard_alarm": _binary_metrics(**hard_counts),
        "uncertain_escalation_rate": round(uncertain_count / float(max(1, total_eval)), 4),
        "interception_delay_mean_segs": round(float(np.mean(delays_segs)), 3) if delays_segs else 0.0,
        "interception_delay_median_segs": round(float(np.median(delays_segs)), 3) if delays_segs else 0.0,
        "interception_delays_segs": list(delays_segs),
        "intercepted_eps": intercepted_eps,
        "failed_eps_with_alarm": failed_eps_with_alarm,
        "pre_irrecoverable_interception_rate": round(
            intercepted_eps / float(failed_eps_with_alarm), 4
        ) if failed_eps_with_alarm > 0 else 1.0,
        "latency_mean_ms": round(float(np.mean(latencies_ms)), 3) if latencies_ms else 0.0,
        "confusion_outcome": {k: dict(v) for k, v in conf_outcome.items()},
        "confusion_intent": {k: dict(v) for k, v in conf_intent.items()},
    }
