"""Failure record clustering from dr.v1 teacher reviews (Section 4.6 Step 1)."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Sequence


@dataclass
class FailureCluster:
    cluster_id: str
    task_id: str
    execution_status: str
    intent_status: str
    teacher_mode: str
    failure_type: str
    records: list[dict[str, Any]]
    trusted_records: list[dict[str, Any]]
    negative_records: list[dict[str, Any]]

    @property
    def support(self) -> int:
        return len(self.records)

    @property
    def trusted_support(self) -> int:
        return len(self.trusted_records)


def _infer_failure_type(rec: dict[str, Any]) -> str:
    t = rec.get("teacher") or {}
    ass = t.get("assessment") or {}
    if ass.get("failure_type"):
        return str(ass["failure_type"])
    text = f"{ass.get('execution_evidence', '')} {ass.get('intent_evidence', '')} {t.get('reason', '')}".lower()
    for kw, ftype in (
        ("rim", "unsafe_rim_crossing"),
        ("edge", "unsafe_rim_crossing"),
        ("collide", "unsafe_rim_crossing"),
        ("collision", "unsafe_rim_crossing"),
        ("too low", "unsafe_rim_crossing"),
        ("early", "early_release"),
        ("premature", "early_release"),
        ("drop", "early_release"),
        ("release", "early_release"),
        ("distractor", "wrong_destination"),
        ("wrong", "wrong_destination"),
        ("misalign", "wrong_destination"),
        ("collapse", "structure_collapse"),
        ("topple", "structure_collapse"),
        ("knock", "structure_collapse"),
        ("fall", "structure_collapse"),
        ("tilt", "structure_collapse"),
        ("frozen", "no_progress"),
        ("stall", "no_progress"),
        ("stuck", "no_progress"),
        ("static", "no_progress"),
        ("not moving", "no_progress"),
        ("displacement", "no_progress"),
        ("no_progress", "no_progress"),
        ("no progress", "no_progress"),
        ("grasp", "grasp_miss"),
        ("missed", "grasp_miss"),
        ("miss", "grasp_miss"),
        ("empty", "grasp_miss"),
        ("slip", "grasp_miss"),
        ("absent in wrist", "grasp_miss"),
    ):
        if kw in text:
            return ftype
    # Fallback by teacher assessment axis so real natural-language reviews still cluster cleanly
    if ass.get("execution_status") == "failed":
        return "grasp_miss"
    if ass.get("intent_status") == "misaligned":
        return "wrong_destination"
    return "unknown_failure"


def _is_trusted_provenance(rec: dict[str, Any]) -> bool:
    """Section 4.7 Gate 1: teacher correction recovered AND episode natively succeeded."""
    post = rec.get("post") or {}
    t = rec.get("teacher") or {}
    ass = t.get("assessment") or {}
    is_alarm = ass.get("execution_status") == "failed" or ass.get("intent_status") == "misaligned"
    if not is_alarm:
        return False
    if t.get("mode") in ("edit", "eef"):
        recovered = post.get("next_execution_status_from_teacher") in ("recovered", "progressing", None)
        return bool(post.get("episode_native_success") is True and recovered)
    return bool(post.get("episode_native_success") is True)


def cluster_failure_records(
    records: Sequence[dict[str, Any]],
    *,
    min_support: int = 3,
    max_negatives_per_cluster: int = 12,
) -> list[FailureCluster]:
    """Group teacher-flagged failures into clusters meeting min_support alongside matched negatives."""
    groups: dict[tuple[str, str, str, str], list[dict[str, Any]]] = defaultdict(list)
    negatives_by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for rec in records:
        t = rec.get("teacher")
        if not t:
            continue
        ass = t.get("assessment") or {}
        ex = str(ass.get("execution_status", "ok"))
        it = str(ass.get("intent_status", "aligned"))
        task_id = str(rec.get("task_id", "*"))

        if ex == "failed" or it == "misaligned":
            ftype = _infer_failure_type(rec)
            key = (task_id, ex, it, ftype)
            groups[key].append(rec)
        elif ex in ("not_started", "progressing", "recovered") and it == "aligned":
            negatives_by_task[task_id].append(rec)

    clusters: list[FailureCluster] = []
    for idx, (key, recs) in enumerate(sorted(groups.items(), key=lambda kv: -len(kv[1]))):
        if len(recs) < int(min_support):
            continue
        task_id, ex, it, ftype = key
        mode_counts: dict[str, int] = defaultdict(int)
        for r in recs:
            mode_counts[str((r.get("teacher") or {}).get("mode", "student"))] += 1
        mode = max(mode_counts.items(), key=lambda kv: kv[1])[0]
        trusted = [r for r in recs if _is_trusted_provenance(r)]
        negs = negatives_by_task.get(task_id, [])[:max_negatives_per_cluster]
        clusters.append(
            FailureCluster(
                cluster_id=f"cl_{idx:03d}_{task_id}_{ftype}",
                task_id=task_id,
                execution_status=ex,
                intent_status=it,
                teacher_mode=mode,
                failure_type=ftype,
                records=recs,
                trusted_records=trusted,
                negative_records=negs,
            )
        )
    return clusters
