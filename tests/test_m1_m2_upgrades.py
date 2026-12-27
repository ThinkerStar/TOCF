"""Unit tests for Stage 1 M1 (Selective Tier-3 Escalation) and M2 (Scope Hygiene + Full-Suite Gate 4)."""

from __future__ import annotations

from pathlib import Path
import numpy as np

from algosim.compiler.writeback_gate import audit_cross_task_scope, verify_writeback
from algosim.core.loop import EpisodeRunner, GroupConfig
from algosim.envs.mock_robodojo import MockRoboDojoEmbodiment
from algosim.eval.runner import load_group_config
from algosim.guards.base import IntentGuard
from algosim.policies.mock_student import MockPi05StudentPolicy
from algosim.skills.library import SkillLibrary
from algosim.teachers.mock_teacher import MockTeacherSupervisor
from algosim.types import GuardInput, GuardOutput


class _AlwaysAlarmWildcardGuard(IntentGuard):
    guard_id = "g_cl_fake_swap_blocks_wildcard"
    applies_to = ("*",)

    def check(self, x: GuardInput) -> GuardOutput:
        return GuardOutput("misaligned", 0.95, "wrong_destination", "wildcard alarm", self.guard_id)


def test_group_f_yaml_enables_m1_selective_escalation() -> None:
    cfg = load_group_config("F")
    assert cfg.escalate_on_no_skill_match is False
    assert cfg.max_teacher_recovery_followups == 2
    assert cfg.followup_on_short_student is False
    assert cfg.max_consecutive_skill_uses == 3
    assert cfg.max_consecutive_routing_skill_uses == 16


def test_m4_per_failure_type_routing_cap() -> None:
    from algosim.skills.base import CorrectionSkill
    from algosim.types import CorrectionAction, CorrectionContext

    class _DummyRouting(CorrectionSkill):
        skill_id = "sk_dummy_route"
        handles = ("wrong_destination",)
        applies_to = ("*",)
        def match(self, ctx): return 0.95
        def act(self, ctx): return CorrectionAction("edit", 1, edit={})

    class _DummyRim(CorrectionSkill):
        skill_id = "sk_dummy_rim"
        handles = ("unsafe_rim_crossing",)
        applies_to = ("*",)
        def match(self, ctx): return 0.95
        def act(self, ctx): return CorrectionAction("edit", 1, edit={})

    lib = SkillLibrary(version="lib.m4_test", skills=(_DummyRouting(), _DummyRim()))
    ctx_r = CorrectionContext(guard_result={"intent": {"type": "wrong_destination"}, "outcome": {}}, obs={}, eef_pose={}, proposal=None, perception={}, progress={}, task_id="cover_blocks")
    ctx_p = CorrectionContext(guard_result={"intent": {"type": "unsafe_rim_crossing"}, "outcome": {}}, obs={}, eef_pose={}, proposal=None, perception={}, progress={}, task_id="put_bottles_into_dustbin")
    for _ in range(3):
        sk_p, _ = lib.best_match(ctx_p, max_consecutive_override=3, max_routing_override=16)
        assert sk_p is not None
        lib.record_use("unsafe_rim_crossing")
    # 4th physical use blocked by cap=3
    assert lib.best_match(ctx_p, max_consecutive_override=3, max_routing_override=16)[0] is None
    # Routing skill still allowed up to 16 consecutive steps
    for _ in range(12):
        sk_r, _ = lib.best_match(ctx_r, max_consecutive_override=3, max_routing_override=16)
        assert sk_r is not None
        lib.record_use("wrong_destination")


def test_m1_disables_unmatched_guard_escalation(tmp_path: Path) -> None:
    lib = SkillLibrary(
        version="lib.test_unmatched",
        intent_guards=(_AlwaysAlarmWildcardGuard(),),
        skills=(),
    )
    cfg_legacy = GroupConfig(
        group="F",
        use_guards=True,
        use_skills=True,
        teacher_mode="stateful",
        heartbeat_k=8,
        no_progress_n=None,
        escalate_on_no_skill_match=True,
        max_teacher_recovery_followups=3,
    )
    cfg_m1 = GroupConfig(
        group="F",
        use_guards=True,
        use_skills=True,
        teacher_mode="stateful",
        heartbeat_k=8,
        no_progress_n=None,
        escalate_on_no_skill_match=False,
        max_teacher_recovery_followups=1,
        followup_on_short_student=False,
    )
    res_legacy = EpisodeRunner(
        env=MockRoboDojoEmbodiment(task_id="fold_clothes"),
        student=MockPi05StudentPolicy(seed=0, failure_rate=0.0),
        library=lib,
        group_cfg=cfg_legacy,
        teacher=MockTeacherSupervisor(stateless=False),
        store_images=False,
    ).run(seed=0, split="exp_val", episode_dir=tmp_path / "legacy")

    res_m1 = EpisodeRunner(
        env=MockRoboDojoEmbodiment(task_id="fold_clothes"),
        student=MockPi05StudentPolicy(seed=0, failure_rate=0.0),
        library=lib,
        group_cfg=cfg_m1,
        teacher=MockTeacherSupervisor(stateless=False),
        store_images=False,
    ).run(seed=0, split="exp_val", episode_dir=tmp_path / "m1")

    assert res_m1.teacher_calls < res_legacy.teacher_calls


def test_m2_scope_overrides_and_audit_cross_task_scope(tmp_path: Path) -> None:
    g = _AlwaysAlarmWildcardGuard()
    lib = SkillLibrary(
        version="lib.scope_test",
        intent_guards=(g,),
        skills=(),
        resolved_sources={
            g.guard_id: "skill_library.candidates.cl_fake_swap_blocks_test.mod:_AlwaysAlarmWildcardGuard"
        },
    )
    records = [
        {
            "run_id": "r1",
            "segment_index": 0,
            "task_id": "fold_clothes",
            "task_instruction": "fold",
            "obs_before": {},
            "obs_after": {},
            "perception": {"summary": {}},
            "teacher": {"assessment": {"execution_status": "progressing", "intent_status": "aligned"}},
        },
        {
            "run_id": "r2",
            "segment_index": 0,
            "task_id": "swap_blocks",
            "task_instruction": "swap",
            "obs_before": {},
            "obs_after": {},
            "perception": {"summary": {}},
            "teacher": {"assessment": {"execution_status": "progressing", "intent_status": "misaligned"}},
        },
    ]
    audit = audit_cross_task_scope(lib, records)
    assert audit["passed"] is False
    assert len(audit["violations"]) == 1
    assert audit["violations"][0]["offending_tasks"] == ["fold_clothes"]
    assert audit["recommended_scope_overrides"][g.guard_id] == ["swap_blocks"]

    # Apply recommended scope overrides cleanly and verify re-audit passes
    lib_scoped = SkillLibrary(
        version="lib.scope_clean",
        intent_guards=(_AlwaysAlarmWildcardGuard(),),
        skills=(),
        resolved_sources=lib.resolved_sources,
        scope_overrides=audit["recommended_scope_overrides"],
    )
    assert lib_scoped.intent_guards[0].matches_task("swap_blocks") is True
    assert lib_scoped.intent_guards[0].matches_task("fold_clothes") is False
    audit2 = audit_cross_task_scope(lib_scoped, records)
    assert audit2["passed"] is True

    # Verify save/load round-trip preserves scope_overrides on manifest
    manifest_p = lib_scoped.save(tmp_path)
    assert "scope_overrides" in manifest_p.read_text(encoding="utf-8")


def test_m2_full_suite_gate4_rejects_single_task_collapse() -> None:
    prev = SkillLibrary.default_v0()
    cand = SkillLibrary.default_v0()
    cand.version = "lib.cand"

    def suite_fn(lib: SkillLibrary) -> dict:
        if lib.version == prev.version:
            return {
                "overall_sr": 0.40,
                "n_episodes": 25,
                "per_task": {
                    "put_bottles_into_dustbin": {"wins": 4, "n": 5, "sr": 0.80},
                    "fold_clothes": {"wins": 3, "n": 5, "sr": 0.60},
                },
            }
        # Overall SR slightly higher, but fold_clothes collapsed -40pp (>20pp limit)
        return {
            "overall_sr": 0.44,
            "n_episodes": 25,
            "per_task": {
                "put_bottles_into_dustbin": {"wins": 5, "n": 5, "sr": 1.00},
                "fold_clothes": {"wins": 1, "n": 5, "sr": 0.20},
            },
        }

    rep = verify_writeback(
        prev_lib=prev,
        candidate_lib=cand,
        clusters=[],
        replay_records=[],
        online_val_suite_fn=suite_fn,
        max_single_task_drop_pp=20.0,
    )
    assert rep.accepted is False
    assert "gate4_online_minival" in rep.reason
    assert rep.gates["gate4_online_minival"]["worst_task_drop_pp"] == -40.0
