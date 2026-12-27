"""Unit tests for dynamic candidate module discovery, registration, and SkillLibrary.load()."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Iterator

import pytest

from algosim.skills.candidate_loader import list_available_candidate_modules, load_candidate_artifacts
from algosim.skills.library import SkillLibrary


_SYNTHETIC_GUARDS_PY = '''"""Synthetic candidate guards for unit testing dynamic candidate discovery."""
from __future__ import annotations

from algosim.guards.base import IntentGuard, OutcomeGuard
from algosim.types import GuardInput, GuardOutput


class SyntheticRimOutcomeGuard(OutcomeGuard):
    guard_id = "g_synthetic_rim_outcome"
    applies_to = ("put_bottles_into_dustbin",)

    def check(self, x: GuardInput) -> GuardOutput:
        return GuardOutput("ok", 0.9, None, "synthetic ok", self.guard_id)


class SyntheticRimIntentGuard(IntentGuard):
    guard_id = "g_unsafe_rim_crossing"
    applies_to = ("put_bottles_into_dustbin",)

    def check(self, x: GuardInput) -> GuardOutput:
        return GuardOutput("aligned", 0.9, None, "synthetic aligned", self.guard_id)
'''

_SYNTHETIC_SKILLS_PY = '''"""Synthetic candidate skill for unit testing dynamic candidate discovery."""
from __future__ import annotations

from algosim.skills.base import CorrectionSkill
from algosim.types import CorrectionAction, CorrectionContext


class SyntheticLiftSkill(CorrectionSkill):
    skill_id = "sk_lift_over_rim"
    handles = ("unsafe_rim_crossing",)
    applies_to = ("put_bottles_into_dustbin",)

    def match(self, ctx: CorrectionContext) -> float:
        return 0.9 if (ctx.guard_result.get("intent") or {}).get("type") == "unsafe_rim_crossing" else 0.0

    def act(self, ctx: CorrectionContext) -> CorrectionAction:
        return CorrectionAction(mode="edit", steps=1, edit={}, expected_effect="synthetic lift")
'''


@pytest.fixture()
def synthetic_candidate_repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """Create an isolated temporary candidate package without shipping experiment artifacts."""
    cand_dir = tmp_path / "skill_library" / "candidates" / "cl_synthetic_rim_demo"
    cand_dir.mkdir(parents=True, exist_ok=True)
    (cand_dir / "__init__.py").write_text("", encoding="utf-8")
    (cand_dir / "guards.py").write_text(_SYNTHETIC_GUARDS_PY, encoding="utf-8")
    (cand_dir / "correction.py").write_text(_SYNTHETIC_SKILLS_PY, encoding="utf-8")

    # Ensure Python resolves `skill_library` from tmp_path during this test and cleans up afterward
    saved_modules = {k: v for k, v in sys.modules.items() if k == "skill_library" or k.startswith("skill_library.")}
    for k in list(saved_modules):
        sys.modules.pop(k, None)
    monkeypatch.syspath_prepend(str(tmp_path))
    try:
        yield tmp_path
    finally:
        for k in [m for m in sys.modules if m == "skill_library" or m.startswith("skill_library.")]:
            sys.modules.pop(k, None)
        sys.modules.update(saved_modules)


def test_discover_and_load_synthetic_candidate(synthetic_candidate_repo: Path) -> None:
    mods = list_available_candidate_modules(repo_root=synthetic_candidate_repo)
    assert "skill_library.candidates.cl_synthetic_rim_demo" in mods

    art = load_candidate_artifacts(
        "skill_library.candidates.cl_synthetic_rim_demo",
        repo_root=synthetic_candidate_repo,
        refresh=True,
    )
    assert not art.errors
    assert "g_synthetic_rim_outcome" in art.outcome_guards
    assert "g_unsafe_rim_crossing" in art.intent_guards
    assert "sk_lift_over_rim" in art.skills
    assert art.sources["g_unsafe_rim_crossing"].startswith(
        "skill_library.candidates.cl_synthetic_rim_demo.guards:"
    )


def test_lib_v0_isolated_from_unapproved_candidates() -> None:
    lib0 = SkillLibrary.load("lib.v0")
    assert lib0.candidate_modules == ()
    assert [g.guard_id for g in lib0.intent_guards] == ["g_proposal_freeze"]
    assert [g.guard_id for g in lib0.outcome_guards] == []
    assert [s.skill_id for s in lib0.skills] == ["sk_retreat_reobserve"]


def test_skill_library_load_adhoc_candidate_and_manifest_roundtrip(synthetic_candidate_repo: Path) -> None:
    lib_cand = SkillLibrary.load("candidate:cl_synthetic_rim_demo", repo_root=synthetic_candidate_repo)
    assert "skill_library.candidates.cl_synthetic_rim_demo" in lib_cand.candidate_modules

    # Ensure compiled candidate overrides builtin RimCrossingIntentGuard & LiftOverRimSkill
    rim_guard = next(g for g in lib_cand.intent_guards if g.guard_id == "g_unsafe_rim_crossing")
    rim_skill = next(s for s in lib_cand.skills if s.skill_id == "sk_lift_over_rim")
    assert rim_guard.__class__.__module__.startswith("skill_library.candidates.cl_synthetic_rim_demo")
    assert rim_skill.__class__.__module__.startswith("skill_library.candidates.cl_synthetic_rim_demo")
    assert any(g.guard_id == "g_synthetic_rim_outcome" for g in lib_cand.outcome_guards)

    # Persist as lib.v1 manifest and reload cleanly through SkillLibrary.load()
    versions_dir = synthetic_candidate_repo / "skill_library" / "versions"
    lib_v1 = SkillLibrary.from_ids(
        version="lib.v1",
        outcome_guard_ids=[g.guard_id for g in lib_cand.outcome_guards],
        intent_guard_ids=[g.guard_id for g in lib_cand.intent_guards],
        skill_ids=[s.skill_id for s in lib_cand.skills],
        candidate_modules=lib_cand.candidate_modules,
        repo_root=synthetic_candidate_repo,
    )
    mpath = lib_v1.save(versions_dir)
    raw = json.loads(mpath.read_text(encoding="utf-8"))
    assert raw["candidate_modules"] == ["skill_library.candidates.cl_synthetic_rim_demo"]
    assert raw["resolved_sources"]["g_unsafe_rim_crossing"].startswith(
        "skill_library.candidates.cl_synthetic_rim_demo"
    )

    reloaded = SkillLibrary.load("lib.v1", root=versions_dir, repo_root=synthetic_candidate_repo)
    reloaded_guard = next(g for g in reloaded.intent_guards if g.guard_id == "g_unsafe_rim_crossing")
    assert reloaded_guard.__class__.__module__.startswith(
        "skill_library.candidates.cl_synthetic_rim_demo"
    )
    assert any(g.guard_id == "g_synthetic_rim_outcome" for g in reloaded.outcome_guards)
