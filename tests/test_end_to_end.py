"""Tests for Outcome/Intent Guards, SkillLibrary, all 9 groups, 5-Gate Write-Back, and Stats."""

from pathlib import Path
import numpy as np

from algosim.compiler.replay_eval import evaluate_guards_offline
from algosim.compiler.run_compiler import compile_next_library_version
from algosim.compiler.writeback_gate import verify_writeback
from algosim.core.records import load_records
from algosim.eval.continual import run_continual_campaign
from algosim.eval.report_html import build_html_report
from algosim.eval.runner import run_eval_matrix
from algosim.eval.stats import cohens_kappa, paired_mcnemar, paired_wilcoxon, summarize_campaign, wilson_ci
from algosim.guards.aggregate import aggregate_guards
from algosim.guards.builtin_v0 import ProposalFreezeGuard
from algosim.skills.library import SkillLibrary
from algosim.types import GuardInput


def test_freeze_guard_triggers_on_static_proposal() -> None:
    fk_static = {"left": np.zeros((50, 7), dtype=np.float32), "right": np.zeros((50, 7), dtype=np.float32)}
    prop = np.zeros((50, 14), dtype=np.float32)
    res = aggregate_guards(
        GuardInput(task_id="fold_clothes", task_instruction="Fold", proposal=prop, proposal_fk=fk_static),
        intent_guards=(ProposalFreezeGuard(),),
    )
    assert res["intent"]["label"] == "misaligned"
    assert res["intent"]["type"] == "no_progress"


def test_all_nine_groups_run_and_generate_html_and_latex(tmp_path: Path) -> None:
    manifest = run_eval_matrix(
        tasks=["put_bottles_into_dustbin", "classify_objects"],
        groups=["A", "B", "Bprime", "C", "D", "E", "F", "G", "Gplus"],
        split="eval",
        max_seeds_per_task=4,
        out_dir=tmp_path / "matrix",
        backend="mock",
        teacher_backend="mock",
        shadow_teacher_enabled=True,
        store_images=True,
    )
    summary = summarize_campaign(manifest)
    groups = summary["groups"]
    assert set(groups.keys()) == {"A", "B", "Bprime", "C", "D", "E", "F", "G", "Gplus"}
    # Group F with lib.v5 must use substantially fewer teacher calls than Group B!
    assert groups["F"]["teacher_calls_mean"] < groups["B"]["teacher_calls_mean"]
    # Group F must beat pure student Group A in native success or equal it
    assert groups["F"]["native_success_pct"] >= groups["A"]["native_success_pct"]
    # Shadow teacher guard fidelity populated
    gf = summary["guard_fidelity"]
    assert gf["records_evaluated"] > 0
    assert gf["combined"]["recall"] >= 0.80

    html_path = build_html_report(tmp_path / "matrix/run_manifest.json", out_dir=tmp_path / "report")
    assert html_path.exists()
    assert (tmp_path / "report/table_main.tex").exists()
    assert (tmp_path / "report/fig4_pareto.png").exists()


def test_five_gate_writeback_rejects_polluted_skill() -> None:
    prev = SkillLibrary.default_v0()
    polluted = SkillLibrary.from_ids(
        "lib.bad",
        intent_guard_ids=("g_proposal_freeze",),
        skill_ids=("sk_retreat_reobserve", "sk_unverified_polluted"),
    )
    rep_gated = verify_writeback(
        prev_lib=prev,
        candidate_lib=polluted,
        clusters=[],
        replay_records=[],
        unit_test_fn=lambda lib: (False, "polluted skill failed postcondition"),
        ungated=False,
    )
    assert rep_gated.accepted is False
    assert "gate2_unit_tests" in rep_gated.reason

    rep_ungated = verify_writeback(
        prev_lib=prev,
        candidate_lib=polluted,
        clusters=[],
        replay_records=[],
        unit_test_fn=lambda lib: (False, "polluted skill failed postcondition"),
        ungated=True,
    )
    assert rep_ungated.accepted is True


def test_continual_campaign_reduces_calls_and_blocks_pollution(tmp_path: Path) -> None:
    res = run_continual_campaign(
        tasks=["put_bottles_into_dustbin", "classify_objects"],
        rounds=3,
        explore_seeds_per_round=3,
        eval_seeds_per_task=4,
        out_dir=tmp_path / "cont",
        backend="mock",
        teacher_backend="mock",
        store_images=False,
    )
    gated = res["gated_curve"]
    ungated = res["ungated_curve"]
    assert len(gated) == 4
    # Teacher calls should decrease from lib.v0 to lib.v3
    assert gated[-1]["mean_teacher_calls"] <= gated[0]["mean_teacher_calls"]
    # Gated success should remain at or above ungated polluted library
    assert gated[-1]["native_success_rate"] >= ungated[-1]["native_success_rate"]


def test_statistical_primitives() -> None:
    m, lo, hi = wilson_ci(8, 10)
    assert 0.4 < lo < m < hi <= 1.0
    mc = paired_mcnemar([True, True, True, False], [False, False, True, False])
    assert mc["a_only"] == 2 and mc["b_only"] == 0
    wx = paired_wilcoxon([1.0, 2.0, 1.0, 2.0], [5.0, 6.0, 5.0, 6.0])
    assert wx["a_median"] < wx["b_median"]
    assert cohens_kappa(["ok", "failed", "ok"], ["ok", "failed", "ok"]) == 1.0
