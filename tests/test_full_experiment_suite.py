"""End-to-end tests for canonical_5, manifest merging, heartbeat sweep, 7 ablations, kappa, and Figs 3-5 / Tables II-IV."""

from __future__ import annotations

import json
from pathlib import Path

from algosim.eval.ablations import compute_b_vs_bprime_kappa, run_ablation_suite, run_heartbeat_sweep
from algosim.eval.continual import run_continual_campaign
from algosim.eval.report_html import build_html_report
from algosim.eval.runner import merge_manifests, run_eval_matrix


def test_canonical5_merge_heartbeat_ablations_and_full_report(tmp_path: Path) -> None:
    # 1. Test canonical_5 dict-seed split + two sharded manifests -> merge_manifests
    m1 = run_eval_matrix(
        tasks=["put_bottles_into_dustbin"],
        groups=["A", "B", "Bprime", "F"],
        split="canonical_5",
        max_seeds_per_task=2,
        out_dir=tmp_path / "shard0",
        backend="mock",
        teacher_backend="mock",
        library_version="lib.v5",
        shadow_teacher_enabled=True,
        store_images=False,
    )
    m2 = run_eval_matrix(
        tasks=["fold_clothes"],
        groups=["A", "E", "F", "G"],
        split="canonical_5",
        max_seeds_per_task=2,
        out_dir=tmp_path / "shard1",
        backend="mock",
        teacher_backend="mock",
        library_version="lib.v5",
        shadow_teacher_enabled=True,
        store_images=False,
    )
    assert m1["episode_count"] == 8
    assert m2["episode_count"] == 8

    merged_path = tmp_path / "merged_manifest.json"
    merged = merge_manifests([tmp_path / "shard0/run_manifest.json", tmp_path / "shard1/run_manifest.json"], merged_path)
    assert merged["episode_count"] == 16
    assert set(merged["tasks"]) == {"put_bottles_into_dustbin", "fold_clothes"}

    # 2. Cohen's kappa between B and Bprime on overlapping segments
    kappa = compute_b_vs_bprime_kappa(merged)
    assert kappa["n_aligned_segments"] > 0
    assert -1.0 <= kappa["execution_status_kappa"] <= 1.0
    assert -1.0 <= kappa["intent_status_kappa"] <= 1.0

    # 3. Heartbeat sweep (Fig. 4 Pareto curve)
    hb = run_heartbeat_sweep(
        tasks=["put_bottles_into_dustbin"],
        heartbeat_values=(4, 8, 16, None),
        split="eval",
        max_seeds_per_task=2,
        out_dir=tmp_path / "hb",
        backend="mock",
        teacher_backend="mock",
        library_version="lib.v5",
    )
    assert [p["label"] for p in hb["points"]] == ["K4", "K8", "K16", "Kinf"]

    # 4. Full 7-component ablation suite (Table IV)
    abl = run_ablation_suite(
        tasks=["put_bottles_into_dustbin"],
        split="eval",
        max_seeds_per_task=2,
        out_dir=tmp_path / "abl",
        backend="mock",
        teacher_backend="mock",
        library_version="lib.v5",
    )
    assert len(abl["variants"]) == 7

    # 5. Continual learning with skill_recovery_rate & real-sim kwargs
    cont = run_continual_campaign(
        tasks=["put_bottles_into_dustbin"],
        rounds=2,
        explore_seeds_per_round=2,
        eval_seeds_per_task=2,
        out_dir=tmp_path / "cont",
        backend="mock",
        teacher_backend="mock",
        shadow_teacher_enabled=True,
    )
    assert len(cont["gated_curve"]) == 3

    # 6. Full report exports Figs 3-5 + Tables II-IV + HTML
    out_html = build_html_report(
        merged_path,
        continual_json=tmp_path / "cont/continual_results.json",
        heartbeat_json=tmp_path / "hb/heartbeat_sweep.json",
        ablations_json=tmp_path / "abl/ablations_results.json",
        out_dir=tmp_path / "report",
    )
    rep_dir = out_html.parent
    for fname in (
        "index.html",
        "summary_stats.json",
        "table_guard_fidelity.tex",
        "table_main.tex",
        "table_ablations.tex",
        "fig3_confusion.png",
        "fig4_pareto.png",
        "fig5_continual.png",
    ):
        assert (rep_dir / fname).exists(), f"Missing report artifact: {fname}"
    stats = json.loads((rep_dir / "summary_stats.json").read_text(encoding="utf-8"))
    assert "b_vs_bprime_kappa" in stats
