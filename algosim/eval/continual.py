"""RQ4 Continual Learning & Write-Back Gating Campaign (lib.v0 -> lib.v5 + Ungated pollution ablation)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np

from ..compiler.replay_eval import evaluate_guards_offline
from ..compiler.run_compiler import compile_next_library_version
from ..core.records import load_records
from ..skills.library import SkillLibrary
from .runner import extract_seed_id, load_seeds, run_single_episode


def _compute_skill_recovery_rate(records: Sequence[dict[str, Any]]) -> Optional[float]:
    """Fraction of skill invocations whose post-segment teacher/next status is recovered/progressing."""
    total_skill_segs = 0
    recovered = 0
    for rec in records:
        fd = rec.get("final_decision") or {}
        if fd.get("source") != "guard_skill":
            continue
        total_skill_segs += 1
        post = rec.get("post") or {}
        nxt = post.get("next_execution_status_from_teacher")
        if nxt in ("recovered", "progressing") or (nxt is None and post.get("episode_native_success") is True):
            recovered += 1
    if total_skill_segs == 0:
        return None
    return round(recovered / float(total_skill_segs), 4)


def _eval_library_on_seeds(
    *,
    library: SkillLibrary,
    tasks: Sequence[str],
    group: str,
    seeds_by_task: dict[str, list[int]],
    split: str,
    out_dir: Path,
    backend: str,
    teacher_backend: str,
    store_images: bool,
    shadow_teacher_enabled: bool = True,
    robodojo_port: int = 19113,
    pi05_port: int = 8000,
    spawn_robodojo_server: bool = False,
    gpu_id: int = 0,
    resume: bool = False,
) -> dict[str, Any]:
    eps = []
    for task_id in tasks:
        for seed in seeds_by_task[task_id]:
            ep_summary_path = out_dir / group / task_id / f"seed_{int(seed)}" / "episode_summary.json"
            if resume and ep_summary_path.exists():
                prev = json.loads(ep_summary_path.read_text(encoding="utf-8"))
                if prev.get("complete"):
                    eps.append(prev)
                    continue
            s = run_single_episode(
                task_id=task_id,
                group=group,
                seed=int(seed),
                split=split,
                out_dir=out_dir,
                backend=backend,
                teacher_backend=teacher_backend,
                library=library,
                shadow_teacher_enabled=(shadow_teacher_enabled and group == "F"),
                store_images=store_images,
                robodojo_port=robodojo_port,
                pi05_port=pi05_port,
                spawn_robodojo_server=spawn_robodojo_server,
                gpu_id=gpu_id,
            )
            eps.append(s.to_dict())
    valid = [e for e in eps if e["valid_for_success_rate"]]
    sr = float(np.mean([1.0 if e["native_success"] else 0.0 for e in valid])) if valid else 0.0
    score = float(np.mean([float(e["native_score"] or 0.0) for e in valid])) if valid else 0.0
    calls = float(np.mean([e["teacher_calls"] for e in eps])) if eps else 0.0
    skills = float(np.mean([e["skill_uses"] for e in eps])) if eps else 0.0
    recs = load_records([out_dir / group])
    guard_eval = evaluate_guards_offline(library, recs, use_cached_guards=True) if recs else {}
    return {
        "version": library.version,
        "group": group,
        "episodes": len(eps),
        "n_valid": len(valid),
        "native_success_rate": round(sr, 4),
        "mean_score": round(score, 4),
        "mean_teacher_calls": round(calls, 3),
        "mean_skill_uses": round(skills, 3),
        "skill_recovery_rate": _compute_skill_recovery_rate(recs),
        "guard_count": len(library.outcome_guards) + len(library.intent_guards),
        "skill_count": len(library.skills),
        "candidate_modules": list(library.candidate_modules),
        "guard_recall": (guard_eval.get("combined") or {}).get("recall"),
        "guard_far": (guard_eval.get("combined") or {}).get("far"),
        "guard_hard_far": (guard_eval.get("hard_alarm") or {}).get("far"),
    }


def run_continual_campaign(
    *,
    tasks: Sequence[str],
    rounds: int = 5,
    explore_seeds_per_round: int = 6,
    eval_seeds_per_task: int = 10,
    out_dir: Path,
    backend: str = "mock",
    teacher_backend: str = "mock",
    use_codex_cli: bool = False,
    use_candidates: bool = False,
    store_images: bool = False,
    shadow_teacher_enabled: bool = True,
    robodojo_port: int = 19113,
    pi05_port: int = 8000,
    spawn_robodojo_server: bool = False,
    gpu_id: int = 0,
    existing_val_records_dir: Optional[Path] = None,
    resume: bool = False,
) -> dict[str, Any]:
    """Run gated (lib.v0..vK) and ungated pollution ablation curves on identical frozen D_eval."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    lib_root = out / "libraries"
    seeds_data = load_seeds()

    eval_seeds = {
        t: [extract_seed_id(x) for x in seeds_data["tasks"][t]["eval"][:eval_seeds_per_task]]
        for t in tasks
    }
    val_seeds = {
        t: [extract_seed_id(x) for x in seeds_data["tasks"][t]["exp_val"][:5]]
        for t in tasks
    }

    # Reuse pre-collected exp_val teacher records if supplied, otherwise collect via Group B
    if existing_val_records_dir and Path(existing_val_records_dir).exists():
        replay_val_records = load_records([Path(existing_val_records_dir)])
    else:
        val_dir = out / "exp_val_teacher"
        for t in tasks:
            for s in val_seeds[t]:
                ep_sum = val_dir / "B" / t / f"seed_{int(s)}" / "episode_summary.json"
                if resume and ep_sum.exists() and json.loads(ep_sum.read_text(encoding="utf-8")).get("complete"):
                    continue
                run_single_episode(
                    task_id=t,
                    group="B",
                    seed=int(s),
                    split="exp_val",
                    out_dir=val_dir,
                    backend=backend,
                    teacher_backend=teacher_backend,
                    store_images=False,
                    robodojo_port=robodojo_port,
                    pi05_port=pi05_port,
                    spawn_robodojo_server=spawn_robodojo_server,
                    gpu_id=gpu_id,
                )
        replay_val_records = load_records([val_dir / "B"])

    gated_lib = SkillLibrary.default_v0()
    gated_lib.save(lib_root / "gated")
    ungated_lib = SkillLibrary.default_v0()
    ungated_lib.save(lib_root / "ungated")

    gated_curve: list[dict[str, Any]] = []
    ungated_curve: list[dict[str, Any]] = []
    c_only_curve: list[dict[str, Any]] = []
    writeback_reports: list[dict[str, Any]] = []

    common_eval_kw = dict(
        tasks=tasks,
        seeds_by_task=eval_seeds,
        split="eval",
        backend=backend,
        teacher_backend=teacher_backend,
        shadow_teacher_enabled=shadow_teacher_enabled,
        robodojo_port=robodojo_port,
        pi05_port=pi05_port,
        spawn_robodojo_server=spawn_robodojo_server,
        gpu_id=gpu_id,
        resume=resume,
    )

    # Round 0 baseline evaluation on D_eval
    gated_curve.append(
        _eval_library_on_seeds(
            library=gated_lib,
            group="F",
            out_dir=out / "eval_gated_r0",
            store_images=store_images,
            **common_eval_kw,
        )
    )
    ungated_curve.append(dict(gated_curve[-1]))
    c_only_curve.append(
        _eval_library_on_seeds(
            library=gated_lib,
            group="C",
            out_dir=out / "eval_C_r0",
            store_images=False,
            **common_eval_kw,
        )
    )

    accumulated_explore_records: list[dict[str, Any]] = []
    for r in range(1, int(rounds) + 1):
        round_exp_dir = out / f"explore_r{r}"
        # Round 1 harvests with Group B (initial teacher exploration);
        # subsequent rounds harvest with Group F (continual online exploration)
        explore_group = "B" if r == 1 else "F"
        exp_overrides = {"heartbeat_k": 2} if explore_group == "F" else None
        for t in tasks:
            all_train = [extract_seed_id(x) for x in seeds_data["tasks"][t]["exp_train"]]
            start = (r - 1) * explore_seeds_per_round
            batch_seeds = all_train[start : start + explore_seeds_per_round]
            for s in batch_seeds:
                ep_sum = round_exp_dir / explore_group / t / f"seed_{int(s)}" / "episode_summary.json"
                if resume and ep_sum.exists() and json.loads(ep_sum.read_text(encoding="utf-8")).get("complete"):
                    continue
                run_single_episode(
                    task_id=t,
                    group=explore_group,
                    seed=int(s),
                    split="exp_train",
                    out_dir=round_exp_dir,
                    backend=backend,
                    teacher_backend=teacher_backend,
                    library=gated_lib,
                    group_overrides=exp_overrides,
                    store_images=False,
                    robodojo_port=robodojo_port,
                    pi05_port=pi05_port,
                    spawn_robodojo_server=spawn_robodojo_server,
                    gpu_id=gpu_id,
                )
        new_recs = load_records([round_exp_dir / explore_group])
        accumulated_explore_records.extend(new_recs)

        # Online mini-validation callback (Gate 4)
        def _online_mini_val(cand_lib: SkillLibrary) -> float:
            res = _eval_library_on_seeds(
                library=cand_lib,
                tasks=tasks[:1],
                group="F",
                seeds_by_task={tasks[0]: val_seeds[tasks[0]]},
                split="exp_val",
                out_dir=out / f"minival_r{r}_{cand_lib.version}",
                backend=backend,
                teacher_backend=teacher_backend,
                store_images=False,
                shadow_teacher_enabled=False,
                robodojo_port=robodojo_port,
                pi05_port=pi05_port,
                spawn_robodojo_server=spawn_robodojo_server,
                gpu_id=gpu_id,
                resume=resume,
            )
            return res["native_success_rate"]

        # 1. Gated write-back (5-Gate Filter)
        gated_lib, g_rep, _ = compile_next_library_version(
            prev_lib=gated_lib,
            target_version=f"lib.v{r}",
            explore_records=accumulated_explore_records,
            replay_val_records=replay_val_records,
            min_support=2,
            max_new_clusters_per_round=1,
            online_val_fn=_online_mini_val,
            ungated=False,
            use_codex_cli=use_codex_cli,
            use_candidates=use_candidates,
            library_root=lib_root / "gated",
        )
        writeback_reports.append({"round": r, "gated": g_rep.to_dict()})

        # 2. Ungated write-back ablation (bypasses gates -> demonstrates pollution!)
        ungated_lib, u_rep, _ = compile_next_library_version(
            prev_lib=ungated_lib,
            target_version=f"lib.u{r}",
            explore_records=accumulated_explore_records,
            replay_val_records=replay_val_records,
            min_support=2,
            max_new_clusters_per_round=1,
            online_val_fn=None,
            ungated=True,
            use_codex_cli=False,
            library_root=lib_root / "ungated",
        )
        writeback_reports[-1]["ungated"] = u_rep.to_dict()

        # Re-evaluate all frozen snapshots on identical D_eval
        gated_curve.append(
            _eval_library_on_seeds(
                library=gated_lib,
                group="F",
                out_dir=out / f"eval_gated_r{r}",
                store_images=store_images,
                **common_eval_kw,
            )
        )
        ungated_curve.append(
            _eval_library_on_seeds(
                library=ungated_lib,
                group="F",
                out_dir=out / f"eval_ungated_r{r}",
                store_images=False,
                **common_eval_kw,
            )
        )
        c_only_curve.append(
            _eval_library_on_seeds(
                library=gated_lib,
                group="C",
                out_dir=out / f"eval_C_r{r}",
                store_images=False,
                **common_eval_kw,
            )
        )

    result = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "backend": backend,
        "teacher_backend": teacher_backend,
        "tasks": list(tasks),
        "rounds": rounds,
        "eval_seeds_per_task": eval_seeds_per_task,
        "gated_curve": gated_curve,
        "ungated_curve": ungated_curve,
        "c_only_curve": c_only_curve,
        "writeback_reports": writeback_reports,
    }
    (out / "continual_results.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return result
