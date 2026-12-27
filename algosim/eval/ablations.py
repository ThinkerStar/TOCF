"""Heartbeat Sweep (Fig. 4), 7-Component Ablations (Table IV), and B vs B' Cohen's kappa (RQ5)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np

from ..core.records import load_records
from ..skills.library import DEFAULT_LIBRARY_ROOT, SkillLibrary
from .runner import extract_seed_id, load_seeds, run_single_episode
from .stats import bootstrap_ci, cohens_kappa, wilson_ci


def _summarize_episode_list(eps: Sequence[dict[str, Any]]) -> dict[str, Any]:
    valid = [e for e in eps if e.get("valid_for_success_rate")]
    succ = sum(1 for e in valid if e.get("native_success") is True)
    sr_m, sr_lo, sr_hi = wilson_ci(succ, len(valid))
    scores = [float(e.get("native_score") or 0.0) * 100.0 for e in valid]
    sc_m, sc_lo, sc_hi = bootstrap_ci(scores)
    calls = [int(e.get("teacher_calls", 0)) for e in eps]
    skills = [int(e.get("skill_uses", 0)) for e in eps]
    tok_tot = [
        (
            int((e.get("tokens") or {}).get("input", 0))
            + int((e.get("tokens") or {}).get("output", 0))
            + int((e.get("tokens") or {}).get("reasoning", 0))
        )
        / 1e6
        for e in eps
    ]
    wait_s = [float(e.get("llm_wait_s", 0.0)) for e in eps]
    cost = [float(e.get("cost_usd", 0.0)) for e in eps]
    return {
        "n_episodes": len(eps),
        "n_valid": len(valid),
        "native_success_pct": round(sr_m * 100.0, 1),
        "native_success_ci_pct": [round(sr_lo * 100.0, 1), round(sr_hi * 100.0, 1)],
        "score_mean": round(sc_m, 1),
        "score_ci": [round(sc_lo, 1), round(sc_hi, 1)],
        "teacher_calls_mean": round(float(np.mean(calls)), 2) if calls else 0.0,
        "skill_uses_mean": round(float(np.mean(skills)), 2) if skills else 0.0,
        "tokens_m_mean": round(float(np.mean(tok_tot)), 3) if tok_tot else 0.0,
        "llm_wait_s_mean": round(float(np.mean(wait_s)), 1) if wait_s else 0.0,
        "cost_usd_mean": round(float(np.mean(cost)), 3) if cost else 0.0,
    }


def run_heartbeat_sweep(
    *,
    tasks: Sequence[str],
    heartbeat_values: Sequence[Optional[int]] = (4, 8, 16, None),
    split: str = "eval",
    max_seeds_per_task: int = 10,
    out_dir: Path,
    backend: str = "mock",
    teacher_backend: str = "mock",
    library_version: str = "lib.v5",
    library_root: Optional[Path] = None,
    store_images: bool = False,
    robodojo_port: int = 19113,
    pi05_port: int = 8000,
    spawn_robodojo_server: bool = False,
    gpu_id: int = 0,
    resume: bool = False,
) -> dict[str, Any]:
    """Sweep Group F heartbeat interval K in {4, 8, 16, inf} for the Fig. 4 Pareto frontier."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    seeds_data = load_seeds()
    lib = SkillLibrary.load(library_version, root=library_root or DEFAULT_LIBRARY_ROOT)

    points: list[dict[str, Any]] = []
    for k_val in heartbeat_values:
        tag = f"K{k_val}" if k_val is not None else "Kinf"
        k_dir = out / tag
        eps: list[dict[str, Any]] = []
        for task_id in tasks:
            seed_list = [extract_seed_id(x) for x in seeds_data["tasks"][task_id][split][:max_seeds_per_task]]
            for seed in seed_list:
                ep_sum = k_dir / "F" / task_id / f"seed_{seed}" / "episode_summary.json"
                if resume and ep_sum.exists():
                    prev = json.loads(ep_sum.read_text(encoding="utf-8"))
                    if prev.get("complete"):
                        eps.append(prev)
                        continue
                summary = run_single_episode(
                    task_id=task_id,
                    group="F",
                    seed=seed,
                    split=split,
                    out_dir=k_dir,
                    backend=backend,
                    teacher_backend=teacher_backend,
                    library=lib,
                    shadow_teacher_enabled=False,
                    group_overrides={"heartbeat_k": k_val},
                    store_images=store_images,
                    robodojo_port=robodojo_port,
                    pi05_port=pi05_port,
                    spawn_robodojo_server=spawn_robodojo_server,
                    gpu_id=gpu_id,
                )
                eps.append(summary.to_dict())
        stats = _summarize_episode_list(eps)
        points.append({"label": tag, "heartbeat_k": k_val, **stats})

    result = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "backend": backend,
        "teacher_backend": teacher_backend,
        "split": split,
        "library_version": library_version,
        "tasks": list(tasks),
        "max_seeds_per_task": max_seeds_per_task,
        "points": points,
    }
    (out / "heartbeat_sweep.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return result


ABLATION_SPECS: list[dict[str, Any]] = [
    {"id": "F_full", "label": r"\textbf{F (Full TOCF, $K{=}8$)}", "overrides": {}},
    {"id": "F_no_intent", "label": r"F $-$ Intent Guards", "overrides": {"use_intent_guards": False}},
    {"id": "F_no_outcome", "label": r"F $-$ Outcome Guards", "overrides": {"use_outcome_guards": False}},
    {"id": "F_no_skills", "label": r"F $-$ Correction Skills (alarm $\to$ LLM)", "overrides": {"use_skills": False}},
    {"id": "F_no_heartbeat", "label": r"F $-$ Heartbeat ($K{=}\infty$)", "overrides": {"heartbeat_k": None, "use_event_audit": False}},
    {"id": "F_ungated", "label": r"F $-$ Write-Back Gates (ungated)", "overrides": {}, "use_ungated_lib": True},
    {"id": "F_stateless", "label": r"F with Stateless Teacher ($B'$)", "overrides": {"teacher_mode": "stateless"}},
]


def run_ablation_suite(
    *,
    tasks: Sequence[str],
    split: str = "eval",
    max_seeds_per_task: int = 10,
    out_dir: Path,
    backend: str = "mock",
    teacher_backend: str = "mock",
    library_version: str = "lib.v5",
    library_root: Optional[Path] = None,
    ungated_library_version: Optional[str] = None,
    ungated_library_root: Optional[Path] = None,
    alt_compiler_library_version: Optional[str] = None,
    alt_compiler_library_root: Optional[Path] = None,
    variants: Optional[Sequence[str]] = None,
    store_images: bool = False,
    robodojo_port: int = 19113,
    pi05_port: int = 8000,
    spawn_robodojo_server: bool = False,
    gpu_id: int = 0,
    resume: bool = False,
) -> dict[str, Any]:
    """Run Paper Table IV 7-component ablation suite on identical frozen held-out seeds."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    seeds_data = load_seeds()
    base_lib = SkillLibrary.load(library_version, root=library_root or DEFAULT_LIBRARY_ROOT)

    # Prepare ungated (polluted) library for the "F - Write-Back Gates" ablation row
    if ungated_library_version and ungated_library_root:
        ungated_lib = SkillLibrary.load(ungated_library_version, root=ungated_library_root)
    else:
        ungated_lib = SkillLibrary.from_ids(
            version=f"{base_lib.version}.ungated",
            outcome_guard_ids=[g.guard_id for g in base_lib.outcome_guards],
            intent_guard_ids=[g.guard_id for g in base_lib.intent_guards],
            skill_ids=[s.skill_id for s in base_lib.skills] + ["sk_unverified_polluted"],
            candidate_modules=base_lib.candidate_modules,
            metadata={"ungated": True, "parent_version": base_lib.version},
        )

    specs = list(ABLATION_SPECS)
    if alt_compiler_library_version:
        specs.append(
            {
                "id": "F_alt_compiler",
                "label": "F with Alternative Compiler",
                "overrides": {},
                "use_alt_lib": True,
            }
        )
    if variants:
        want = set(variants)
        specs = [s for s in specs if s["id"] in want]

    rows: list[dict[str, Any]] = []
    for spec in specs:
        vid = spec["id"]
        vdir = out / vid
        if spec.get("use_ungated_lib"):
            lib = ungated_lib
        elif spec.get("use_alt_lib") and alt_compiler_library_version:
            lib = SkillLibrary.load(
                alt_compiler_library_version, root=alt_compiler_library_root or library_root or DEFAULT_LIBRARY_ROOT
            )
        else:
            lib = base_lib

        eps: list[dict[str, Any]] = []
        for task_id in tasks:
            seed_list = [extract_seed_id(x) for x in seeds_data["tasks"][task_id][split][:max_seeds_per_task]]
            for seed in seed_list:
                ep_sum = vdir / "F" / task_id / f"seed_{seed}" / "episode_summary.json"
                if resume and ep_sum.exists():
                    prev = json.loads(ep_sum.read_text(encoding="utf-8"))
                    if prev.get("complete"):
                        eps.append(prev)
                        continue
                summary = run_single_episode(
                    task_id=task_id,
                    group="F",
                    seed=seed,
                    split=split,
                    out_dir=vdir,
                    backend=backend,
                    teacher_backend=teacher_backend,
                    library=lib,
                    shadow_teacher_enabled=False,
                    group_overrides=spec.get("overrides") or None,
                    store_images=store_images,
                    robodojo_port=robodojo_port,
                    pi05_port=pi05_port,
                    spawn_robodojo_server=spawn_robodojo_server,
                    gpu_id=gpu_id,
                )
                eps.append(summary.to_dict())
        stats = _summarize_episode_list(eps)
        rows.append({"id": vid, "label": spec["label"], "library_version": lib.version, **stats})

    result = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "backend": backend,
        "teacher_backend": teacher_backend,
        "split": split,
        "tasks": list(tasks),
        "max_seeds_per_task": max_seeds_per_task,
        "variants": rows,
    }
    (out / "ablations_results.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return result


def compute_b_vs_bprime_kappa(manifest: dict[str, Any]) -> dict[str, Any]:
    """Compute Cohen's kappa between Stateful (B) and Stateless (B') teachers on overlapping segments."""
    b_paths = [
        Path(ep["records_path"])
        for ep in manifest.get("episodes", [])
        if ep.get("group") == "B" and ep.get("records_path") and Path(ep["records_path"]).exists()
    ]
    bp_paths = [
        Path(ep["records_path"])
        for ep in manifest.get("episodes", [])
        if ep.get("group") == "Bprime" and ep.get("records_path") and Path(ep["records_path"]).exists()
    ]
    if not b_paths or not bp_paths:
        return {}

    def _index_records(paths: Sequence[Path]) -> dict[tuple[str, int, int], tuple[str, str]]:
        idx: dict[tuple[str, int, int], tuple[str, str]] = {}
        for r in load_records(paths):
            t = r.get("teacher") or {}
            ass = t.get("assessment") or {}
            if not ass:
                continue
            key = (str(r.get("task_id")), int(r.get("seed", 0)), int(r.get("segment_index", 0)))
            idx[key] = (
                str(ass.get("execution_status", "progressing")),
                str(ass.get("intent_status", "aligned")),
            )
        return idx

    b_map = _index_records(b_paths)
    bp_map = _index_records(bp_paths)
    common = sorted(set(b_map) & set(bp_map))
    if not common:
        return {}
    exec_a = [b_map[k][0] for k in common]
    exec_b = [bp_map[k][0] for k in common]
    int_a = [b_map[k][1] for k in common]
    int_b = [bp_map[k][1] for k in common]
    return {
        "n_aligned_segments": len(common),
        "execution_status_kappa": cohens_kappa(exec_a, exec_b),
        "intent_status_kappa": cohens_kappa(int_a, int_b),
    }
