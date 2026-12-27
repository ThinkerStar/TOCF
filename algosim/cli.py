"""Unified Command-Line Interface for TOCF (Teach Once, Compile Forever) Simulation Framework."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
from pathlib import Path

from .compiler.replay_eval import evaluate_guards_offline
from .compiler.run_compiler import compile_next_library_version
from .core.records import load_records
from .eval.ablations import run_ablation_suite, run_heartbeat_sweep
from .eval.continual import run_continual_campaign
from .eval.report_html import build_html_report
from .eval.runner import REPO_ROOT, merge_manifests, run_eval_matrix, run_single_episode
from .eval.stats import render_latex_ablation_table, summarize_campaign
from .skills.library import DEFAULT_LIBRARY_ROOT, SkillLibrary
from .teachers.relay_probe import run_relay_probe
from .teachers.relay_stateless import load_relay_env


def _cmd_check_env(_args: argparse.Namespace) -> int:
    robodojo_dir = REPO_ROOT / "third_party/RoboDojo"
    gap_dir = REPO_ROOT / "third_party/GPT-as-Policy"
    env_py = os.environ.get("ROBODOJO_PYTHON")
    conda_candidates = [
        Path(env_py).expanduser() if env_py else None,
        Path.home() / "miniconda3/envs/RoboDojo/bin/python",
        Path.home() / "anaconda3/envs/RoboDojo/bin/python",
    ]
    conda_py = next((p for p in conda_candidates if p is not None and p.exists()), None)
    relay_env = load_relay_env()
    has_api_creds = bool(
        (os.environ.get("OPENAI_API_KEY") or relay_env.get("OPENAI_API_KEY") or os.environ.get("RELAY_API_KEY") or relay_env.get("RELAY_API_KEY"))
    )
    openpi_src = (
        Path(os.environ["OPENPI_CLIENT_SRC"])
        if os.environ.get("OPENPI_CLIENT_SRC")
        else robodojo_dir / "XPolicyLab/policy/Pi_05/openpi/packages/openpi-client/src"
    )
    status = {
        "repo_root": str(REPO_ROOT),
        "third_party_robodojo_cloned": robodojo_dir.exists(),
        "robodojo_assets_ready": (robodojo_dir / "Assets/Robots").exists(),
        "robodojo_conda_env_ready": conda_py is not None,
        "third_party_gpt_as_policy_cloned": gap_dir.exists(),
        "canonical_cases_present": (gap_dir / "public_results/evaluation_cases.json").exists(),
        "codex_cli_installed": shutil.which("codex") is not None,
        "teacher_api_configured": has_api_creds,
        "openpi_client_available": importlib.util.find_spec("openpi_client") is not None or openpi_src.exists(),
    }
    print(json.dumps(status, indent=2, ensure_ascii=False))
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    summary = run_single_episode(
        task_id=args.task,
        group=args.group,
        seed=args.seed,
        split=args.split,
        out_dir=Path(args.out),
        backend=args.backend,
        teacher_backend=args.teacher,
        library_version=args.lib,
        library_root=Path(args.lib_root) if args.lib_root else None,
        shadow_teacher_enabled=args.shadow_teacher,
        store_images=not args.no_images,
        robodojo_port=args.robodojo_port,
        pi05_port=args.pi05_port,
        spawn_robodojo_server=args.spawn_server,
        gpu_id=args.gpu,
    )
    print(json.dumps(summary.to_dict(), indent=2, ensure_ascii=False))
    return 0


def _cmd_eval_matrix(args: argparse.Namespace) -> int:
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    groups = [g.strip() for g in args.groups.split(",") if g.strip()]
    manifest = run_eval_matrix(
        tasks=tasks,
        groups=groups,
        split=args.split,
        max_seeds_per_task=args.seeds,
        out_dir=Path(args.out),
        backend=args.backend,
        teacher_backend=args.teacher,
        library_version=args.lib,
        library_root=Path(args.lib_root) if args.lib_root else None,
        shadow_teacher_enabled=not args.no_shadow,
        store_images=not args.no_images,
        robodojo_port=args.robodojo_port,
        pi05_port=args.pi05_port,
        spawn_robodojo_server=args.spawn_server,
        gpu_id=args.gpu,
        seed_offset=args.seed_offset,
        resume=args.resume,
    )
    summary = summarize_campaign(manifest)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


def _cmd_merge_manifests(args: argparse.Namespace) -> int:
    paths = [Path(p.strip()) for p in args.manifests.split(",") if p.strip()]
    merged = merge_manifests(paths, Path(args.out))
    summary = summarize_campaign(merged)
    print(json.dumps({"merged_episodes": merged["episode_count"], "out": args.out, "summary": summary}, indent=2, ensure_ascii=False))
    return 0


def _cmd_compile(args: argparse.Namespace) -> int:
    prev_lib = SkillLibrary.load(args.prev_lib, root=Path(args.lib_root) if args.lib_root else DEFAULT_LIBRARY_ROOT)
    exp_recs = load_records([Path(args.records)])
    val_recs = load_records([Path(args.val_records)]) if args.val_records else exp_recs
    new_lib, report, clusters = compile_next_library_version(
        prev_lib=prev_lib,
        target_version=args.target_lib,
        explore_records=exp_recs,
        replay_val_records=val_recs,
        min_support=args.min_support,
        max_new_clusters_per_round=args.max_clusters,
        ungated=args.ungated,
        use_codex_cli=args.codex_cli,
        use_candidates=args.use_candidates,
        allow_guard_only_untrusted=args.allow_guard_only,
        library_root=Path(args.lib_root) if args.lib_root else DEFAULT_LIBRARY_ROOT,
    )
    replay = evaluate_guards_offline(new_lib, val_recs) if val_recs else {}
    print(
        json.dumps(
            {
                "compiled_clusters": [c.cluster_id for c in clusters],
                "writeback_report": report.to_dict(),
                "active_library": new_lib.to_manifest(),
                "offline_replay": replay,
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


def _cmd_continual(args: argparse.Namespace) -> int:
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    res = run_continual_campaign(
        tasks=tasks,
        rounds=args.rounds,
        explore_seeds_per_round=args.explore_per_round,
        eval_seeds_per_task=args.eval_seeds,
        out_dir=Path(args.out),
        backend=args.backend,
        teacher_backend=args.teacher,
        use_codex_cli=args.codex_cli,
        use_candidates=args.use_candidates,
        store_images=not args.no_images,
        shadow_teacher_enabled=not args.no_shadow,
        robodojo_port=args.robodojo_port,
        pi05_port=args.pi05_port,
        spawn_robodojo_server=args.spawn_server,
        gpu_id=args.gpu,
        existing_val_records_dir=Path(args.val_records) if args.val_records else None,
        resume=args.resume,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


def _cmd_sweep_heartbeat(args: argparse.Namespace) -> int:
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    k_vals = [None if x.strip().lower() in ("inf", "none") else int(x.strip()) for x in args.k_values.split(",") if x.strip()]
    res = run_heartbeat_sweep(
        tasks=tasks,
        heartbeat_values=k_vals,
        split=args.split,
        max_seeds_per_task=args.seeds,
        out_dir=Path(args.out),
        backend=args.backend,
        teacher_backend=args.teacher,
        library_version=args.lib,
        library_root=Path(args.lib_root) if args.lib_root else None,
        store_images=not args.no_images,
        robodojo_port=args.robodojo_port,
        pi05_port=args.pi05_port,
        spawn_robodojo_server=args.spawn_server,
        gpu_id=args.gpu,
        resume=args.resume,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


def _cmd_run_ablations(args: argparse.Namespace) -> int:
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    variants = [v.strip() for v in args.variants.split(",") if v.strip()] if args.variants else None
    res = run_ablation_suite(
        tasks=tasks,
        split=args.split,
        max_seeds_per_task=args.seeds,
        out_dir=Path(args.out),
        backend=args.backend,
        teacher_backend=args.teacher,
        library_version=args.lib,
        library_root=Path(args.lib_root) if args.lib_root else None,
        ungated_library_version=args.ungated_lib,
        ungated_library_root=Path(args.ungated_lib_root) if args.ungated_lib_root else None,
        alt_compiler_library_version=args.alt_lib,
        alt_compiler_library_root=Path(args.alt_lib_root) if args.alt_lib_root else None,
        variants=variants,
        store_images=not args.no_images,
        robodojo_port=args.robodojo_port,
        pi05_port=args.pi05_port,
        spawn_robodojo_server=args.spawn_server,
        gpu_id=args.gpu,
        resume=args.resume,
    )
    tex = render_latex_ablation_table(res)
    if tex:
        (Path(args.out) / "table_ablations.tex").write_text(tex, encoding="utf-8")
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


def _cmd_probe(args: argparse.Namespace) -> int:
    recs = load_records([Path(args.records)])[: args.count]
    rep = run_relay_probe(recs, expected_model=args.expected_model, out_path=Path(args.out) if args.out else None)
    print(json.dumps(rep, indent=2, ensure_ascii=False))
    return 0 if rep["passed"] else 2


def _cmd_report(args: argparse.Namespace) -> int:
    out_html = build_html_report(
        Path(args.manifest),
        continual_json=Path(args.continual) if args.continual else None,
        heartbeat_json=Path(args.heartbeat) if args.heartbeat else None,
        ablations_json=Path(args.ablations) if args.ablations else None,
        out_dir=Path(args.out) if args.out else None,
    )
    print(f"Generated HTML report: {out_html}")
    return 0


def _add_sim_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--backend", choices=["mock", "robodojo"], default="mock")
    p.add_argument("--teacher", choices=["mock", "relay"], default="mock")
    p.add_argument("--no-images", action="store_true")
    p.add_argument("--robodojo-port", type=int, default=19113)
    p.add_argument("--pi05-port", type=int, default=8000)
    p.add_argument("--spawn-server", action="store_true")
    p.add_argument("--gpu", type=int, default=0)


def main() -> None:
    parser = argparse.ArgumentParser(prog="tocf", description="TOCF (Teach Once, Compile Forever) Simulation Framework CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_chk = sub.add_parser("check-env", help="Check RoboDojo, GPT-as-Policy, Codex CLI, and Teacher API readiness")
    p_chk.set_defaults(func=_cmd_check_env)

    p_run = sub.add_parser("run", help="Run a single RoboDojo episode")
    p_run.add_argument("--task", default="put_bottles_into_dustbin")
    p_run.add_argument("--group", default="F")
    p_run.add_argument("--seed", type=int, default=0)
    p_run.add_argument("--split", default="eval")
    p_run.add_argument("--out", default="logs/single")
    p_run.add_argument("--lib", default=None)
    p_run.add_argument("--lib-root", default=None)
    p_run.add_argument("--shadow-teacher", action="store_true")
    _add_sim_args(p_run)
    p_run.set_defaults(func=_cmd_run)

    p_mat = sub.add_parser("eval-matrix", help="Run paired multi-group evaluation matrix on frozen seeds")
    p_mat.add_argument("--tasks", default="put_bottles_into_dustbin,classify_objects,cover_blocks,general_pickup")
    p_mat.add_argument("--groups", default="A,B,Bprime,C,D,E,F,G,Gplus")
    p_mat.add_argument("--split", default="eval")
    p_mat.add_argument("--seeds", type=int, default=10)
    p_mat.add_argument("--out", default="logs/eval_matrix")
    p_mat.add_argument("--lib", default=None)
    p_mat.add_argument("--lib-root", default=None)
    p_mat.add_argument("--no-shadow", action="store_true")
    p_mat.add_argument("--seed-offset", type=int, default=0)
    p_mat.add_argument("--resume", action="store_true")
    _add_sim_args(p_mat)
    p_mat.set_defaults(func=_cmd_eval_matrix)

    p_mrg = sub.add_parser("merge-manifests", help="Merge multi-GPU run_manifest.json files into one unified manifest")
    p_mrg.add_argument("--manifests", required=True, help="Comma-separated paths to run_manifest.json files")
    p_mrg.add_argument("--out", required=True, help="Output merged run_manifest.json path")
    p_mrg.set_defaults(func=_cmd_merge_manifests)

    p_cmp = sub.add_parser("compile", help="Offline compile dr.v1 records into next SkillLibrary version")
    p_cmp.add_argument("--records", required=True)
    p_cmp.add_argument("--val-records", default=None)
    p_cmp.add_argument("--prev-lib", default="lib.v0")
    p_cmp.add_argument("--target-lib", default="lib.v1")
    p_cmp.add_argument("--lib-root", default=None)
    p_cmp.add_argument("--min-support", type=int, default=3)
    p_cmp.add_argument("--max-clusters", type=int, default=3)
    p_cmp.add_argument("--ungated", action="store_true")
    p_cmp.add_argument("--codex-cli", action="store_true")
    p_cmp.add_argument("--use-candidates", action="store_true")
    p_cmp.add_argument("--allow-guard-only", action="store_true")
    p_cmp.set_defaults(func=_cmd_compile)

    p_cont = sub.add_parser("continual", help="Run RQ4 continual learning (lib.v0->vK) + ungated pollution ablation")
    p_cont.add_argument("--tasks", default="put_bottles_into_dustbin,classify_objects,cover_blocks,general_pickup")
    p_cont.add_argument("--rounds", type=int, default=5)
    p_cont.add_argument("--explore-per-round", type=int, default=4)
    p_cont.add_argument("--eval-seeds", type=int, default=8)
    p_cont.add_argument("--out", default="logs/continual")
    p_cont.add_argument("--codex-cli", action="store_true")
    p_cont.add_argument("--use-candidates", action="store_true")
    p_cont.add_argument("--no-shadow", action="store_true")
    p_cont.add_argument("--val-records", default=None, help="Reuse pre-collected exp_val Group B records")
    p_cont.add_argument("--resume", action="store_true")
    _add_sim_args(p_cont)
    p_cont.set_defaults(func=_cmd_continual)

    p_hb = sub.add_parser("sweep-heartbeat", help="Run Fig. 4 Group F heartbeat sweep K in {4, 8, 16, inf}")
    p_hb.add_argument("--tasks", default="put_bottles_into_dustbin,classify_objects,cover_blocks,general_pickup")
    p_hb.add_argument("--k-values", default="4,8,16,inf")
    p_hb.add_argument("--split", default="eval")
    p_hb.add_argument("--seeds", type=int, default=10)
    p_hb.add_argument("--out", default="logs/heartbeat_sweep")
    p_hb.add_argument("--lib", default="lib.v5")
    p_hb.add_argument("--lib-root", default=None)
    p_hb.add_argument("--resume", action="store_true")
    _add_sim_args(p_hb)
    p_hb.set_defaults(func=_cmd_sweep_heartbeat)

    p_abl = sub.add_parser("run-ablations", help="Run Table IV 7-component ablation suite on frozen held-out seeds")
    p_abl.add_argument("--tasks", default="put_bottles_into_dustbin,classify_objects,cover_blocks,general_pickup")
    p_abl.add_argument("--split", default="eval")
    p_abl.add_argument("--seeds", type=int, default=10)
    p_abl.add_argument("--out", default="logs/ablations")
    p_abl.add_argument("--lib", default="lib.v5")
    p_abl.add_argument("--lib-root", default=None)
    p_abl.add_argument("--ungated-lib", default=None)
    p_abl.add_argument("--ungated-lib-root", default=None)
    p_abl.add_argument("--alt-lib", default=None)
    p_abl.add_argument("--alt-lib-root", default=None)
    p_abl.add_argument("--variants", default=None, help="Optional comma-separated subset of ablation IDs")
    p_abl.add_argument("--resume", action="store_true")
    _add_sim_args(p_abl)
    p_abl.set_defaults(func=_cmd_run_ablations)

    p_prb = sub.add_parser("probe", help="Run daily 20-case relay model-identity audit")
    p_prb.add_argument("--records", required=True)
    p_prb.add_argument("--expected-model", default="gpt-6.3-astra")
    p_prb.add_argument("--count", type=int, default=20)
    p_prb.add_argument("--out", default=None)
    p_prb.set_defaults(func=_cmd_probe)

    p_rep = sub.add_parser("report", help="Generate HTML viewer, Figs 3-5, and LaTeX Tables II-IV")
    p_rep.add_argument("--manifest", required=True)
    p_rep.add_argument("--continual", default=None)
    p_rep.add_argument("--heartbeat", default=None)
    p_rep.add_argument("--ablations", default=None)
    p_rep.add_argument("--out", default=None)
    p_rep.set_defaults(func=_cmd_report)

    args = parser.parse_args()
    raise SystemExit(args.func(args))


if __name__ == "__main__":
    main()
