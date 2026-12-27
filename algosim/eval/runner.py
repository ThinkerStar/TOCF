"""Batch campaign orchestrator across RoboDojo tasks, experimental groups (A-G+), and frozen seeds."""

from __future__ import annotations

import json
import platform
import time
from pathlib import Path
from typing import Any, Optional, Sequence

import yaml

from ..compiler.replay_eval import evaluate_guards_offline
from ..core.loop import EpisodeRunner, EpisodeSummary, GroupConfig
from ..core.records import current_git_commit, load_records
from ..envs.base import SimEmbodiment
from ..envs.mock_robodojo import MockRoboDojoEmbodiment
from ..envs.robodojo_rpc import RoboDojoRpcEmbodiment
from ..policies.base import StudentPolicy
from ..policies.mock_student import MockPi05StudentPolicy
from ..policies.openpi_client import OpenPiStudentPolicy
from ..skills.library import DEFAULT_LIBRARY_ROOT, SkillLibrary
from ..teachers.base import TeacherSupervisor
from ..teachers.codex_stateful import StatefulRelayTeacherSupervisor
from ..teachers.mock_teacher import MockTeacherSupervisor
from ..teachers.relay_stateless import RelayTeacherSupervisor

REPO_ROOT = Path(__file__).resolve().parents[2]


def load_group_config(group: str, config_dir: Optional[Path] = None) -> GroupConfig:
    cdir = Path(config_dir or REPO_ROOT / "configs/groups")
    path = cdir / f"{group}.yaml"
    if not path.exists():
        raise FileNotFoundError(f"Group config not found: {path}")
    return GroupConfig.from_dict(yaml.safe_load(path.read_text(encoding="utf-8")))


def load_seeds(seeds_path: Optional[Path] = None) -> dict[str, Any]:
    path = Path(seeds_path or REPO_ROOT / "configs/tasks/seeds.json")
    return json.loads(path.read_text(encoding="utf-8"))


def extract_seed_id(entry: Any) -> int:
    """Resolve an integer seed from either plain int splits or canonical_5 dict entries."""
    if isinstance(entry, dict):
        return int(entry.get("reset_seed", entry.get("layout_id", 0)))
    return int(entry)


def merge_manifests(manifest_paths: Sequence[Path], out_path: Path) -> dict[str, Any]:
    """Merge multiple run_manifest.json files (e.g. from parallel GPU 0 & GPU 1 runs) cleanly."""
    merged_eps: dict[tuple[str, str, int], dict[str, Any]] = {}
    tasks: list[str] = []
    groups: list[str] = []
    base_meta: dict[str, Any] = {}
    total_elapsed = 0.0
    guard_fidelity: dict[str, Any] = {}

    for mp in manifest_paths:
        data = json.loads(Path(mp).read_text(encoding="utf-8"))
        if not base_meta:
            base_meta = {
                "schema_version": data.get("schema_version", "manifest.v1"),
                "git_commit": data.get("git_commit"),
                "host": data.get("host"),
                "backend": data.get("backend"),
                "teacher_backend": data.get("teacher_backend"),
                "split": data.get("split"),
                "seeds_sha256": data.get("seeds_sha256"),
            }
        total_elapsed = max(total_elapsed, float(data.get("elapsed_s", 0.0)))
        for t in data.get("tasks", []):
            if t not in tasks:
                tasks.append(t)
        for g in data.get("groups", []):
            if g not in groups:
                groups.append(g)
        for ep in data.get("episodes", []):
            key = (str(ep["group"]), str(ep["task_id"]), int(ep["seed"]))
            prev = merged_eps.get(key)
            # Prefer completed/valid episode if duplicate key appears across shards
            if prev is None or (ep.get("complete") and not prev.get("complete")):
                merged_eps[key] = ep
        if data.get("guard_fidelity"):
            guard_fidelity = data["guard_fidelity"]

    episodes = list(merged_eps.values())
    # Recompute unified guard_fidelity across all Group F records if available on disk
    f_rec_paths = [
        Path(ep["records_path"])
        for ep in episodes
        if ep.get("group") == "F" and ep.get("records_path") and Path(ep["records_path"]).exists()
    ]
    if f_rec_paths:
        f_recs = load_records(f_rec_paths)
        if f_recs:
            lib_ver = str(next((ep.get("skill_library_version") for ep in episodes if ep.get("group") == "F"), "lib.v0"))
            try:
                lib_f = SkillLibrary.load(lib_ver)
            except Exception:
                lib_f = SkillLibrary.default_v0()
                lib_f.version = lib_ver
            guard_fidelity = evaluate_guards_offline(lib_f, f_recs, use_cached_guards=True)

    merged = {
        **base_meta,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "elapsed_s": round(total_elapsed, 2),
        "merged_from": [str(p) for p in manifest_paths],
        "tasks": tasks,
        "groups": groups,
        "episode_count": len(episodes),
        "guard_fidelity": guard_fidelity,
        "episodes": episodes,
    }
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(merged, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return merged


def build_embodiment(
    task_id: str,
    *,
    backend: str = "mock",
    episode_dir: Optional[Path] = None,
    robodojo_host: str = "127.0.0.1",
    robodojo_port: int = 19113,
    spawn_robodojo_server: bool = False,
    gpu_id: int = 0,
    inject_depth_noise: bool = True,
) -> SimEmbodiment:
    if backend == "mock":
        return MockRoboDojoEmbodiment(task_id=task_id, inject_depth_noise=inject_depth_noise)
    if backend == "robodojo":
        return RoboDojoRpcEmbodiment(
            task_id=task_id,
            host=robodojo_host,
            port=robodojo_port,
            output_dir=episode_dir,
            spawn_server=spawn_robodojo_server,
            gpu_id=gpu_id,
            inject_depth_noise=inject_depth_noise,
        )
    raise ValueError(f"Unsupported backend={backend!r}; expected 'mock' or 'robodojo'")


def build_student(
    *,
    backend: str = "mock",
    pi05_host: str = "127.0.0.1",
    pi05_port: int = 8000,
    seed: int = 0,
    mock_failure_rate: float = 0.60,
) -> StudentPolicy:
    if backend == "mock":
        return MockPi05StudentPolicy(seed=seed, failure_rate=mock_failure_rate)
    if backend == "robodojo":
        return OpenPiStudentPolicy(host=pi05_host, port=pi05_port)
    raise ValueError(f"Unsupported student backend={backend!r}")


def build_teacher(
    mode: str,
    *,
    teacher_backend: str = "mock",
    env_file: Optional[str] = None,
    model: Optional[str] = None,
    reasoning_effort: Optional[str] = None,
) -> Optional[TeacherSupervisor]:
    if mode == "none":
        return None
    stateless = mode == "stateless"
    if teacher_backend == "mock":
        return MockTeacherSupervisor(stateless=stateless)
    if teacher_backend == "relay":
        if stateless:
            return RelayTeacherSupervisor(
                stateless=True, env_file=env_file, model=model, reasoning_effort=reasoning_effort
            )
        return StatefulRelayTeacherSupervisor(
            env_file=env_file, model=model, reasoning_effort=reasoning_effort
        )
    raise ValueError(f"Unsupported teacher_backend={teacher_backend!r}; expected 'mock' or 'relay'")


def run_single_episode(
    *,
    task_id: str,
    group: str,
    seed: int,
    split: str,
    out_dir: Path,
    backend: str = "mock",
    teacher_backend: str = "mock",
    library_version: Optional[str] = None,
    library: Optional[SkillLibrary] = None,
    library_root: Optional[Path] = None,
    shadow_teacher_enabled: bool = False,
    group_overrides: Optional[dict[str, Any]] = None,
    store_images: bool = True,
    robodojo_port: int = 19113,
    pi05_port: int = 8000,
    spawn_robodojo_server: bool = False,
    gpu_id: int = 0,
) -> EpisodeSummary:
    cfg = load_group_config(group)
    if group_overrides:
        for k, v in group_overrides.items():
            if hasattr(cfg, k):
                setattr(cfg, k, v)
    if library is None:
        ver = library_version or cfg.skill_library_version
        library = SkillLibrary.load(ver, root=library_root or DEFAULT_LIBRARY_ROOT)

    ep_dir = Path(out_dir) / group / task_id / f"seed_{seed}"
    env = build_embodiment(
        task_id,
        backend=backend,
        episode_dir=ep_dir / "robodojo_native",
        robodojo_port=robodojo_port,
        spawn_robodojo_server=spawn_robodojo_server,
        gpu_id=gpu_id,
    )
    student = build_student(backend=backend, pi05_port=pi05_port, seed=0)
    teacher = build_teacher(cfg.teacher_mode, teacher_backend=teacher_backend)
    shadow = build_teacher("stateful", teacher_backend=teacher_backend) if shadow_teacher_enabled else None

    try:
        runner = EpisodeRunner(
            env=env,
            student=student,
            library=library,
            group_cfg=cfg,
            teacher=teacher,
            shadow_teacher=shadow,
            store_images=store_images,
        )
        return runner.run(seed=seed, split=split, episode_dir=ep_dir)
    finally:
        student.close()
        env.close()


def run_eval_matrix(
    *,
    tasks: Sequence[str],
    groups: Sequence[str],
    split: str = "eval",
    max_seeds_per_task: int = 10,
    out_dir: Path,
    backend: str = "mock",
    teacher_backend: str = "mock",
    library_version: Optional[str] = None,
    library_root: Optional[Path] = None,
    shadow_teacher_enabled: bool = True,
    store_images: bool = True,
    robodojo_port: int = 19113,
    pi05_port: int = 8000,
    spawn_robodojo_server: bool = False,
    gpu_id: int = 0,
    seed_offset: int = 0,
    resume: bool = False,
) -> dict[str, Any]:
    """Run paired multi-group evaluation matrix on frozen seeds with run_manifest.json."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    seeds_data = load_seeds()
    t0 = time.monotonic()

    summaries: list[dict[str, Any]] = []
    # Run F first if present so we can calibrate Group E's equal-budget periodic_k automatically!
    ordered_groups = list(groups)
    if "F" in ordered_groups and "E" in ordered_groups and ordered_groups.index("E") < ordered_groups.index("F"):
        ordered_groups.remove("F")
        ordered_groups.insert(ordered_groups.index("E"), "F")

    f_mean_calls_per_seg: Optional[float] = None
    for grp in ordered_groups:
        overrides: dict[str, Any] = {}
        if grp == "E" and f_mean_calls_per_seg is not None and f_mean_calls_per_seg > 0:
            overrides["periodic_k"] = max(1, int(round(1.0 / f_mean_calls_per_seg)))

        grp_calls, grp_segs = 0, 0
        for task_id in tasks:
            raw_list = seeds_data["tasks"][task_id][split][seed_offset : seed_offset + max_seeds_per_task]
            seed_list = [extract_seed_id(entry) for entry in raw_list]
            for seed in seed_list:
                ep_summary_path = out / grp / task_id / f"seed_{int(seed)}" / "episode_summary.json"
                if resume and ep_summary_path.exists():
                    prev = json.loads(ep_summary_path.read_text(encoding="utf-8"))
                    if prev.get("complete"):
                        summaries.append(prev)
                        grp_calls += int(prev.get("teacher_calls", 0))
                        grp_segs += max(1, int(prev.get("segments", 0)))
                        continue
                # Enable shadow teacher on non-forced-teacher groups to measure RQ1 guard fidelity!
                use_shadow = shadow_teacher_enabled and grp in ("F", "C", "E", "D", "G")
                summary = run_single_episode(
                    task_id=task_id,
                    group=grp,
                    seed=int(seed),
                    split=split,
                    out_dir=out,
                    backend=backend,
                    teacher_backend=teacher_backend,
                    library_version=library_version,
                    library_root=library_root,
                    shadow_teacher_enabled=use_shadow,
                    group_overrides=overrides or None,
                    store_images=store_images,
                    robodojo_port=robodojo_port,
                    pi05_port=pi05_port,
                    spawn_robodojo_server=spawn_robodojo_server,
                    gpu_id=gpu_id,
                )
                summaries.append(summary.to_dict())
                grp_calls += summary.teacher_calls
                grp_segs += max(1, summary.segments)

        if grp == "F" and grp_segs > 0:
            f_mean_calls_per_seg = grp_calls / float(grp_segs)

    # Compute Shadow-Teacher guard fidelity for Group F if present
    guard_fidelity: dict[str, Any] = {}
    if "F" in ordered_groups:
        f_dir = out / "F"
        f_recs = load_records([f_dir])
        if f_recs:
            lib_f = SkillLibrary.load(
                library_version or load_group_config("F").skill_library_version,
                root=library_root or DEFAULT_LIBRARY_ROOT,
            )
            guard_fidelity = evaluate_guards_offline(lib_f, f_recs, use_cached_guards=True)

    manifest = {
        "schema_version": "manifest.v1",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "elapsed_s": round(time.monotonic() - t0, 2),
        "git_commit": current_git_commit(),
        "host": platform.node(),
        "backend": backend,
        "teacher_backend": teacher_backend,
        "split": split,
        "seeds_sha256": seeds_data.get("sha256"),
        "tasks": list(tasks),
        "groups": ordered_groups,
        "max_seeds_per_task": max_seeds_per_task,
        "episode_count": len(summaries),
        "guard_fidelity": guard_fidelity,
        "episodes": summaries,
    }
    (out / "run_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest
