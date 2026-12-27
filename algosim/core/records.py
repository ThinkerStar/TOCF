"""Complete dr.v1 decision record writer, validator, and post-episode backfiller.

Saves RGB/depth paths, proposals, FK trajectories, perception summaries, and
guard outputs on EVERY segment (student, guard_skill, vla_corrector, and
teacher), and cleanly backfills post.episode_native_success,
post.episode_score, and post.next_execution_status_from_teacher once the
episode terminates.
"""

from __future__ import annotations

import json
import subprocess
import uuid
from pathlib import Path
from typing import Any, Iterable, Optional

import numpy as np
from PIL import Image

from ..types import NativeOutcome, SimObservation

SCHEMA_VERSION = "dr.v1"

REQUIRED_TOP_KEYS = (
    "schema_version",
    "record_id",
    "run_id",
    "group",
    "task_id",
    "task_instruction",
    "seed",
    "split",
    "episode_step",
    "max_episode_steps",
    "segment_index",
    "obs_before",
    "last_segment",
    "proposal",
    "perception",
    "guards",
    "trigger",
    "teacher",
    "final_decision",
    "post",
    "code_versions",
)


def current_git_commit(repo_root: Path | None = None) -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(repo_root or Path(__file__).resolve().parents[2]),
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or "nogit"
    except Exception:
        return "nogit"


def save_observation_artifacts(
    episode_dir: Path,
    segment_index: int,
    tag: str,
    obs: SimObservation,
    *,
    store_images: bool = True,
) -> dict[str, Any]:
    """Save RGB/depth images cleanly for replay & HTML visual inspection."""
    rgb_paths: dict[str, Optional[str]] = {"head": None, "left_wrist": None, "right_wrist": None}
    depth_paths: dict[str, Optional[str]] = {"head": None, "left_wrist": None, "right_wrist": None}
    key_map = {
        "cam_high": "head",
        "cam_left_wrist": "left_wrist",
        "cam_right_wrist": "right_wrist",
    }
    if store_images:
        img_dir = episode_dir / "frames" / f"seg_{segment_index:04d}_{tag}"
        img_dir.mkdir(parents=True, exist_ok=True)
        for cam_key, short_key in key_map.items():
            if cam_key in obs.images and obs.images[cam_key] is not None:
                p = img_dir / f"{short_key}.png"
                Image.fromarray(np.asarray(obs.images[cam_key], dtype=np.uint8)).save(p)
                rgb_paths[short_key] = str(p)
            if cam_key in obs.depths and obs.depths[cam_key] is not None:
                dp = img_dir / f"{short_key}_depth.npy"
                np.save(dp, np.asarray(obs.depths[cam_key], dtype=np.float32))
                depth_paths[short_key] = str(dp)
    return {
        "rgb_paths": rgb_paths,
        "depth_paths": depth_paths,
        "depth_missing_ratio": dict(obs.depth_missing_ratio),
        "proprio": obs.states.astype(float).tolist(),
        "eef_pose": obs.eef_dict(),
        "gripper_cmd": obs.gripper_dict(),
    }


def save_array_artifact(episode_dir: Path, subdir: str, name: str, **arrays: Any) -> str:
    d = episode_dir / subdir
    d.mkdir(parents=True, exist_ok=True)
    p = d / f"{name}.npz"
    np.savez_compressed(p, **arrays)
    return str(p)


def save_json_artifact(episode_dir: Path, subdir: str, name: str, payload: Any) -> str:
    d = episode_dir / subdir
    d.mkdir(parents=True, exist_ok=True)
    p = d / f"{name}.json"
    p.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return str(p)


class DecisionRecordWriter:
    """Writes one dr.v1 JSONL file per episode and backfills post fields on finish."""

    def __init__(
        self,
        episode_dir: Path,
        *,
        run_id: str,
        group: str,
        task_id: str,
        task_instruction: str,
        seed: int,
        split: str,
        max_episode_steps: int,
        skill_library_version: str,
        repo_commit: Optional[str] = None,
    ) -> None:
        self.episode_dir = Path(episode_dir)
        self.episode_dir.mkdir(parents=True, exist_ok=True)
        self.records_path = self.episode_dir / "records.jsonl"
        self.run_id = run_id
        self.group = group
        self.task_id = task_id
        self.task_instruction = task_instruction
        self.seed = int(seed)
        self.split = split
        self.max_episode_steps = int(max_episode_steps)
        self.skill_library_version = skill_library_version
        self.repo_commit = repo_commit or current_git_commit()
        self.records: list[dict[str, Any]] = []

    def append(
        self,
        *,
        episode_step: int,
        segment_index: int,
        obs_before: dict[str, Any],
        obs_after: Optional[dict[str, Any]],
        last_segment: dict[str, Any],
        proposal_info: dict[str, Any],
        perception_info: dict[str, Any],
        guards_info: dict[str, Any],
        trigger_info: dict[str, Any],
        teacher_info: Optional[dict[str, Any]],
        shadow_teacher_info: Optional[dict[str, Any]],
        final_decision: dict[str, Any],
    ) -> dict[str, Any]:
        rec: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "record_id": uuid.uuid4().hex,
            "run_id": self.run_id,
            "group": self.group,
            "task_id": self.task_id,
            "task_instruction": self.task_instruction,
            "seed": self.seed,
            "split": self.split,
            "episode_step": int(episode_step),
            "max_episode_steps": self.max_episode_steps,
            "segment_index": int(segment_index),
            "obs_before": obs_before,
            "obs_after": obs_after,
            "last_segment": last_segment,
            "proposal": proposal_info,
            "perception": perception_info,
            "guards": guards_info,
            "trigger": trigger_info,
            "teacher": teacher_info,
            "shadow_teacher": shadow_teacher_info,
            "final_decision": final_decision,
            "post": {
                "next_execution_status_from_teacher": None,
                "episode_native_success": None,
                "episode_score": None,
                "episode_status": None,
            },
            "code_versions": {
                "repo_commit": self.repo_commit,
                "skill_library_version": self.skill_library_version,
            },
        }
        validate_record(rec)
        self.records.append(rec)
        return rec

    def finalize(self, outcome: NativeOutcome) -> Path:
        """Backfill next_execution_status_from_teacher & episode native_success/score and flush JSONL."""
        for idx, rec in enumerate(self.records):
            if idx + 1 < len(self.records):
                nxt = self.records[idx + 1]
                t = nxt.get("teacher") or nxt.get("shadow_teacher")
                if t and isinstance(t, dict):
                    rec["post"]["next_execution_status_from_teacher"] = (
                        (t.get("assessment") or {}).get("execution_status")
                    )
            rec["post"]["episode_native_success"] = outcome.native_success
            rec["post"]["episode_score"] = outcome.native_score
            rec["post"]["episode_status"] = outcome.status

        with self.records_path.open("w", encoding="utf-8") as f:
            for rec in self.records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return self.records_path


def validate_record(rec: dict[str, Any]) -> None:
    if rec.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"Expected schema_version={SCHEMA_VERSION}, got {rec.get('schema_version')!r}")
    missing = [k for k in REQUIRED_TOP_KEYS if k not in rec]
    if missing:
        raise ValueError(f"dr.v1 record missing required keys: {missing}")


def load_records(paths: Iterable[Path]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for p in paths:
        path = Path(p)
        if path.is_dir():
            files = sorted(path.rglob("records.jsonl"))
        else:
            files = [path]
        for fp in files:
            if not fp.exists():
                continue
            for line in fp.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                validate_record(rec)
                records.append(rec)
    return records
