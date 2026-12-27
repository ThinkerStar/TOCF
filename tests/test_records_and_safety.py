"""Unit tests for safety bounds, RealSense depth noise, and dr.v1 record validation/backfill."""

from pathlib import Path
import numpy as np
import pytest

from algosim.core.records import DecisionRecordWriter, load_records
from algosim.envs.depth_noise import apply_realsense_noise
from algosim.safety import SafetyFilter, SafetyViolation
from algosim.types import CorrectionAction, NativeOutcome


def test_safety_filter_clips_edit_and_enforces_step_bounds() -> None:
    sf = SafetyFilter()
    clipped = sf.clip_edit(
        {
            "left": {"delta_position": [0.20, 0.0, 0.0], "delta_rotation_vector": [1.0, 0.0, 0.0], "gripper": "closed"},
            "right": {"delta_position": [0.0, 0.0, 0.0], "delta_rotation_vector": [0.0, 0.0, 0.0], "gripper": "keep"},
        }
    )
    assert np.linalg.norm(clipped["left"]["delta_position"]) <= 0.05 + 1e-6
    assert np.linalg.norm(clipped["left"]["delta_rotation_vector"]) <= 0.35 + 1e-6

    with pytest.raises(SafetyViolation):
        sf.validate_correction(
            CorrectionAction(mode="edit", steps=6, edit={"left": {}, "right": {}})
        )


def test_safety_filter_dual_arm_tcp_separation() -> None:
    sf = SafetyFilter()
    cur_eef = {
        "left": {"position": [0.30, 0.02, 0.20], "quaternion_wxyz": [1, 0, 0, 0]},
        "right": {"position": [0.30, -0.02, 0.20], "quaternion_wxyz": [1, 0, 0, 0]},
    }
    target = {
        "left": {"position": [0.30, 0.00, 0.20], "quaternion_wxyz": [1, 0, 0, 0], "gripper_closed": False},
        "right": {"position": [0.30, 0.00, 0.20], "quaternion_wxyz": [1, 0, 0, 0], "gripper_closed": False},
    }
    safe_t = sf.clip_eef_target(target, cur_eef)
    sep = np.linalg.norm(np.array(safe_t["left"]["position"]) - np.array(safe_t["right"]["position"]))
    assert sep >= sf.bounds.min_dual_arm_tcp_sep_m - 1e-4


def test_realsense_depth_noise_adds_realistic_holes() -> None:
    clean = np.full((64, 64), 0.45, dtype=np.float32)
    noisy, miss = apply_realsense_noise(clean, camera_key="cam_left_wrist", rng=np.random.default_rng(7))
    assert noisy.shape == clean.shape
    assert 0.0 < miss < 0.25
    assert np.std(noisy[noisy > 0]) > 0.0005


def test_decision_record_writer_backfills_post_fields(tmp_path: Path) -> None:
    w = DecisionRecordWriter(
        tmp_path,
        run_id="F_fold_s1",
        group="F",
        task_id="fold_clothes",
        task_instruction="Fold the clothes neatly.",
        seed=1,
        split="eval",
        max_episode_steps=500,
        skill_library_version="lib.v1",
    )
    w.append(
        episode_step=0,
        segment_index=0,
        obs_before={"rgb_paths": {"head": None}, "proprio": [0.0] * 14},
        obs_after={"rgb_paths": {"head": None}, "proprio": [0.0] * 14},
        last_segment={"mode": "none", "source": "none", "skill_id": None, "steps": 0},
        proposal_info={"proposal_id": "p0"},
        perception_info={"detector_version": "sensor_rgbd.v1"},
        guards_info={"outcome": {"label": "ok"}, "intent": {"label": "aligned"}, "latency_ms": 0.4},
        trigger_info={"teacher_called": False, "reason": "none"},
        teacher_info=None,
        shadow_teacher_info={"assessment": {"execution_status": "recovered", "intent_status": "aligned"}},
        final_decision={"mode": "student", "source": "student", "skill_id": None, "steps": 15},
    )
    w.append(
        episode_step=15,
        segment_index=1,
        obs_before={"rgb_paths": {"head": None}, "proprio": [0.0] * 14},
        obs_after={"rgb_paths": {"head": None}, "proprio": [0.0] * 14},
        last_segment={"mode": "student", "source": "student", "skill_id": None, "steps": 15},
        proposal_info={"proposal_id": "p1"},
        perception_info={"detector_version": "sensor_rgbd.v1"},
        guards_info={"outcome": {"label": "ok"}, "intent": {"label": "aligned"}, "latency_ms": 0.3},
        trigger_info={"teacher_called": False, "reason": "none"},
        teacher_info=None,
        shadow_teacher_info={"assessment": {"execution_status": "recovered", "intent_status": "aligned"}},
        final_decision={"mode": "student", "source": "student", "skill_id": None, "steps": 15},
    )
    out = NativeOutcome(True, True, True, 1.0, "native_completed", 30, 500)
    path = w.finalize(out)
    recs = load_records([path])
    assert len(recs) == 2
    assert recs[0]["post"]["episode_native_success"] is True
    assert recs[0]["post"]["episode_score"] == 1.0
    assert recs[0]["post"]["next_execution_status_from_teacher"] == "recovered"
