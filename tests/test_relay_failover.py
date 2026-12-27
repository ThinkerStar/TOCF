"""Tests for multi-relay automatic failover, auto-recovery, N=8 chunk rollover, and dual-arm guards/skills."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from algosim.guards.builtin_v0 import GraspMissOutcomeGuard, RimCrossingIntentGuard
from algosim.skills.builtin_v0 import LiftOverRimSkill
from algosim.teachers.relay_stateless import RelayTeacherSupervisor
from algosim.types import ActionProposal, CorrectionContext, GuardInput, SimObservation


def _dummy_obs() -> SimObservation:
    img = np.zeros((64, 64, 3), dtype=np.uint8)
    return SimObservation(
        step_id=15,
        remaining_steps=485,
        instruction="Put bottles into dustbin.",
        states=np.array([0.0] * 6 + [0.05] + [0.0] * 6 + [0.1], dtype=np.float32),
        eef_positions=np.array([[0.1, 0.2, 0.85], [0.1, -0.2, 0.86]], dtype=np.float32),
        eef_quaternions_wxyz=np.array([[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]], dtype=np.float32),
        images={"cam_high": img, "cam_left_wrist": img, "cam_right_wrist": img},
    )


def _dummy_proposal() -> ActionProposal:
    acts = np.zeros((50, 14), dtype=np.float32)
    fk_l = np.tile(np.array([0.1, 0.2, 0.85, 1.0, 0.0, 0.0, 0.0], dtype=np.float32), (50, 1))
    fk_r = np.tile(np.array([0.1, -0.2, 0.86, 1.0, 0.0, 0.0, 0.0], dtype=np.float32), (50, 1))
    return ActionProposal(
        proposal_id="p_test",
        actions=acts,
        fk_trajectory={"left": fk_l, "right": fk_r},
    )


class _FakeResp:
    def __init__(self, status_code: int, payload: dict):
        self.status_code = status_code
        self._payload = payload

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def json(self) -> dict:
        return self._payload


def _valid_llm_json(req_id: str, mode: str = "student") -> dict:
    body = {
        "request_id": req_id,
        "mode": mode,
        "steps": 15 if mode == "student" else 0,
        "reason": "test review",
        "edit": {},
        "target": {},
        "assessment": {
            "execution_status": "progressing",
            "intent_status": "aligned",
            "execution_evidence": "ok",
            "intent_evidence": "ok",
        },
    }
    return {
        "model": "gpt-6.2-astra",
        "choices": [{"message": {"content": json.dumps(body)}}],
        "usage": {"prompt_tokens": 100, "completion_tokens": 20},
    }


def test_relay_failover_and_auto_return_and_stop_normalization(tmp_path: Path) -> None:
    fb_file = tmp_path / "fallbacks.json"
    fb_file.write_text(
        json.dumps([
            {"name": "fb1", "base_url": "https://fb1.example/v1", "api_key": "k_fb1"},
            {"name": "fb2", "base_url": "https://fb2.example/v1", "api_key": "k_fb2"},
        ]),
        encoding="utf-8",
    )
    sup = RelayTeacherSupervisor(
        stateless=False,
        base_url="https://primary.example/v1",
        api_key="k_primary",
        fallbacks_file=str(fb_file),
        backoff_base_s=0.01,
        primary_retry_cooldown_s=0.05,
        cache_chunk_turns=2,
    )
    obs = _dummy_obs()
    prop = _dummy_proposal()
    sup.reset_episode(task_id="put_bottles_into_dustbin", instruction=obs.instruction, episode_dir=tmp_path)

    primary_up = {"ok": False}
    called_urls: list[str] = []

    def fake_post(url, headers=None, json=None, timeout=None):
        called_urls.append(url)
        if "primary.example" in url and not primary_up["ok"]:
            return _FakeResp(503, {})
        if "fb1.example" in url:
            return _FakeResp(502, {})
        # Return mode="stop" on first call to verify benchmark normalization to "student"
        req_id = "r1" if len(called_urls) <= 5 else "r2"
        return _FakeResp(200, _valid_llm_json(req_id, mode="stop" if req_id == "r1" else "student"))

    with patch("algosim.teachers.relay_stateless.requests.post", side_effect=fake_post):
        r1 = sup.review(
            request_id="r1",
            task_id="put_bottles_into_dustbin",
            obs=obs,
            obs_before=None,
            proposal=prop,
            perception={},
            progress={},
            history=[],
            trigger_reason="heartbeat",
            episode_dir=tmp_path,
            segment_index=0,
        )
        assert r1.mode == "student"  # stop normalized to student
        assert sup._active_endpoint_idx == 2  # failed over primary -> fb1 -> fb2

        # Expire cooldown and bring primary back up -> must automatically return to primary
        sup._primary_cooldown_until = 0.0
        primary_up["ok"] = True
        r2 = sup.review(
            request_id="r2",
            task_id="put_bottles_into_dustbin",
            obs=obs,
            obs_before=obs,
            proposal=prop,
            perception={},
            progress={},
            history=[],
            trigger_reason="heartbeat",
            episode_dir=tmp_path,
            segment_index=1,
        )
        assert r2.mode == "student"
        assert sup._active_endpoint_idx == 0  # switched back to primary
        # After 2 turns (cache_chunk_turns=2), next rollover compacts messages cleanly
        sup._maybe_roll_chunk()
        assert sup._turns_in_chunk == 0
        assert len(sup._messages) == 3  # system + recap user + ack assistant


def test_dual_arm_guard_and_gripper_preserving_skill() -> None:
    obs = _dummy_obs()
    # Right arm holding bottle, crossing too low toward dustbin; left arm also holding closed!
    fk_l = np.tile(np.array([0.10, 0.20, 0.90, 1.0, 0.0, 0.0, 0.0], dtype=np.float32), (15, 1))
    fk_r = np.zeros((15, 7), dtype=np.float32)
    fk_r[:, :3] = np.linspace([0.10, -0.20, 0.84], [0.20, 0.02, 0.85], 15)
    fk_r[:, 3] = 1.0
    perc = {
        "holding_left_estimate": False,
        "holding_right_estimate": True,
        "target_goal": {"detected": True, "pos_3d": [0.22, 0.05, 0.865]},
        "rim_z_estimate_m": 0.975,
        "table_z_m": 0.765,
        "dist_right_to_obj_xy_m": 0.12,
        "wrist_right": {"object_visible": False},
    }
    g_in = GuardInput(
        task_id="put_bottles_into_dustbin",
        task_instruction=obs.instruction,
        progress={},
        obs_before=obs.eef_dict(),
        obs_after=obs.eef_dict(),
        executed_actions=None,
        gripper_cmds=np.array([[0.9, 0.1]], dtype=np.float32),
        proposal=np.zeros((15, 14), dtype=np.float32),
        proposal_fk={"left": fk_l, "right": fk_r},
        perception=perc,
    )
    out = RimCrossingIntentGuard().check(g_in)
    assert out.label == "misaligned" and out.failure_type == "unsafe_rim_crossing"
    assert "right" in out.evidence

    # Skill lifts RIGHT arm and preserves LEFT arm's closed gripper (0.05 < 0.5 -> True!)
    ctx = CorrectionContext(
        guard_result={"intent": {"type": "unsafe_rim_crossing", "evidence": out.evidence}, "outcome": {}},
        obs=obs.eef_dict(),
        eef_pose=obs.eef_dict(),
        proposal=np.zeros((15, 14), dtype=np.float32),
        perception=perc,
        progress={},
        task_id="put_bottles_into_dustbin",
    )
    act = LiftOverRimSkill().act(ctx)
    assert act.target["right"]["position"][2] > obs.eef_dict()["right"]["position"][2] + 0.04
    assert act.target["right"]["gripper_closed"] is True
    assert act.target["left"]["gripper_closed"] is True  # preserved, NOT dropped!

    # Right arm grasp miss detection
    perc_miss = {**perc, "holding_right_estimate": False, "dist_right_to_obj_xy_m": 0.15}
    g_in2 = GuardInput(
        task_id="put_bottles_into_dustbin",
        task_instruction=obs.instruction,
        progress={},
        obs_before=obs.eef_dict(),
        obs_after=obs.eef_dict(),
        executed_actions=None,
        gripper_cmds=np.array([[0.9, 0.1]], dtype=np.float32),
        proposal=np.zeros((15, 14), dtype=np.float32),
        proposal_fk={"left": fk_l, "right": fk_r},
        perception=perc_miss,
    )
    out2 = GraspMissOutcomeGuard().check(g_in2)
    assert out2.label == "failed" and out2.failure_type == "grasp_miss"


def test_eef_target_gripper_normalization(tmp_path: Path) -> None:
    sup = RelayTeacherSupervisor(
        stateless=True,
        base_url="https://primary.example/v1",
        api_key="k_primary",
        backoff_base_s=0.01,
    )
    obs = _dummy_obs()
    obs.states[6] = 1.0  # currently open
    obs.states[13] = 1.0  # currently open
    prop = _dummy_proposal()
    sup.reset_episode(task_id="put_bottles_into_dustbin", instruction=obs.instruction, episode_dir=tmp_path)

    payload = {
        "model": "gpt-6.2-astra",
        "choices": [
            {
                "message": {
                    "content": json.dumps({
                        "request_id": "r_eef",
                        "mode": "eef",
                        "steps": 5,
                        "reason": "close both grippers via alternate schema keys",
                        "edit": {},
                        "target": {
                            "left": {"position": [0.1, 0.2, 0.85], "quaternion_wxyz": [1, 0, 0, 0], "gripper": "closed"},
                            "right": {"position": [0.1, -0.2, 0.86], "quaternion_wxyz": [1, 0, 0, 0], "gripper_opening": 0.0},
                        },
                        "assessment": {"execution_status": "failed", "intent_status": "misaligned"},
                    })
                }
            }
        ],
        "usage": {"prompt_tokens": 50, "completion_tokens": 20},
    }
    with patch("algosim.teachers.relay_stateless.requests.post", return_value=_FakeResp(200, payload)):
        resp = sup.review(
            request_id="r_eef",
            task_id="put_bottles_into_dustbin",
            obs=obs,
            obs_before=obs,
            proposal=prop,
            perception={},
            progress={},
            history=[],
            trigger_reason="no_skill_match",
            episode_dir=tmp_path,
            segment_index=1,
        )
    assert resp.mode == "eef"
    assert resp.target["left"]["gripper_closed"] is True
    assert resp.target["right"]["gripper_closed"] is True

