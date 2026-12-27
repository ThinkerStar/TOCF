"""VLA-Corrector (Group G & G+) Latent Visual Monitor wrapper.

Models Pan et al. (arXiv:2607.01804): detects visual-dynamics deviation across
consecutive segments (e.g. grasp miss / stalled visual change) and triggers
either OGG pi0.5 re-planning (Group G, zero LLM) or LLM teacher escalation
(Group G+, equal budget). As a pure visual-dynamics monitor without semantic
task-graph guards, it catches physical stalls/misses well but struggles on
pure semantic errors (e.g., placing into the wrong category basket).

When ZJU-OmniAI/vla-corrector is installed and ALGOSIM_VLA_CORRECTOR_URL is set,
queries the live ~40M LVM HTTP service (bypassing local proxies); otherwise runs
a task-agnostic sensor-only visual-dynamics descriptor on wrist & head RGB frames.
"""

from __future__ import annotations

import base64
import io
import os
from dataclasses import dataclass
from typing import Optional

import numpy as np
import requests
from PIL import Image

from ..types import SimObservation


@dataclass(frozen=True)
class VLACorrectorOutput:
    anomaly_score: float
    should_intervene: bool
    reason: str


def _encode_jpeg_b64(img: np.ndarray, quality: int = 85) -> str:
    buf = io.BytesIO()
    Image.fromarray(np.asarray(img, dtype=np.uint8)).save(buf, format="JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode("ascii")


class VLACorrectorMonitor:
    def __init__(self, *, threshold: float = 0.32, service_url: Optional[str] = None) -> None:
        self.threshold = float(threshold)
        self.service_url = service_url or os.environ.get("ALGOSIM_VLA_CORRECTOR_URL")
        self._session: Optional[requests.Session] = None

    def _http_session(self) -> requests.Session:
        if self._session is None:
            s = requests.Session()
            s.trust_env = False
            self._session = s
        return self._session

    @staticmethod
    def _rgb_embed(img: np.ndarray) -> np.ndarray:
        arr = np.asarray(img, dtype=np.float32) / 255.0
        # Compact 4x4 spatial grid mean + std RGB descriptor (96-D normalized visual embedding)
        H, W = arr.shape[:2]
        h4, w4 = max(1, H // 4), max(1, W // 4)
        feats = []
        for i in range(4):
            for j in range(4):
                patch = arr[i * h4 : (i + 1) * h4, j * w4 : (j + 1) * w4]
                feats.append(patch.mean(axis=(0, 1)))
                feats.append(patch.std(axis=(0, 1)))
        v = np.concatenate(feats)
        return v / (float(np.linalg.norm(v)) + 1e-6)

    def _call_service(
        self,
        obs_before: Optional[SimObservation],
        obs_after: SimObservation,
        executed_actions: Optional[np.ndarray],
    ) -> Optional[VLACorrectorOutput]:
        if not self.service_url:
            return None
        try:
            payload: dict[str, object] = {
                "instruction": obs_after.instruction,
                "states_after": obs_after.states.tolist(),
                "images_after": {k: _encode_jpeg_b64(v) for k, v in obs_after.images.items()},
                "threshold": self.threshold,
            }
            if obs_before is not None:
                payload["states_before"] = obs_before.states.tolist()
                payload["images_before"] = {k: _encode_jpeg_b64(v) for k, v in obs_before.images.items()}
            if executed_actions is not None:
                payload["executed_actions"] = np.asarray(executed_actions, dtype=np.float32).tolist()
            resp = self._http_session().post(self.service_url, json=payload, timeout=5.0)
            resp.raise_for_status()
            data = resp.json()
            score = float(data.get("anomaly_score", 0.0))
            intervene = bool(data.get("should_intervene", score >= self.threshold))
            reason = str(data.get("reason", f"LVM service score={score:.2f}"))
            return VLACorrectorOutput(round(score, 4), intervene, reason)
        except Exception:
            return None

    def evaluate(
        self,
        obs_before: Optional[SimObservation],
        obs_after: SimObservation,
        executed_actions: Optional[np.ndarray],
        proposal_fk: dict[str, np.ndarray],
    ) -> VLACorrectorOutput:
        # 0. Prefer external live VLA-Corrector LVM HTTP service if configured
        ext = self._call_service(obs_before, obs_after, executed_actions)
        if ext is not None:
            return ext

        # 1. Check dual-arm frozen proposal (visual/kinematic stall)
        max_disp = 0.0
        has_fk = False
        for side in ("left", "right"):
            pts = proposal_fk.get(side)
            if pts is not None and len(pts) >= 2:
                has_fk = True
                max_disp = max(max_disp, float(np.linalg.norm(pts[-1, :3] - pts[0, :3])))
        if has_fk and max_disp < 0.005:
            return VLACorrectorOutput(0.85, True, f"LVM stall detected (max_disp={max_disp:.4f}m)")

        if obs_before is None or executed_actions is None or len(executed_actions) == 0:
            return VLACorrectorOutput(0.05, False, "initial segment")

        # 2. Task-agnostic visual-dynamics deviation on head + both wrist cameras
        deltas: dict[str, float] = {}
        for cam in ("cam_left_wrist", "cam_right_wrist", "cam_high"):
            ib = obs_before.images.get(cam)
            ia = obs_after.images.get(cam)
            if ib is not None and ia is not None:
                deltas[cam] = float(np.linalg.norm(self._rgb_embed(ia) - self._rgb_embed(ib)))

        if not deltas:
            return VLACorrectorOutput(0.05, False, "missing camera frames")

        left_joint_move = float(np.linalg.norm(executed_actions[-1, :6] - executed_actions[0, :6]))
        right_joint_move = float(np.linalg.norm(executed_actions[-1, 7:13] - executed_actions[0, 7:13]))
        max_joint_move = max(left_joint_move, right_joint_move)

        left_closed = float(executed_actions[-1, 6]) < 0.25
        right_closed = float(executed_actions[-1, 13]) < 0.25
        left_closing_now = float(executed_actions[0, 6]) - float(executed_actions[-1, 6]) > 0.35
        right_closing_now = float(executed_actions[0, 13]) - float(executed_actions[-1, 13]) > 0.35

        # Central crop texture energy (grasped object in near-field wrist camera creates high center variance)
        def _center_std(img: Optional[np.ndarray]) -> float:
            if img is None:
                return 0.0
            H, W = img.shape[:2]
            crop = np.asarray(img[H // 4 : 3 * H // 4, W // 4 : 3 * W // 4], dtype=np.float32) / 255.0
            return float(np.mean(np.std(crop, axis=(0, 1))))

        w_left_delta = deltas.get("cam_left_wrist", 0.0)
        w_right_delta = deltas.get("cam_right_wrist", 0.0)
        head_delta = deltas.get("cam_high", 0.0)
        max_vis_delta = max(w_left_delta, w_right_delta, head_delta)

        # Smooth continuous visual-dynamics surprise score in [0.0, 1.0]:
        # Combines motion-vs-visual mismatch, abrupt head visual jump while slow, and empty-grasp cues.
        motion_norm = float(np.clip(max_joint_move / 0.60, 0.0, 1.0))
        vis_norm = float(np.clip(max_vis_delta / 0.25, 0.0, 1.0))
        dyn_mismatch = abs(motion_norm - vis_norm)
        score = float(np.clip(0.55 * dyn_mismatch + 0.35 * min(1.0, head_delta / 0.30), 0.05, 0.95))
        reason_tag = "visual-dynamics residual"

        # High-confidence discrete failure spikes
        if left_closing_now and w_left_delta < 0.04 and _center_std(obs_after.images.get("cam_left_wrist")) < 0.14:
            score = max(score, 0.72)
            reason_tag = "left empty-grasp visual surprise"
        elif right_closing_now and w_right_delta < 0.04 and _center_std(obs_after.images.get("cam_right_wrist")) < 0.14:
            score = max(score, 0.72)
            reason_tag = "right empty-grasp visual surprise"
        elif max_joint_move > 0.15 and max_vis_delta < 0.025:
            score = max(score, 0.62)
            reason_tag = "motion-visual mismatch stall"
        elif (left_closed or right_closed) and head_delta > 0.22 and max_joint_move < 0.12:
            score = max(score, 0.58)
            reason_tag = "abrupt scene change while stationary"

        return VLACorrectorOutput(
            anomaly_score=round(score, 4),
            should_intervene=score >= self.threshold,
            reason=f"LVM {reason_tag} (score={score:.3f}, wL={w_left_delta:.3f}, wR={w_right_delta:.3f}, head={head_delta:.3f})",
        )
