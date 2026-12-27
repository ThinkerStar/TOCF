"""Real OpenPI pi0.5 WebSocket student policy client.

Compatible with RoboDojo's OpenPI pi0.5 policy server (serve_policy.py).
Bypasses proxy env vars on loopback so VPN/relay proxies never interfere with local :8000 inference.
"""

from __future__ import annotations

import os
import sys
import time
import uuid
from pathlib import Path
from typing import Any, Optional

import numpy as np

from ..envs.base import SimEmbodiment
from ..types import ActionProposal, CAMERAS, SimObservation
from .base import StudentPolicy


def _load_openpi_client_cls() -> Any:
    try:
        from openpi_client.websocket_client_policy import WebsocketClientPolicy
        return WebsocketClientPolicy
    except ImportError:
        repo_root = Path(__file__).resolve().parents[2]
        candidates = [
            Path(os.environ["OPENPI_CLIENT_SRC"]) if os.environ.get("OPENPI_CLIENT_SRC") else None,
            repo_root / "third_party/RoboDojo/XPolicyLab/policy/Pi_05/openpi/packages/openpi-client/src",
        ]
        for candidate in candidates:
            if candidate is not None and candidate.exists():
                if str(candidate) not in sys.path:
                    sys.path.insert(0, str(candidate))
                from openpi_client.websocket_client_policy import WebsocketClientPolicy
                return WebsocketClientPolicy
        raise ImportError(
            "openpi_client not found. Install openpi-client, run scripts/setup_robodojo.sh, "
            "or set OPENPI_CLIENT_SRC to openpi/packages/openpi-client/src."
        )


class OpenPiStudentPolicy(StudentPolicy):
    def __init__(self, host: str = "127.0.0.1", port: int = 8000, *, image_chw: bool = True) -> None:
        cls = _load_openpi_client_cls()
        proxy_keys = ("ALL_PROXY", "HTTP_PROXY", "HTTPS_PROXY", "all_proxy", "http_proxy", "https_proxy")
        saved = {k: os.environ.pop(k) for k in proxy_keys if k in os.environ}
        try:
            self._client = cls(host, int(port))
        finally:
            os.environ.update(saved)
        if hasattr(self._client, "_ws") and self._client._ws is not None:
            self._client._ws.ping_timeout = None
        self.metadata = self._client.get_server_metadata()
        self.image_chw = image_chw
        self._inferences = 0

    def _single_infer(self, obs: SimObservation) -> np.ndarray:
        images = {}
        for k in CAMERAS:
            img = np.asarray(obs.images[k], dtype=np.uint8)
            images[k] = np.transpose(img, (2, 0, 1)) if self.image_chw else img
        payload = {
            "state": obs.states.astype(np.float32),
            "prompt": obs.instruction,
            "images": images,
        }
        pred = self._client.infer(payload)
        raw = np.asarray(pred["actions"], dtype=np.float32)
        if raw.shape != (50, 14) or not np.isfinite(raw).all():
            raise ValueError(f"Expected finite (50, 14) pi0.5 actions, got {raw.shape}")
        actions = raw.copy()
        actions[:, [6, 13]] = np.clip(actions[:, [6, 13]], 0.0, 1.0)
        self._inferences += 1
        return actions

    def infer(
        self,
        obs: SimObservation,
        env: SimEmbodiment,
        *,
        num_samples: int = 1,
        replan_hint: str | None = None,
    ) -> ActionProposal:
        t0 = time.monotonic()
        samples = [self._single_infer(obs) for _ in range(max(1, int(num_samples)))]
        dt = time.monotonic() - t0
        primary = samples[0]
        fk = env.fk_preview(primary)
        uncertainty_std_m = 0.0
        if len(samples) > 1:
            fks = [env.fk_preview(s) for s in samples]
            left_stack = np.stack([f["left"][:15, :3] for f in fks], axis=0)
            right_stack = np.stack([f["right"][:15, :3] for f in fks], axis=0)
            uncertainty_std_m = float(
                max(np.mean(np.std(left_stack, axis=0)), np.mean(np.std(right_stack, axis=0)))
            )
        return ActionProposal(
            proposal_id=uuid.uuid4().hex[:12],
            actions=primary,
            fk_trajectory=fk,
            inference_s=dt,
            uncertainty_std_m=uncertainty_std_m,
            metadata={"backend": "openpi_ws", "num_samples": len(samples), "inference_index": self._inferences},
        )

    def close(self) -> None:
        if hasattr(self._client, "_ws") and self._client._ws is not None:
            try:
                self._client._ws.close()
            except Exception:
                pass
