"""Sensor-only RGB-D perception for guards, skills, and progress estimation.

Supports two backends:
  1. Built-in deterministic RGB-D detector (default for Mock RoboDojo & fast unit tests).
  2. External HTTP open-vocabulary detector (GroundingDINO / YOLO-World + SAM2 on GPU 3)
     for live Isaac Sim RoboDojo RGB-D images (configured via ALGOSIM_PERCEPTION_URL).
"""

from __future__ import annotations

import base64
import io
import os
from typing import Any, Optional

import numpy as np
import requests
from PIL import Image

from ..types import SimObservation
from .geometry import size_sanity_ok, unproject_head_pixel

DETECTOR_VERSION = "sensor_rgbd.v1"

_HTTP_SESSION: Optional[requests.Session] = None


def _get_http_session() -> requests.Session:
    global _HTTP_SESSION
    if _HTTP_SESSION is None:
        s = requests.Session()
        # Bypass HTTP_PROXY/ALL_PROXY so local GPU 3 perception server never routes via VPN
        s.trust_env = False
        _HTTP_SESSION = s
    return _HTTP_SESSION


def _encode_jpeg_b64(img: np.ndarray, quality: int = 85) -> str:
    buf = io.BytesIO()
    Image.fromarray(np.asarray(img, dtype=np.uint8)).save(buf, format="JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _extract_blob(
    rgb: np.ndarray,
    depth: Optional[np.ndarray],
    mask: np.ndarray,
    default_pos: tuple[float, float, float],
) -> dict[str, Any]:
    H, W = rgb.shape[:2]
    ys, xs = np.nonzero(mask)
    count = int(len(xs))
    if not size_sanity_ok(count):
        return {
            "detected": False,
            "pixel_count": count,
            "centroid_uv": [W * 0.5, H * 0.5],
            "pos_3d": list(default_pos),
            "depth_valid_ratio": 0.0,
            "confidence": 0.0,
        }
    u = float(np.mean(xs))
    v = float(np.mean(ys))
    depth_val: Optional[float] = None
    valid_ratio = 0.0
    if depth is not None and depth.shape == (H, W):
        vals = depth[ys, xs]
        good = vals[(vals > 0.05) & np.isfinite(vals)]
        valid_ratio = float(len(good)) / float(max(1, count))
        if len(good) >= 2:
            depth_val = float(np.median(good))
    pos_3d = unproject_head_pixel(u, v, W, H, depth_val)
    conf = 0.92 if (depth is None or valid_ratio >= 0.4) else 0.45
    return {
        "detected": True,
        "pixel_count": count,
        "centroid_uv": [round(u, 2), round(v, 2)],
        "pos_3d": [round(float(c), 4) for c in pos_3d],
        "depth_valid_ratio": round(valid_ratio, 3),
        "confidence": conf,
    }


def _call_external_detector(
    obs: SimObservation, url: str, *, task_id: Optional[str] = None
) -> Optional[dict[str, Any]]:
    try:
        img = obs.images.get("cam_high")
        if img is None:
            return None
        payload: dict[str, Any] = {
            "task_id": task_id,
            "instruction": obs.instruction,
            "image_b64": _encode_jpeg_b64(img),
            "eef_positions": obs.eef_positions.tolist(),
            "states": obs.states.tolist(),
        }
        if "cam_left_wrist" in obs.images:
            payload["wrist_left_b64"] = _encode_jpeg_b64(obs.images["cam_left_wrist"])
        if "cam_right_wrist" in obs.images:
            payload["wrist_right_b64"] = _encode_jpeg_b64(obs.images["cam_right_wrist"])
        r = _get_http_session().post(url, json=payload, timeout=10.0)
        r.raise_for_status()
        data = r.json()
        data.setdefault("detector_version", f"external:{url}")
        return data
    except Exception:
        return None


def detect_scene_objects(
    obs: SimObservation,
    *,
    external_url: Optional[str] = None,
    task_id: Optional[str] = None,
) -> dict[str, Any]:
    """Run strictly sensor-only perception on RGB-D + robot proprioception."""
    url = external_url or os.environ.get("ALGOSIM_PERCEPTION_URL")
    if url:
        ext = _call_external_detector(obs, url, task_id=task_id)
        if ext is not None:
            return ext

    head_rgb = obs.images["cam_high"]
    head_depth = obs.depths.get("cam_high")
    r, g, b = head_rgb[..., 0].astype(int), head_rgb[..., 1].astype(int), head_rgb[..., 2].astype(int)

    red_mask = (r > 165) & (g < 100) & (b < 100)
    green_mask = (g > 140) & (r < 100) & (b < 120)
    blue_mask = (b > 155) & (r < 100) & (g < 140)

    target_obj = _extract_blob(head_rgb, head_depth, red_mask, (0.34, 0.22, 0.08))
    target_goal = _extract_blob(head_rgb, head_depth, green_mask, (0.42, -0.18, 0.14))
    distractor = _extract_blob(head_rgb, head_depth, blue_mask, (0.42, 0.05, 0.14))

    # Wrist-camera near-field grasp verification (D405 role)
    wrist_left_rgb = obs.images.get("cam_left_wrist")
    wrist_left_depth = obs.depths.get("cam_left_wrist")
    wrist_obj_visible = False
    wrist_obj_pixels = 0
    wrist_obj_depth_m: Optional[float] = None
    if wrist_left_rgb is not None:
        wr, wg, wb = (
            wrist_left_rgb[..., 0].astype(int),
            wrist_left_rgb[..., 1].astype(int),
            wrist_left_rgb[..., 2].astype(int),
        )
        wmask = (wr > 165) & (wg < 100) & (wb < 100)
        wrist_obj_pixels = int(np.sum(wmask))
        wrist_obj_visible = wrist_obj_pixels >= 12
        if wrist_obj_visible and wrist_left_depth is not None:
            vals = wrist_left_depth[wmask]
            good = vals[(vals > 0.05) & np.isfinite(vals)]
            if len(good) > 0:
                wrist_obj_depth_m = float(np.median(good))

    left_eef = obs.eef_positions[0]
    left_grip = float(obs.states[6])
    obj_xyz = np.asarray(target_obj["pos_3d"], dtype=np.float32)
    dist_left_to_obj = float(np.linalg.norm(left_eef[:2] - obj_xyz[:2]))
    holding_left_est = bool(
        left_grip < 0.30
        and target_obj["detected"]
        and (dist_left_to_obj < 0.08 or (wrist_obj_visible and (wrist_obj_depth_m is None or wrist_obj_depth_m < 0.16)))
    )

    depth_missing_high = float(obs.depth_missing_ratio.get("cam_high", 0.0))
    depth_missing_wrist = float(obs.depth_missing_ratio.get("cam_left_wrist", 0.0))

    return {
        "detector_version": DETECTOR_VERSION,
        "target_object": target_obj,
        "target_goal": target_goal,
        "distractor": distractor,
        "wrist_left": {
            "object_visible": wrist_obj_visible,
            "pixel_count": wrist_obj_pixels,
            "object_depth_m": wrist_obj_depth_m,
            "depth_missing_ratio": round(depth_missing_wrist, 3),
        },
        "dist_left_to_obj_xy_m": round(dist_left_to_obj, 4),
        "holding_left_estimate": holding_left_est,
        "head_depth_missing_ratio": round(depth_missing_high, 3),
        "rim_z_estimate_m": round(float(target_goal["pos_3d"][2]) + 0.09, 4),
    }
