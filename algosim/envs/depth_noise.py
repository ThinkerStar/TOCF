"""RealSense D405/D435i depth noise & dropout model for sim-to-real fidelity.

Injects distance-dependent Gaussian noise and edge/specular missing holes into
simulator depth maps so compiled guards never overfit to noiseless sim depth.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class DepthNoiseProfile:
    sigma_base_m: float = 0.0015       # D405 near-field baseline noise
    sigma_quad_m: float = 0.008        # quadratic range noise factor (sigma = base + quad * z^2)
    hole_prob: float = 0.03            # random specular/edge missing pixel probability
    min_range_m: float = 0.07          # D405 minimum working distance (~7 cm)
    max_range_m: float = 3.0           # D435i max working distance (~3 m)


D405_WRIST_PROFILE = DepthNoiseProfile(
    sigma_base_m=0.0012, sigma_quad_m=0.006, hole_prob=0.035, min_range_m=0.07, max_range_m=0.60
)
D435I_HEAD_PROFILE = DepthNoiseProfile(
    sigma_base_m=0.0025, sigma_quad_m=0.010, hole_prob=0.025, min_range_m=0.28, max_range_m=3.00
)


def apply_realsense_noise(
    depth_m: np.ndarray,
    *,
    camera_key: str = "cam_high",
    rng: np.random.Generator | None = None,
    profile: DepthNoiseProfile | None = None,
) -> tuple[np.ndarray, float]:
    """Return (noisy_depth_m, missing_ratio) with NaN/0 representing invalid depth holes."""
    rng = rng or np.random.default_rng(0)
    if profile is None:
        profile = D435I_HEAD_PROFILE if "high" in camera_key or "head" in camera_key else D405_WRIST_PROFILE

    d = np.asarray(depth_m, dtype=np.float32).copy()
    valid = np.isfinite(d) & (d >= profile.min_range_m) & (d <= profile.max_range_m)
    sigma = profile.sigma_base_m + profile.sigma_quad_m * (d ** 2)
    noise = rng.normal(0.0, 1.0, size=d.shape).astype(np.float32) * sigma
    d_noisy = np.where(valid, np.maximum(0.0, d + noise), 0.0).astype(np.float32)

    # Edge-enhanced + random specular holes
    gx = np.abs(np.diff(d, axis=1, prepend=d[:, :1]))
    gy = np.abs(np.diff(d, axis=0, prepend=d[:1, :]))
    edge_mask = (gx + gy) > 0.035
    drop_prob = np.where(edge_mask, min(0.35, profile.hole_prob * 4.0), profile.hole_prob)
    holes = rng.random(size=d.shape) < drop_prob
    d_noisy[holes | (~valid)] = 0.0

    missing_ratio = float(np.mean(d_noisy <= 0.0))
    return d_noisy, missing_ratio
