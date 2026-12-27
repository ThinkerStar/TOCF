"""3D geometric lifting & RAX-inspired size sanity filtering from noisy RGB-D."""

from __future__ import annotations

from typing import Optional
import numpy as np


def unproject_head_pixel(
    u: float,
    v: float,
    width: int,
    height: int,
    depth_m: Optional[float] = None,
) -> np.ndarray:
    """Invert overhead camera pixel (+ noisy depth if available) -> 3D tabletop coordinates."""
    y = (float(u) / max(1, width - 1)) * 1.10 - 0.55
    x = 0.75 - (float(v) / max(1, height - 1)) * 0.75
    if depth_m is not None and np.isfinite(depth_m) and depth_m > 0.05:
        z = max(0.02, 0.72 - float(depth_m))
    else:
        z = 0.08
    return np.array([x, y, z], dtype=np.float32)


def size_sanity_ok(pixel_count: int, *, min_pixels: int = 4, max_pixels: int = 2500) -> bool:
    """Reject degenerate specular noise or whole-frame mis-segmentations (inspired by RAX)."""
    return int(min_pixels) <= int(pixel_count) <= int(max_pixels)
