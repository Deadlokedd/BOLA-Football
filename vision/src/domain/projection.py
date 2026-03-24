"""Ground projection helpers for elevated 3D keypoints."""

from __future__ import annotations

import numpy as np


def project_ground_point(
    camera_center: np.ndarray,
    anchor_pitch_xy: np.ndarray,
    apparent_ground_point: np.ndarray,
    planar_distance: float,
) -> np.ndarray:
    """Project a 3D body keypoint onto the pitch surface."""
    camera_center = np.asarray(camera_center, dtype=np.float64)
    anchor = np.asarray(anchor_pitch_xy, dtype=np.float64)
    apparent = np.asarray(apparent_ground_point, dtype=np.float64)

    ray = apparent - camera_center
    origin_offset = camera_center - anchor

    a = ray @ ray
    b = 2.0 * (ray @ origin_offset)
    c = (origin_offset @ origin_offset) - planar_distance**2

    if a < 1e-10:
        return apparent.astype(np.float32)

    discriminant = b**2 - 4 * a * c
    if discriminant < 0:
        t = np.clip(-b / (2 * a), 0.0, 1.0)
    else:
        sqrt_discriminant = np.sqrt(discriminant)
        t1 = (-b + sqrt_discriminant) / (2 * a)
        t2 = (-b - sqrt_discriminant) / (2 * a)
        valid = [value for value in (t1, t2) if 0.0 <= value <= 1.0]
        t = max(valid) if valid else min((t1, t2), key=lambda value: abs(value - 1.0))

    return (camera_center + t * ray).astype(np.float32)
